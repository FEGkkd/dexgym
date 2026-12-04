"""Train-only contact strata and matched complete physical windows."""

import torch

from .collection import windows


STRATA = ("ordinary", "left_stable", "right_stable", "bilateral_stable",
          "right_contact_onset", "contact_switch_or_release")
TARGET_PERCENT = (40, 10, 15, 10, 15, 10)


def _strata(complete, first, first_known, endpoint, endpoint_known):
    known = first_known & endpoint_known.all(dim=-1)
    prior = torch.cat((first[..., None], endpoint[..., :-1]), dim=-1)
    changes = (prior != endpoint).any(dim=-1) & known
    onset = (((prior & 2) == 0) & ((endpoint & 2) != 0)).any(dim=-1) & known
    # Measured right onset takes precedence over other switches, including recontact.
    steady = torch.where(known & ~changes, first.to(torch.int8), 0)
    labels = torch.where(onset, 4, torch.where(changes, 5, steady))
    return torch.where(complete, labels, -1)


def classify_windows(batch):
    """Classify complete B×H records without modifying future-label-free inputs."""
    return _strata(batch["mask"].all(-1), batch["current_contact_mode"][:, 0],
                   batch["current_contact_known"][:, 0], batch["end_contact_mode"],
                   batch["contact_label_valid"])


def chronological_strata(data, horizon):
    """Classify chronological T×N controls independently for each physical lane."""
    complete = windows(data, horizon)
    starts = len(complete)
    if starts == 0:
        return torch.empty_like(complete, dtype=torch.int8)
    return _strata(complete, data["current_contact_mode"][:starts], data["current_contact_known"][:starts],
                   data["end_contact_mode"].unfold(0, horizon, 1),
                   data["contact_label_valid"].unfold(0, horizon, 1))


def _quotas(batch):
    shares = [divmod(batch * fraction, 100) for fraction in TARGET_PERCENT]
    whole = [n for n, _ in shares]
    remainder = batch - sum(whole)
    for rank in sorted(range(len(shares)), key=lambda i: -shares[i][1])[:remainder]:
        whole[rank] += 1
    return whole


class _WindowIndex:
    def __init__(self, replay, horizon, cap):
        self.horizon = horizon
        self.cap = cap
        starts, episodes = [[] for _ in STRATA], [[] for _ in STRATA]
        self.coverage = []
        for offset, run in zip(replay.cumulative[:-1], replay.runs, strict=True):
            code = chronological_strata(run.data, horizon).flatten()
            valid_indices = torch.searchsorted(run.start_ids, len(code)).item()
            visible_starts = run.start_ids[:valid_indices]
            code = code[visible_starts].cpu()
            eid = run.data["episode_id"].flatten()[visible_starts].cpu()
            per_run = {}
            for i, name in enumerate(STRATA):
                local = torch.where(code == i)[0]
                sources = eid[local]
                starts[i].append(local + offset)
                episodes[i].append(sources)
                per_run[name] = {"valid_windows": len(local), "unique_episodes": len(sources.unique())}
            self.coverage.append({"run_id": run.meta["run_id"], "reference_ranges": run.meta["reference_ranges"],
                                  "valid_transitions": run.valid_count, "strata": per_run})
        groups = [torch.cat(part) for part in starts]
        self.starts = torch.cat(groups)
        self.episodes = torch.cat([torch.cat(part) for part in episodes])
        self.size = tuple(map(len, groups))
        if not len(self.starts):
            raise ValueError(f"No complete {horizon}-control window in training data")
        self.ends = torch.tensor(self.size, dtype=torch.long).cumsum(0)
        self.offset = [0, *self.ends.tolist()]
        self.count = torch.zeros(len(self.starts), dtype=torch.int32)
        self.drawn = [0] * len(STRATA)
        self.decks = {}
        self.fallback = 0

    def _draw_deck(self, group, n, seed):
        size, drawn = self.size[group], self.drawn[group]
        samples = []
        while n:
            epoch, cursor = divmod(drawn, size)
            take = min(n, size - cursor)
            cached = self.decks.get(group)
            if cached is None or cached[:2] != (epoch, seed):
                deck_seed = (seed + self.horizon * 104729 + group * 1000003 + epoch * 32452843) % (2**64)
                order = torch.randperm(size, generator=torch.Generator().manual_seed(deck_seed))
                self.decks[group] = (epoch, seed, order)
            samples.append(self.decks[group][2][cursor:cursor + take] + self.offset[group])
            drawn += take
            n -= take
        return samples

    def _balanced(self, batch, generator):
        desired = _quotas(batch)
        capacity = [batch if i == 0 and size else min(batch, self.cap * size - used)
                    for i, (size, used) in enumerate(zip(self.size, self.drawn, strict=True))]
        quotas = [min(wanted, room) for wanted, room in zip(desired, capacity, strict=True)]
        missing = batch - sum(quotas)
        fallback = missing
        # Reassign scarce or exhausted strata to ordinary, then any available distinct pool.
        for i in range(len(STRATA)):
            extra = min(missing, capacity[i] - quotas[i])
            quotas[i] += extra
            missing -= extra
        if missing:
            raise ValueError("Training pool exhausted before the registered repetition cap")
        order = torch.cat([piece for i, n in enumerate(quotas) if n
                           for piece in self._draw_deck(i, n, generator.initial_seed())])
        self.fallback += fallback
        return order[torch.randperm(batch, generator=generator)], quotas

    def sample(self, batch, generator, balanced):
        if balanced:
            rows, totals = self._balanced(batch, generator)
        else:
            rows = torch.randint(len(self.starts), (batch,), generator=generator)
            groups = torch.bucketize(rows, self.ends, right=True)
            totals = torch.bincount(groups, minlength=len(STRATA)).tolist()
        self.count.index_add_(0, rows, torch.ones_like(rows, dtype=self.count.dtype))
        self.drawn = [old + current for old, current in zip(self.drawn, totals, strict=True)]
        return self.starts[rows]

    def report(self):
        strata = {}
        all_draws = sum(self.drawn)
        for i, (name, draws) in enumerate(zip(STRATA, self.drawn, strict=True)):
            group = slice(self.offset[i], self.offset[i + 1])
            sources = self.episodes[group]
            used = self.count[group]
            unique = int((used > 0).sum())
            strata[name] = dict(
                valid_windows=len(used), unique_episodes=len(sources.unique()), actual_draws=draws,
                unique_starts_drawn=unique, unique_episodes_drawn=len(sources[used > 0].unique()),
                realized_fraction=draws / all_draws if all_draws else None,
                repetition_ratio=(draws - unique) / draws if draws else None,
                max_draws_per_start=int(used.max()) if len(used) else 0,
                effective_supervised_positions=draws * self.horizon,
            )
        return dict(strata=strata, runs=self.coverage, redistributed_draws=self.fallback)


class ContactReplay:
    """Use the same complete-window pool for uniform and contact-balanced arms."""

    def __init__(self, base, *, balanced, repetition_cap=24, horizons=(4, 8)):
        if base.split != "train" or any(run.meta["split"] != "train" for run in base.runs):
            raise ValueError("Contact replay fitting requires sealed train releases")
        if repetition_cap < 1 or not horizons or len(set(horizons)) != len(horizons):
            raise ValueError("Provide positive repetition cap and distinct training horizons")
        self.base = base
        self.balanced = balanced
        self.repetition_cap = repetition_cap
        self.indices = {h: _WindowIndex(base, h, repetition_cap) for h in horizons}

    def training_batch(self, batch, horizon, generator):
        if batch < 1 or generator.device.type != "cpu":
            raise ValueError("Contact replay uses a positive batch and a CPU sampler generator")
        starts = self.indices[horizon].sample(batch, generator, self.balanced)
        return self.base.windows(starts, horizon)

    def report(self):
        return dict(balanced=self.balanced, target_fraction=dict(zip(
            STRATA, [p / 100 for p in TARGET_PERCENT], strict=True)), repetition_cap_per_stratified_horizon=self.repetition_cap,
            horizons={h: index.report() for h, index in self.indices.items()})

    def state_dict(self):
        return dict(balanced=self.balanced, repetition_cap=self.repetition_cap, receipts=self.base.receipts,
                    horizons={h: dict(count=index.count.clone(), drawn=index.drawn, fallback=index.fallback)
                              for h, index in self.indices.items()})

    def load_state_dict(self, state):
        expected = (self.balanced, self.repetition_cap, self.base.receipts, set(self.indices))
        actual = (state["balanced"], state["repetition_cap"], state["receipts"], set(state["horizons"]))
        if actual != expected:
            raise ValueError("Contact replay resume identity or sampling mode changed")
        for h, snapshot in state["horizons"].items():
            index = self.indices[h]
            count = snapshot["count"]
            if count.shape != index.count.shape or count.dtype != index.count.dtype:
                raise ValueError("Contact replay window index changed since the checkpoint")
            index.count.copy_(count)
            index.drawn = list(snapshot["drawn"])
            index.fallback = snapshot["fallback"]
            index.decks.clear()

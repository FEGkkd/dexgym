"""The pilot guard preserves the trusted package and archives rejected lineage."""

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import hash_file, write_json
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.round3_recovery import prepare


def test_round3_recovery_uses_only_the_verified_prior_package(tmp_path):
    anchor, later = (tmp_path / f"checkpoint_{i:05d}.pt" for i in (1000, 4000))
    for path in (anchor, later):
        for suffix in (".pt", ".actor.pt", ".replay.pt.zst"):
            path.with_suffix(suffix).write_bytes(path.name.encode())
    for index, path, passed in ((1000, anchor, True), (4000, later, False)):
        folder = tmp_path / "evaluations" / f"{index:05d}"
        folder.mkdir(parents=True)
        write_json(folder / "round3.json", dict(checkpoint_sha256=hash_file(path), guard_pass=passed))
    guard = tmp_path / "round3_guard_stop.json"
    write_json(guard, dict(iteration=4000, rollback_checkpoint=str(anchor)))
    decision = prepare(tmp_path)
    assert decision["anchor"] == str(anchor)
    assert decision["frozen_until"] == 1500
    assert anchor.with_suffix(".replay.pt.zst").exists()
    assert (tmp_path / "evaluations" / "01000" / "round3.json").exists()
    archive = tmp_path / "attempts" / "guard_04000"
    assert (archive / later.name).exists() and (archive / guard.name).exists()
    assert not later.exists() and not guard.exists()


def test_round3_first_failed_milestones_do_not_promote_a_random_actor(tmp_path):
    write_json(tmp_path / "round3_guard_stop.json", dict(iteration=3000, rollback_checkpoint=None))
    assert prepare(tmp_path) is None
    assert not (tmp_path / "attempts").exists()

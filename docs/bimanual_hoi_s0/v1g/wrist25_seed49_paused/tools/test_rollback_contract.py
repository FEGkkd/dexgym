import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_campaign import Campaign, read, regression, reward_name
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import CAMPAIGN_REWARDS
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_training import hash_file, pointers, write_json

assert reward_name(vars(CAMPAIGN_REWARDS["R0"])) == "R0"
assert regression([2,0,300,0,1,-2.,-3.], [2,0,250,0,1,-2.,-3.])
assert regression([2,0,300,0,1,-2.,-3.], [2,0,300,0,1,-2.,-5.1])
assert regression([2,0,300,0,1,-2.,-3.], [2,0,310,0,1,-2.,-3.]) is None

def bundle(root, n):
    prefix = f"checkpoint_{n:05d}"
    files = [root / f"{prefix}{suffix}" for suffix in (".pt", ".actor.pt", ".replay.pt.zst")]
    for index, file in enumerate(files):
        file.write_bytes(f"test {n} {index}".encode())
    cp, actor, replay = files
    return dict(iteration=n, checkpoint=cp.name, sha256=hash_file(cp), milestone=True,
                actor=dict(file=actor.name, sha256=hash_file(actor)), replay=dict(file=replay.name, sha256=hash_file(replay)))

with TemporaryDirectory() as directory:
    root = Path(directory)
    campaign = Campaign(root)
    parent, rejected = bundle(root, 3000), bundle(root, 6000)
    write_json(pointers(root), rejected)
    write_json(campaign.best_path, dict(pointer=parent, score=[2], reward="R0"))
    folder = root / "evaluations/06000"
    folder.mkdir(parents=True)
    write_json(folder / "completed.json", dict(checkpoint_sha256=rejected["sha256"], rejected=True))
    trial = campaign.trial(parent, "R0", [2], "wrist_position", "test", attempt=2, tried=["relative_position"])
    write_json(campaign.pending_path, dict(rejected=rejected, retry=trial, reason="test"))
    campaign.rollback()
    assert read(pointers(root)) == parent
    assert read(campaign.trial_path) == trial
    assert (root / "rejected_reward_attempts/06000_attempt_01/completed.json").is_file()
    assert (root / parent["replay"]["file"]).is_file()
    assert not (root / rejected["checkpoint"]).exists() and not campaign.pending_path.exists()
print("ROLLBACK_CONTRACT_VALIDATED")

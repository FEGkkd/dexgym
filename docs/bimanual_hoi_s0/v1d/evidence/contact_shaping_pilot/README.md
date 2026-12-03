# Historical PPO pilot with contact shaping

This Ubuntu run used the earlier 781-dimensional observation contract and contact-shaped reward. It completed 32 updates, resumed for four additional updates, and independently executed 50 physical control intervals from reference frame 50 on Native MuJoCo. The reports and checkpoint hashes in this directory identify that run.

The formal continuation was interrupted when the first-policy design changed. Its log records 17 completed updates and 139,264 transitions under seed 49. The interval for saving a formal checkpoint was 100 updates, so the interrupted run only produced logs. Both historical runs remain available on Ubuntu under `/home/ubuntu/dexgym/worktrees/bimanual-hoi-v1d/artifacts/bimanual_hoi_s0/v1d/`.

The current 757-dimensional policy has its own observation, reward, and checkpoint contract. See the [MDP design](../../mdp_spec.md).

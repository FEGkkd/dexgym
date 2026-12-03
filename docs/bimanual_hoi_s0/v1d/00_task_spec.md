# V1-D single-reference PPO

The experiment uses the complete 1,233-state Remote Control 0820 trajectory, with 1,232 control intervals over 24.64 s. The locked source is `data/hoi/processed/remote_control_0820_take01/reference.npz` at SHA-256 `703f43756d434611830e93815ea4b015bf48adb7e6e7dacf8ce55d3a4c5fdf33`. The object is one free body with the registered 165-piece collision geometry. Its exact scene SHA-256 is `a80c4a4d1bd92133a0c665c60124476bad9f14d5d184e63c9ff933cbf52bdece`.

The remote development base is `2d5fc73286242c149c528bff81ad2de076211039` on `feat/bimanual-hoi-s0`. The Ubuntu original worktree was at `4ba29bc89a064e01ac583c9654ea89e07d3ab38a`, two commits ahead and two behind after fetch, with tracked and untracked edits. Official runs use the isolated worktree `~/dexgym/worktrees/bimanual-hoi-v1d` starting at the remote base. Local module worktrees share the same base and are integrated by the main agent.

## Control and learning

At reference row `k`, the agent receives state and the target at `k+1`. Forty finger, six wrist translation and six wrist rotation residuals produce one pair of pose targets and forty actuator targets. The wrists follow the V1-A interpolation contract for ten 2 ms solves. The remote is initialized at reset and evolves through contact and gravity during control. Task completion and failure terminate the episode. A curriculum time limit preserves the last physical observation for value bootstrapping.

The first policy uses 757 observations and next-frame hand and object motion targets. Its positive reward is 65% object tracking and 35% bilateral hand tracking. Control regularization applies to residuals and command feasibility. Contact is solved by MuJoCo and recorded as a physical diagnostic. The object-centered tracking design follows DONIC. [DONIC](https://arxiv.org/abs/2610.29997)

The task uses continuous hand–object goals and reference state initialization from physical candidate screening, following the goal representation and tracking setup studied in DexMimicAnything. [DexMimicAnything](https://arxiv.org/abs/2611.39288)

Geometry-aware reference checks inform the reset candidates. Gravity can change at a synchronized episode boundary to help initial contact learning, following TeleDexter. The project uses fixed 50 Hz advancement and evaluates under normal gravity. [TeleDexter](https://arxiv.org/abs/2607.11481)

The MDP and physical transition interface are independent of PPO so future learning code can consume those transitions. SuperMimic motivates the separation between the task and learning algorithm. [SuperMimic](https://arxiv.org/abs/2610.28480)

## Preregistered full-clip gate

The formal replay must start at legal reference frame zero, execute all 1,232 intervals at 1.00g, have zero mid-episode resets, no unexpected drops and no numerical failures. Object position and rotation RMSE targets are 15 mm and 15°, and P95 targets are 30 mm and 30°. Metrics over an early failure are reported alongside physical coverage, and the zero-residual and policy comparisons share reference, dynamics and initial conditions.

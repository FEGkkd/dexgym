# Independent review: pose-only policy revision

**PASS for this scoped change. No actionable source defects found.** Reviewed clean commit `4ce6699c236ebfce57a1002b7c950f8f5c658e42`; product sources were not modified.

Executed command:

```text
python artifacts/bimanual_hoi_s0/v1d/independent_review/review_no_contact_policy.py
```

Actual local results: **25 tests passed, zero failures/skips**, plus six independent audit cases. Source hashes remained unchanged throughout the run. Raw receipt: `no_contact_policy_review.json`; test log: `no_contact_policy_review_pytest.log`.

- The observation has **757 dimensions**. Varying all 12 measured surface distances changes exactly columns **152–163**. Contact labels/validity fields are absent from `TrackingGoal` and the environment's device reference dictionary. Executing the untouched reference-copy expression and goal builder with contact attributes that raise on access produced zero contact-attribute accesses.
- Actor and critic both consume only the same `policy` observation group. This routing was checked in source; no local installed RSL forward pass is claimed.
- In **25 independent variations** of contact duty, force, penetration, and finite surface distance, reward changed by **exactly zero**. Contact acquisition/maintenance rewards and collision/force penalties are removed. Remaining penalties are action rate, action acceleration, wrist residual, and finger boundaries. Positive weights are 0.65 object tracking and 0.35 hand tracking.
- Physical safety remains: **12/12 numerical/contact-buffer fault injections** cause numerical failure and termination; 26 mm penetration causes task failure. Invalid physical samples are zeroed, which is safety handling rather than contact reward shaping.
- Source retains physical contact fractions, forces, penetration, overflow diagnostics, training logs, and evaluation traces. Physical collision solving and reset boundaries remain in place.
- Three legacy or mismatched checkpoint artifacts were actually saved and loaded through the untouched loader prefix and rejected before network construction. Resume uses the same contract guard. Active contract: `v1d_pose_tracking_757`.

This receipt covers the requested design revision and local CPU verification. Ubuntu's reported 46 tests, D4 qualification, current D5 execution, and final learned-policy qualification are separate evidence and are not claimed as independently executed in this scoped receipt. Earlier review statements about 781D inputs and explicit contact shaping are superseded by this revision.

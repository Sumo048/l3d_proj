# Seed ranges (PROPOSAL by track C, 2026-11-24; adopt unless track A has already fixed others)

RoboTwin `setup_demo(seed=S)` fixes the whole scene (object ids, poses, clutter, table height) from `S`.
Train and eval seeds must never overlap, per (task, level).

| use | simulator seed S | notes |
|---|---|---|
| training / label data (all levels, all tasks) | 0 .. 9999 | track A draws episodes from here only |
| validation / early stopping | 10000 .. 19999 | track B |
| eval L0 (train tasks, seen instances, clean) | 100000 + i | `rollout --seeds a:b` indexes i |
| eval L1 (train tasks, held-out instances, clean) | 200000 + i | needs track A's instance split |
| eval L2 (train tasks, domain-randomized) | 300000 + i | task_config demo_randomized |
| eval L3 (held-out tasks) | 400000 + i | |
| VLM sanity / spec cache dev | 20000 .. 29999 | never reported |

Rules
- A result row stores both `seed` (the index i) and `env_seed` (S). Aggregation pairs on (task, level, seed).
- All executors, noise levels and field ablations use the SAME S for a given (task, level, i): paired.
- Perturbation noise is seeded by (S, noise_cm, event index) in `l3d/eval/perturb.py`.
- Eval seeds where RoboTwin's expert fails (or the scene is unstable) are kept in the run (logged with the expert result by
  running executor `E`); report restricted to expert-successful seeds in the paper-facing tables if labels need the expert.

# STATE — l3d (contact-event skills as tools for a VLM)

Last updated: 2026-11-24 (orchestrator). Keep this current; newest notes at top of each section.

## Decisions from the user (2026-11-24)
- Grant: **100 GPU-SU** on `bjmd-delta-gpu`, **2000 CPU-h** on `bjmd-delta-cpu`. Ask before exceeding. (A40 ≈ 0.5 SU/GPU-h [inferred from shared CLAUDE.md], so 100 SU ≈ 200 A40 GPU-h; brief target remains <150 GPU-h.)
- Large files: `L3D_DATA=/work/hdd/bjmd/sbhattacharya5/l3d` (assets, data, weights, ckpt, envs, cache, logs, manifest).
- Deadline: "as soon as possible".
- Allowed without asking: git init + local commits (no push); sbatch/scancel of own `l3d_*` jobs only; preempt and interactive partitions; downloads from HF/GitHub/pypi.
- **User rule (2026-11-24): never waste compute; no interactive/allocated job may sit idle.** Every job runs a fixed command and exits; workers exit when nothing is ready; audit squeue after every job.
- Not allowed / not asked: paid APIs (E4 teacher swap uses open models only unless the user says otherwise).

## Cluster facts (detected)
- NCSA Delta, Slurm. Login node `dt-login04`. Partitions: `gpuA40x4` (A40 48 GB, 4/node, 2 d max), `gpuA100x4` (A100 40 GB), `gpuA100x8`, `gpuH200x8`, `*-preempt`, `*-interactive` (1 h max, 2x cost), `cpu` (128 cores/node), `cpu-interactive`.
- **No A6000s**: A40 (same GA102 silicon, 48 GB) substitutes everywhere the brief says A6000.
- The same GPU account has ~86 queued jobs from the user's other project (xsD1_*, xsE_*): fairshare contention; batch waits are days per shared notes. Never touch those jobs.
- System python 3.9; tools: `uv`, module `miniforge3-python`, `pytorch-conda/2.8`, `hf` CLI. Login + compute nodes reach GitHub/PyPI/HF. No HF token present.
- Shared notes say: login nodes cap CPU/mem (heavy builds in a short job); avoid `/work/nvme`; `quota` once hung (it worked for us today).
- Rendering risk: SAPIEN/RoboTwin needs Vulkan; CPU nodes have no GPU, and A100 Vulkan support is uncertain. Assume rollouts and data generation need A40 nodes until track A proves otherwise.

## Queue observations (2026-11-24 ~02:30)
- gpuA40x4: 2186 pending / 279 running; gpuA40x4-preempt 630 pending; gpuA40x4-interactive 20 pending / 18 running; cpu-interactive 7 pending.
- Fairshare for bjmd-delta-gpu user = 0.035 (low). Batch GPU waits likely days.
- Strategy: submit batch GPU workers as soon as real units exist (wait overlaps dev); use 1 h interactive jobs (2x cost) for smoke and for short units when batch is stuck. Interactive-only execution of the brief's plan would cost ~2x SU; watch the grant.

## BLOCKER: GPU access (2026-11-24 04:05)
- All GPU *interactive* partitions allow 1 submitted job per user (gpua40x4intqos, gpua100x4intqos, gpua100x8intqos, gpuh200x8intqos: MaxSubmitPU=1). The A40, A100x4 and A100x8 interactive slots are already taken by the user's other project's pending jobs (24428129, 24414116, 24449717). Track A's interactive attempts were all rejected (QOSMaxSubmitJobPerUserLimit).
- sbatch --test-only estimates for 1 GPU, 30 min: gpuA40x4 batch → 2026-12-08; gpuA100x4 → 12-01; gpuA40x4-preempt → 11-25 09:00; gpuH200x8-interactive → 11-24 07:00 (~6 SU/GPU-h, Vulkan untested).
- Current plan (no user input yet): queue on gpuA40x4-preempt. Job 24462383 `l3d_gpu_test_AC` = Track A sim tests + label smoke/check, then Track C E-vs-P on 2 tasks × 5 seeds (scripts/gpu_test_AC.sh, 1 h). It replaces 24461581, which was cancelled before starting. 24455792 = Track D VLM sanity. Asked the user whether to free the A40 interactive slot or allow H200 interactive.

## Interface fixes by orchestrator (2026-11-24)
- Transport without release (`place_actor(is_open=False)`, `move_to_pose`) is now skill `move`; `place` always ends with release. P opens the gripper only on `place`. Held-out place_bread_skillet's `move` is covered by training (pick_diverse_bottles). Verify the event-type counts once labels exist.
- Track B's loader assumed a single event sequence and a precomputed pcd. A new agent is aligning it to Track A's real format: per-arm current+next event tokens, per-arm done head, a converter using l3d.obs.episode_obs, and one shared sample_pcd for training and runtime.

## Other-project jobs cancelled (2026-11-24 10:07, user-authorized: "You can cancel the other jobs held by me: this project takes priority")
- Cancelled 35 jobs: the 32 in JobHeldUser state + the 3 interactive-slot holders (24428129, 24414116, 24449717). Specs and batch scripts saved to $L3D_DATA/logs/cancelled_other_project_20261124_1007/ (job_<id>.txt, script_<id>.sh, all_other_jobs.txt). The other 51 batch-pending jobs of that project were left.
- Within a minute, the other project's `python3 -m xsim.eval.lane_driver` (PID 861850 on dt-login04, cwd libero_steer worktree agent-ab3d44ce4778db092, log /work/hdd/bjmd/sbhattacharya5/rollout/xsim/evals/prereg/driver.log) resubmitted all 3 interactive lanes (24475560, 24475561, 24475562), so the interactive slots are still blocked. Pausing it (SIGSTOP) was denied by the permission classifier. 13:15: the user said they paused the other project, but PID 861850 was still running (STAT SNs, logging every 2 min). Done instead: cancelled its A40-int and A100x4-int lanes (24475561, 24475560; specs saved to the same folder) and submitted ours into those slots in the same command: 24484160 l3d_gpu_test_AC (gpuA40x4-interactive, 1 h) and 24484161 l3d_vlm_sanity (gpuA100x4-interactive, 55 min; vLLM needs no Vulkan). The preempt copies 24462383/24463034 were cancelled. The driver's A100x8-int lane 24475562 was left.

## Throughput plan (user-approved 2026-11-24 13:20: whole-node interactive + all queues in parallel)
- Manifest live: gate `gate/labels_ok` (manual, max_attempts=0; open with `python3 scripts/gate.py open gate/labels_ok "<evidence>"` only after the label check passes and debug images are inspected) + 30 label units (10 tasks × 3 shards × 20 eps, L0, render, est_min 45 unverified) depending on it.
- Queued workers: 24484684, 24484685 = l3d_worker_gpu, gpuA40x4-preempt, 4 GPU / 64 cpu / 200g / 4 h each (est. start 2026-11-25 ~20:00). A worker that starts while the gate is closed exits immediately.
- After the A40 interactive sign-of-life job (24484160) ends: submit a 4-GPU A40 interactive worker into that slot (1 h, ~8 SU) if the gate is open.
- Budget guard: ask the user if projected spend passes 80 SU.

## DeltaAI as second system (user request 2026-11-24 ~17:15)
Facts (checked today): passwordless `ssh -o BatchMode=yes gh-login.delta.ncsa.illinois.edu` works from Delta; account bjmd-dtai-gh balance 445 SU; 4x GH200 (~96 GB) per node; `ghx4-interactive` (≤2 h, ≤2 nodes, 1 job/user, ~2 SU/GPU-h) estimated start *immediately* for 1 or 4 GPUs; `ghx4` batch estimated start 2026-11-29. /work/hdd and /projects are shared (same paths and uid); /u is not, so DeltaAI jobs run from `$L3D_DATA/code_mirror/` (rsync of the worktree, REV file). Cross-system flock on /work/hdd verified (Delta holds → DeltaAI gets EAGAIN; release → DeltaAI acquires), so ONE manifest serves both systems. Never /work/nvme.
Constraint: SAPIEN and mplib publish no aarch64 wheels (pip download: "from versions: none"), so the simulator stays on Delta. vLLM and torch have aarch64 wheels.
Split:
- Delta (x86 A40): all simulation: labels, rollouts for E1/E2/E3 (preempt workers + A40-interactive whole-node workers). A100 render ability tested by job 24492760.
- DeltaAI (GH200): policy training (L-blind, L-geom, extra seeds), all VLM work (sanity, E2 plan precompute), any CPU/GPU post-processing. Interactive 2 h windows, up to 8 GPUs per job.
Manifest: units carry optional `res.arch` = x86_64 (default) | aarch64 | any; workers claim only matching units (l3d.manifest.arch_ok).
Budget: user granted **150 SU on bjmd-dtai-gh** (2026-11-24 ~17:30), separate from the Delta grant. User rule: this project takes priority; other-project jobs holding the DeltaAI interactive slot may be cancelled (save specs first).

## Known compute-waste risks (fix before queuing real units)
- R1 (2026-11-24): cold `import torch` from a venv on /work/hdd took 4m45s on the login node. Every job unit would pay this. Plan: worker stages the env once per job to node-local /tmp (tar or squashfs of $L3D_DATA/envs/<env>, measured before adopting), units run from the local copy. Measure on the first GPU job.
- R2: RoboTwin rollouts likely need a GPU node (cuRobo CUDA + Vulkan cameras) per Track C's code reading; unconfirmed until Track A's env runs.

## Assumptions (orchestrator)
- A1. Contract v1 frozen: `contracts/event_schema.json`, `l3d/events.py`, `contracts/manifest_format.md`.
- A2. Manifest lives at `$L3D_DATA/manifest/units.jsonl` (not in git) so worktrees and jobs share it.
- A3. Code executed by jobs comes from the worktree `~/repos/l3d/.claude/worktrees/main-dev` (branch `worktree-main-dev`) unless changed here.
- A4. Python env for everything: `$L3D_DATA/envs/robotwin` (built by track A); separate `$L3D_DATA/envs/vlm` for vLLM (track D) to avoid torch/CUDA conflicts.

## Tracks
| Track | Status | Notes |
|---|---|---|
| A env+labels | env PASS (py3.10, sapien 3.0.0b1, cuRobo 0.7.8, assets 14 GB); notes, split (brief's 10/4 stands), frames, Route A pipeline written; numpy frame tests 4/4; sim tests, label smoke and label check NOT RUN (no GPU); 0 SU | rendering needs GPU+Vulkan; cuRobo needs CUDA to import; no depth in pre-collected data → Route A; L1 unavailable for place_empty_cup and beat_block_hammer (fixed object id); click_bell has 2 bells |
| B policy | DONE, aligned to the real label format and verified by the orchestrator: 13/13 tests; per-arm [current,next] event tokens + per-arm done head (done = completes within 8 frames); convert via l3d.obs.episode_obs + shared sample_pcd (bit-identical train/runtime obs test); lgeom overfit action MSE 0.0172 @3000 steps; 24.3M/22.2M params | trains only on success==true and instance_level L0 (clean labels only, so L1 and L2 stay held out); wrist cloud = last arm with events (right wins in dual-arm); no real labels converted yet |
| C eval | offline parts PASS (13 tests); sim parts UNVERIFIED, blocked on A's env + frames.py; 0 SU | executors.py guesses frames API names; needs obs builder; CPU-only rollouts very likely impossible (cuRobo needs CUDA, cameras need Vulkan) |
| D VLM | **Colour bug found 2026-11-24 20:20:** probe_frames.py decoded RoboTwin JPEGs and flipped channels, so job 3674017 saw red/blue-swapped images (blue cup rendered orange). Fixed, cached frames corrected, stale plans moved to cache/vlm_plans/stale_colour_swap_20261124/. **Rerun job 3674246 (11 min) on corrected images: 20/20 plans grasp→place (12 left, 8 right); 3/3 inspected overlays have centre and target on the right object; finger points still often bunched.** Superseded first run: (job 3674017, 8 min, GH200): Qwen3.6-27B-FP8 reasoner ready 191 s, 20 frames in 199 s, all plans grasp→place with a plausible arm; Embodied-R1.5 pointer ready 165 s, 0.24 s/query. Orchestrator inspected 6/20 overlays: cup-centre and coaster-target points on the right object 6/6; the two finger points bunch within ~20–30 px and don't span the cup, so the closing axis from the pointer is unreliable (expect E2 specs to have good centre/target and a poor closing axis) | probe = 20 place_empty_cup frames from pre-collected data, synthetic depth: 2D pointing only; lifting untested on real sim depth; overlays in $L3D_DATA/debug/vlm/ |
| E manifest/report | DONE: local + cross-node drain PASS (flock works on /work Lustre), 10 tests | cpu-interactive allows only 1 job/user at a time; report CSV names are a guess pending aggregate.py |

## First simulator run (A100 job 24492760, 2026-11-24 22:40, 16.5 min, ~0.6 SU)
- **SAPIEN renders on A100** (render check OK; RoboTwin env set up, frame tests ran) → A100 queues can run simulation too.
- test_frames: 4 numpy tests pass; **sim FK test failed: EE rotation off by exactly 180°, positions matched.** Cause: ee_pose_fk started from the EE joint's child link pose; RoboTwin uses the joint's global pose = child link pose · pose_in_child. Fixed in l3d/frames.py; only tests used ee_pose_fk (labels use RoboTwin's sim EE pose). fingertips_fk (used by the recorder) untested because pytest -x stopped first.
- Label smoke on place_container_plate and press_stapler: **sidecar JSON failed on numpy int64** → fixed (_json_default); checker globbed `*.npz.tmp.npz` leftovers → fixed; stale tmp files deleted.
- Oracle get_plan failed for the same JSON reason → covered by the same fix.
- Rollout GIF recorder: per-instance scene proxy broke RoboTwin ("'Scene' object has no attribute 'scene'") → replaced by a class-level wrap of sapien.Scene.step.
- Frame tests took 11 min (mostly env/cuRobo setup).
- Rerun with fixes: A100 job 24504732 (other project's lane 24504574 saved + cancelled to free the slot, per user priority rule).

## Rerun with fixes (A100 job 24504732, 2026-11-25 02:52, 18 min) — GATE OPENED
- EE FK test passes (180° fix verified). **test_fingertips_fk_vs_sim_links fails** (assert detail truncated; trackA_gpu_test.sh now prints full tracebacks). fingertips_fk feeds only the informational `fingertips` array and the contact fallback (0 fallbacks so far); the policy doesn't use fingertips → not blocking.
- Label smoke + check PASS: place_container_plate (1/1; contact-to-surface median 0.0 mm, n=2), press_stapler (1/1; 0.7 mm). Arm correct. Debug renders inspected: grasp points straddle the bowl rim, place target at plate centre, press point on stapler top with downward approach.
- **Press target semantics mismatch:** oracle press target_point = TCP at stroke end, 4.3 cm ABOVE the contact (z 0.813 vs 0.770). Track D's VLM press target = contact + 2 cm along approach (below). Must reconcile before E2. Recompute offline from saved tcp_pose: target := contact + (tcp_end − tcp_at_contact). P currently treats target as the TCP goal.
- E and P succeed on seed 0 of both tasks; ~45–75 s per episode on A100. Rollout GIFs in $L3D_DATA/results/gifs/.
- **gate/labels_ok opened 03:15** (evidence recorded in manifest). 30 label units ready.
- New workers: 24513899 (A100 interactive, 4 GPU, 1 h; other project's lane 24513738 saved + cancelled), 24513909 (A100 preempt, 4 GPU, 4 h, est. 2026-11-26 12:45). Existing: 24484684/5 A40 preempt (est. 11-25 ~20:00), 24484160 A40 interactive test.

## Chunk B on trinity (lucky, branch exp/b-lucky, 2026-11-29)
- Ran on the CMU trinity cluster only, independent of the Delta/DeltaAI runs (user decision 2026-11-28). Labels regenerated there (30 L0 label units = 600 training episodes, 60 per task). v2 configs (n_obs_steps 2, early stop on val action MSE) trained for L-blind and L-geom, seeds 0-2 (`l3d.train --seed`). Best val action MSE: L-geom s0/s1/s2 0.00053 / 0.00053 / 0.00054; L-blind 0.00065 / 0.00127 / 0.00104.
- Label check on the trinity labels: 8/10 tasks pass. pick_diverse_bottles 0/20 and place_bread_basket 11/20 fail the checker's arm heuristic on dual-arm episodes; their contact-distance medians are 0.3-0.6 mm, so the contacts themselves look right.
- Incident 2026-11-28: the first B1 learned run packed 9 rollouts per GPU on GPUs shared with another user. It hit CUDA OOM, cuRobo planner init failed, and rows were written valid=True, success=False. All 36 files were set aside (not used). The rerun sizes slots at 5.6 GB per rollout and uses `scripts/drop_infra_rows.py`: 0 infra rows.
- aggregate fix: the trained-model seed is read from rollout's `model_tag`; it read `model_seed`, which rollout never writes, so seeds would have merged.
- **G1 (L0, 0 cm, oracle events, 20-episode screening, pooled over tasks): L-geom v2 81/150 = 54%, PASS; L-blind v2 51/150 = 34%, fail.** The mean of per-task rates for L-geom is 49.9% (borderline). P is 65% on the same units. Best learned executor = L-geom.
- **Discrepancy with Delta's v2 G1 re-test (dev, A100 24734639: L-geom 40/149 = 27%, L-blind 47/149 = 32%) on the same seeds.** Trinity L-geom is much higher on the place tasks (container_plate 10/12 vs 2/12, object_stand 10/15 vs 1/15, shoe 9/17 vs 1/17, stapler 13/13 vs 9/13). This is not leakage: the trinity train_cache holds only training seeds (60 per task, seeds 0-317), and the eval-seed oracle episodes in labels/ are excluded by convert. Known differences: labels regenerated on trinity; beat_block_hammer has 60 training episodes (Delta: 20); independent training runs; different GPUs. The expert is also higher on trinity on the same units (E 141/147 = 96% vs ~88% on Delta), so the two sims differ as well, not only the models. Update 2026-12-01: L-geom's own three training seeds span 15.2-47.3% on trinity on identical units (B3), which contains Delta's 27%, so checkpoint variance alone can explain the gap; a point-cloud rendering difference is not ruled out. Cross-evaluation (one side's checkpoint on the other side's sim) still not run. Never compare Delta and trinity numbers in one table.
- **B1 (results/eval/b1/), L0, 150 units valid at every noise level (147 before the 2026-12-01 re-play of 7 stale rows), success % at 0 / 0.5 / 1 / 2 / 4 cm:** P 65 / 63 / 63 / 59 / 39; L-geom 54 / 51 / 49 / 43 / 36; L-blind 34 / 34 / 37 / 37 / 25. Paired change at 4 cm: P -26 pp, L-geom -18 pp, L-blind -9 pp. Share of 0 cm success kept at 4 cm: L-blind 74%, L-geom 67%, P 60% (same ranking as the absolute changes).
- **H2 not supported.** L-geom degrades faster than L-blind (difference of changes 7.3 pp [1.3, 14.0] at 1 cm, 14.0 [7.3, 20.7] at 2 cm). Against P, no CI excludes 0 (at 4 cm, 8.0 [-3.3, 19.3] in L-geom's favour). L-blind's flat curve is partly a floor effect (34% at 0 cm). L1 (47 units, 8 tasks) shows the same ordering, with no difference significant.
- **B2 (results/eval/b2/), L-geom s0, L0, 0 cm, oracle, 150 units, cumulative fields:** centre 34%, +approach 40%, +closing 48%, +target 54%, all 54%. Paired gain per added field: approach +6 pp [0, 12] (n.s.), closing axis +8 [2, 14], target +6 [0.7, 11.3]. Target to all: identical outcome on all 150 units because the oracle labels contain no waypoints, so the two levels hand the policy identical tokens (0 of 1,329 events differ); the "all" row duplicates "target" and says nothing about waypoints (corrected 2026-12-01). L-geom v2 was trained with each field dropped at p = 0.2, so B2 measures one model coping with withheld fields, not each field's value to a model trained without it.
- **B3 finals (results/eval/b3/), 2026-11-29 (re-aggregated 2026-12-01), L0, 0 cm, oracle, seed indices 0:100 (click_bell 0:250), 704 valid units (677 before 36 stale rows were re-played):** P 65.5% [61.9, 69.0]. L-geom over training seeds 0-2: 35.2% [15.6, 48.0] (bootstrap over units and seeds). L-geom - P = -30.3 pp [-49.6, -17.0]. Per seed: s0 47.3%, s1 15.2%, s2 43.2%; with three seeds the interval is essentially their spread. All three seeds have the same best val action MSE, so offline val error does not predict closed-loop success.
- **G1 caveat:** the screening pass does not hold at 100 episodes. L-geom s0 is 47.3% [43.6, 51.0] on 704 units, and the 3-seed mean is 35%. B3 ran because screening passed (brief §57); read the learned-executor results as below the 50% bar.
- **Review 2026-12-01** (results/eval/B_review_notes.md): (1) B2 "all" = "target" (no waypoints in labels). (2) The trinity/Delta gap is within L-geom's seed-to-seed spread; checkpoints differ by construction. (3) s1 is far below s0/s2 at the same val loss. (4) Of 1,150 planned B3 units, 446 drop: 338 draw an object outside the L0 instance set and 52 are unstable at reset (both fixed before any executor runs; 51 of the 52 are pick_diverse_bottles, which keeps 20/100), 56 have no expert label. 43 rows (B3 36, B1 7) were invalid only because the expert's label appeared after the rollout started (expert not deterministic on every seed); dropped with scripts/drop_stale_noplan.py and re-played, numbers above updated. Mean of per-task rates: P 65.2%, L-geom 32.5% (pooled 65.5 / 35.2).
- Runs: B1 learned 180 jobs, B2 40, B3 160, on trinity-0-13 and 0-28 (up to 45 GPU slots, shared GPUs). B2/B3 rollouts peak at ~7.4 GB; 10 OOM rows in pass 1 were dropped and rerun, and pass 2 had 0. B2/B3 finished 2026-11-29 17:04; analysed 2026-11-30.
## SCOPE NARROWED for the Dec 3 report (user, 2026-11-29 ~16:45 CST)
- Deliverable results/report.md ready by **Dec 2 evening** (report due Dec 3 morning, Eastern). One question: **does lifting to 3D make the VLM's contact specs more accurate and more executable?** Fast metrics inside runs, no separate diagnostic phases. Numbers are screening.
- Order: (1) C3 3D spec error by arm vs oracle [DONE 16:50 CST]; (2) the 30 P units on VLM plans (C2 full, D1 nolift, D2 2d), then H on the full arm (10 units), A1 seeds; (3) failure attribution per VLM episode (spec / execution / target not visible) into results/C3; (4) GIFs, one success + one failure per arm, update E3; (5) report.md from Dec 2 morning: Table 1 oracle executors, Table 2 3D spec error by arm, Table 3 VLM-plan success + attribution, GIFs, what-was-not-run; include Lucky's B results if posted, credited.
- CUT for Dec 3: L1/L2, reactive VLM (board E1, E2), D3, F1, F2. Stated in board chunk C and D notes.
- **Chunk B is Lucky's** (B1 noise sweep, B2 field ablation, B3 extra seeds + finals): do not run, re-scope or duplicate; never write chunks/B, results/B1-B3, assignees/B1-B3. Ask the user before uploading anything outside the cluster/repo.
- **For Lucky (chunk B):** best executor = **H with L-geom v2** (`--executor H --ckpt /work/hdd/bjmd/sbhattacharya5/l3d/ckpt/lgeom_v2_s0/best.pt --model_tag v2_s0`). v2 checkpoints: `/work/hdd/bjmd/sbhattacharya5/l3d/ckpt/lgeom_v2_s0/best.pt`, `/work/hdd/bjmd/sbhattacharya5/l3d/ckpt/lblind_v2_s0/best.pt` (configs/lgeom_v2.yaml, configs/lblind_v2.yaml). Use l3d/eval/rollout.py at commit 78c5df1 or later (setup-failure fix). Also in the board's A1 summary.
- Compute: l3d Delta GPU use ≈ 67 SU of the 100 granted (sacct, interactive ×2). Pending interactive workers shrunk to 2 GPUs (sim units only render) to keep the remaining E2/H/GIF work ≈ 10-15 SU. Ask before exceeding 100.

## Chunk F on trinity (lucky, branch exp/f-lucky, 2026-12-01): F1 held-out tasks (final), F2 second pointer (screening), F3 report
- All on trinity-0-13. The user asked for all of chunk F (2026-12-01), so F2 ran although the board marks it cut, and F3 built results/report.md (the lead may rebuild it once the Delta-only results are committed).
- **F1, final (100 seed indices per task; place_bread_skillet 200, the expert labels 92):** L3, planner P and P-robust (`--p_robust`; on oracle also `--oracle_place_ref rest`) on oracle, VLM full and VLM 2d plans (VLM plans made on trinity: Qwen3.6-27B-FP8 + Embodied-R1.5, vLLM 0.32.0, corrected arm prompt). Table A, 360 units valid in all arms: P oracle 32.8% [28.1, 37.8]; P VLM full 16.4 [12.8, 20.3]; P VLM 2d 0.8 [0.0, 1.9]; P-robust oracle 33.9. **Full − 2d +15.6 pp [11.7, 19.4]**, almost all from click_alarmclock (61/100 vs 1/100; the 2d press point sits on the table plane, z 0.74 m vs 0.86 m). Oracle − full +16.4 [12.5, 20.3]. P-robust − P: +1.1 on oracle, +0.3 on VLM. Screening (20 seeds) agreed. results/eval/f1/F1_summary.md.
- F1 failure causes: P does not control the placed mouse's orientation (oracle 24/99); P cannot plan the hover above the phone stand (oracle 77/77 fail); every VLM bread-skillet plan (192/192, both arms) omits the expert's skillet move, so the place target is out of the placing arm's reach (hover fails 191/192).
- **F2, screening (L0, 10 training tasks, seeds 0:20, 145 frames / 135 with oracle labels):** RynnBrain-8B as the pointer vs Embodied-R1.5, same cached reasoner outputs, RynnBrain prompted in its own `<affordance>`/`<area>` formats. P success on full-arm plans, 135 units: oracle 61.5%, Embodied 32.6 [25.2, 40.7], RynnBrain 29.6 [22.2, 37.8]; Embodied − RynnBrain +3.0 pp [−3.7, +9.6]. Spec error: RynnBrain centre −1.3 cm [−2.4, −0.4] (better), target +2.5 cm [+1.8, +3.3] (worse). Cross-check: P on Embodied plans here 32.6% vs Delta C3 P/full 33.1%, centre error 4.7 vs 4.6 cm. MolmoPoint-8B not used (special point tokens, custom code). results/eval/f2/F2_summary.md.
- **F3:** results/report.md, built by `python scripts/f3_report_inputs.py && python -m l3d.report.build --agg results/report_agg` from committed results only (chunk B and F on trinity, A2 round 1 and C3 on Delta); every row marked screening/final with its source; no table mixes trinity and Delta. build.py now appends the result write-ups (B, B review notes, C3, A2, F1, F2), the GIFs and a caveats section. Not included: A1 tables, A2 round 2, D3 (not in the repo).
- Expert not deterministic on some seeds (a failed seed can get a label on a later run); `scripts/drop_stale_noplan.py` re-plays such no_plan rows. F1: 26 rows. Same issue found in chunk B (43 rows, see the chunk B section).
- trinity vLLM env notes: llguidance needs glibc ≥ 2.30 (nodes: 2.28) and vLLM imports it at startup, so a stub is installed in the env (no guided decoding in l3d). FP8 runs as Marlin weight-only on Ada. `L3D_VLLM_MAX_SEQS` raises the server's concurrent sequences (12 for the reasoner on 48 GB).

## A3 OUT OF SCOPE for Dec 3 (user, 2026-11-30)
- A3 (L2 domain-randomised scenes, lift vs 2D) is dropped for the Dec 3 report. All 30 A3 units were removed from the manifest (frames/a3/*, vlm/a3/L2, eval/a3/*, eval/a3v2/*; backup units.jsonl.bak_drop_a3_*). Already-written L2 first frames (cache/first_frames/<task>/L2) and the round-1 L2 oracle rollouts (results/eval/a3_L2/robust_v1/) stay on disk, unused. The code changes made for A3 stay: the 2d arm pinned to the nominal table height (l3d/vlm/plan.py) and SKIP_NOLIFT in slurm/delta/vlm_arms_delta.sh.
- Queue now: A2 round 2 (eval/a2v2, 6 units) then D3 (eval/d3v2, 8 units). Delta workers left as they are. The board's A3 assignee was cleared by the user on purpose: do not re-add it. Report's what-was-not-run section lists A3.

## A2 round 1 result + round 2 fix (2026-11-30 20:33–21:16 CST, A100i 24807958, 2 GPU)
- Round 1 (robust fallbacks), same seeds, P on oracle: can 0/15 → 0/15; shoe 0/17 → 0/17 (orientation, as predicted); basket 1/10 → 2/10 (4/23 with extras); bottles 2/3 → 3/3 (10/10 with extras: GATE PASS); hammer 5/15 → 7/15 (8/17). Outputs kept in results/eval/a2_L0/robust_v1/.
- success_detail showed systematic placement offsets: can dy ≈ 0.10 m in every seed, hammer head 2.5–3 cm off, basket breads 5–25 cm off. Cause (labels): the oracle place point is the held point at the START of the place event, after the expert's own post-grasp motion; P assumed the object is there now. move_can_pot: the expert pulls the can back 9.9 cm (base x) before placing; hammer 1.3 cm + a different lift height; basket/bottles lift vertically (P lifts 8 cm vs expert 5 cm, so P drops the bread ~3 cm).
- Round 2 fix: l3d.labels.oracle.rest_frame_events (`--oracle_place_ref rest`, model tag +rest): place/move points re-expressed at grasp close by subtracting the expert's TCP displacement (labels npz; deterministic); robust P tracks the held point from its own TCP motion since closing (VLM plans already give the place point at rest: the grasped object's first-frame centre). Queued eval/a2v2 (4 tasks, shoe dropped), eval/d3v2 (full/2d × 4 tasks), eval/a3v2 (L2 oracle × 5 working tasks, new code); round-1 D3 and L2-oracle outputs moved to robust_v1/. vlm/a3/L2 first in the queue (it did not start last window: 50 min estimate > time left — correct worker behaviour).
- Frames for A3 at L2 done for 9 tasks.

## Dec 3 priorities round 2 (user, 2026-11-30 ~12:00 CST): A2 → D3 → A3 → F1
- Budget: ~30 SU left on Delta. Estimate: A2 ~8 SU (≤3 iterations), D3 ~2, A3 ~10 (L2 frames + VLM plans full/2d + P oracle/full/2d, ~15 seeds/task), F1 ~8 only if budget remains. Stop A2 by Dec 1 night; report.md from Dec 2 morning. Chunk B untouched.
- **A2 diagnosis (CPU, labels):** the oracle events match the expert exactly (approach within 1° of the expert's TCP x-axis, closing axis within 2–9° of its y-axis), so P's candidate orientations include the expert's. On oracle specs most failures are NOT planning failures: shoe 17/17, can 9/15, hammer 9/15 run the whole plan and still fail check_success. RoboTwin's checks need object ORIENTATION: shoe quaternion within ±0.07 of a fixed target (the expert yaws the shoe a median 111° in transport); can upright ±15° and on the correct side of the pot within 3.5 cm in y; hammer head (functional point) within 2 cm of the block + contact. P's place translates the held point and keeps the gripper orientation; the event contract has no orientation field, so place_shoe cannot be repaired without a contract change (and VLM plans would need it too) — out of scope for Dec 3.
- **Fix (opt-in `--p_robust`, model_tag 'p_robust'; old A1/E2 rows unchanged):** grasp: after the original 2 candidates fail, approaches tilted ±15/±30° about the closing axis and a 4 cm standoff; place/move hover: lower hovers (3 cm, 0), then ±15/±30° yaw about the vertical through the target; lower: retry unconstrained, then two-step. Every fallback used is logged in row["executor_notes"]; every row for the 5 tasks logs row["success_detail"] (which check_success condition failed; l3d/eval/success_detail.py).
- Queued: eval/a2/L0/P/<task> (same seeds 0:20) + extra seeds (bottles 20:60, basket 20:40 — 16/20 and 10/20 L0 seeds have no oracle plan); eval/d3/L0/P/{full,2d}/<task> (arm-corrected plans, robust P) for all 5 (only gate-passing tasks count as D3); A3: frames/a3/<task>/L2 (9 tasks, not shoe), vlm/a3/L2 (SKIP_NOLIFT=1, fixed prompt, 2d arm pinned to nominal table z 0.74), eval/a3/L2/P/{oracle,full,2d}/<5 working tasks>. Workers 24807958 (A100i 2 GPU), 24807959 (A40i 2 GPU).
- Note: the L2 plans use the corrected prompt (no armfix needed); L0 plans used armfix. Both implement "arm closest to the object".

## Steps 2–4 GPU work complete (2026-11-29 20:04–20:42 CST, A100 24781001, 2 GPUs)
- H/full beat_block_hammer done → H full final 48/160 = 30% (attribution: spec 24, execution 59, not visible 14, unpaired 15).
- GIFs (P on arm-corrected VLM specs) at $L3D_DATA/results/gifs/e2/: place_empty_cup s14 full ✓ / 2d ✗ / nolift ✗; place_container_plate s5 2d ✓ / nolift ✗; beat_block_hammer s0 full ✗ (spec failure). Outcomes match the eval rows. User approved upload (2026-11-29): on the status page (Robot demos + a new 'Does lifting to 3D…' panel on Results, version 8) and in the repo at results/gifs/e2/ (commit 928a2da, pushed to dev).
- Manifest empty (186 done, 1 old failed debug unit). All pending l3d workers cancelled (no idle starts). l3d Delta GPU use ≈ 70 SU of 100 (sacct, interactive ×2).
- Board: C2, D1, D2 (with H column), C3 (status done, attribution), E3 (GIF list) updated.
- Remaining: step 5 report.md from Dec 2 morning (CPU only).

## E2 L0 rollouts on VLM plans (2026-11-29 19:01–20:08 CST, A100 24774634, 2 GPUs): steps 2–3 nearly done
- 39/40 units in one worker-hour; no setup failures (scan clean). Remaining: eval/e2/L0/H/full/beat_block_hammer + 3 GIF units (gif/e2/L0/P/<arm>), worker 24781001 (A100i, 2 GPU) + 24764740 (A40i) pending.
- Success (valid episodes): P full 53/160 = 33%, P 2d 42/160 = 26%, P nolift 0/160; H full 47/140 = 34% (no hammer yet). P oracle 92/145 = 63%. Paired: full − 2d +6.9 pts [+2.5, +11.9]; full − nolift +33.1 [+26.2, +40.6].
- Attribution (l3d/vlm/attribution.py; failed episodes): P/full spec 33, execution 46, not visible 14, unpaired 14; P/2d 42/47/15/14; P/nolift 82/47/17/14; H/full 14/53/14/12. 17/149 frames have an oracle contact/target outside the head image.
- Note: "execution failure" means the oracle spec also fails on that seed (brief's definition), so nolift's 47 are not evidence its specs were fine (median error 47 cm).
- Board: results C2, D1, D2 posted; C3 updated with attribution (commit cf33901).

## C3: 3D spec error by arm (2026-11-29 16:50 CST) + arm-convention deviation
- l3d/vlm/spec_error.py → $L3D_DATA/results/c3/ and repo results/c3/. 149 L0 frames with oracle labels; skill-matched events; paired bootstrap over frames.
- Contact-centre median: full 4.6 cm, 2d 7.7 cm, nolift 47.3 cm. Paired mean (other − full): 2d +3.1 cm [+2.7, +3.6]; nolift +42.2 cm [+40.2, +44.1]. Target: full 1.6 cm median (68% ≤ 2 cm), 2d 4.9, nolift 43.8. Spec fully within 2 cm: full 20%, 2d 0%, nolift 0%. Nolift error is a systematic forward-x (depth) underestimate ≈ −44 cm.
- **DEVIATION (our bug):** the reasoner prompts (full/2d and nolift) said "the robot faces the camera, so its left arm is on the image's right". On RoboTwin's head camera the opposite holds (oracle-left objects on the image left 65/73; oracle-right on the image right 76/76). The VLM followed the rule → raw arm agreement 15% (full/2d), 18% (nolift). Correction without oracle info: swap left↔right in every event (l3d/vlm/armfix.py → cache/vlm_plans/<task>_L0_armfix*.jsonl; originals kept) → 81% / 78%. Prompts fixed in l3d/vlm/prompts.py for any future run (raw-cache keys change, so a re-run would re-query). All E2 P/H units now use `--vlm_plan_name <task>_L0_armfix`.
- Added eval/e2/L0/H/full/<task> (10 units, v2 L-geom, armfix plans).

## VLM plans complete; first E2 P run invalid (setup bug) (2026-11-29, A100 24760613)
- Sampler fix worked: pointer pass done in 793 s. All plans written: full / nolift / 2d × 160 frames (10 tasks).
- The 12 E2 P units that ran in the same hour scored 0/55 per arm, but it was an infrastructure bug: episode 0 of every file hit the 300 s wall limit during env setup (fresh per-unit cuRobo/Warp compile, ~10 sims compiling at once), leaving env.robot half-built (no right_planner); every later episode crashed in 0.1 s and was counted as a VALID failure.
- Fix (l3d/eval/rollout.py, tests/test_rollout_setup.py): setup has its own limit (1800 s) and the episode limit starts after setup; any error/timeout before setup completes → valid=False, env_broken=True, and the caller rebuilds the env.
- Audit of all result files: 41 E1 rows had the same setup timeout as their first episode (later episodes fine) counted as valid failures → relabelled invalid (backups *.bak_20261129). Corrected L0 oracle totals: P 92/145 = 63%, L-blind v1 8/146, L-geom v1 1/138, H v1 26/136; L-blind v2 47/143 = 33%, L-geom v2 40/139 = 29%, H v2 64/141 = 45%. v2 vs v1 paired: +28 pts each (CIs [+20,+36], [+21,+36]). G1 still fails.
- The 12 broken E2 files moved to results/eval/e2_L0/broken_setup_20261129/; units reset. 32 units ready (30 E2 P + 2 left over).

## H with v2 L-geom (2026-11-29, A40 24741599): 64/149 = 43%, best learned executor so far
- Oracle, L0, same seeds. click_bell 26/27, press_stapler 13/13, beat_block_hammer 11/17, place_empty_cup 6/18, move_can_pot 3/15, place_shoe 3/17, place_container_plate 1/12, place_object_stand 1/15, place_bread_basket 0/11, pick_diverse_bottles 0/4. (L-geom v2 alone 40/149; P ~ expert on the tasks it handles.)
- Planner-placed starts help the learned skill a lot on hammer/cup/press; still below G1's 50%.

## VLM planning attempt 3 failed: missing ninja on A40 (root cause of attempt 2 too)
- Pointer server died: FlashInfer's top-k/top-p sampler JIT-compiles with ninja, which was not on PATH (it is in envs/vlm/bin). Attempt 2 also ran on A40 gpub001 and logged "server pointer timeout", so the port collision was probably not the (only) cause. A100 runs never hit this (reasoner only).
- Fix (both launchers): VLLM_USE_FLASHINFER_SAMPLER=0 (greedy decoding doesn't need it); Delta launcher also puts envs/vlm/bin and nvcc on PATH and sets CUDA_HOME. Units reset.

## G1 re-test with v2 (2026-11-29, A100 24734639): big gain, gate still FAILS
- Oracle events, L0, same seeds as v1. L-blind v2 47/149 = 32% (v1 8/147 paired: +27 pts, 95% CI [+20,+33]); L-geom v2 40/149 = 27% (v1 1/148: +26 pts, CI [+20,+34]). Expert ~88%.
- Per task (blind / geom): click_bell 23/27, 24/27; press_stapler 8/13, 9/13; place_bread_basket 4/11, 1/11; place_object_stand 4/15, 1/15; move_can_pot 3/15, 0/15; beat_block_hammer 2/17, 1/17; pick_diverse_bottles 2/4, 0/4; place_container_plate 1/12, 2/12; place_empty_cup 0/18, 1/18; place_shoe 0/17, 1/17.
- Reading: history + longer training fixed most of the closed-loop failure on press/click skills; grasp-and-place still mostly fails. G1 (<50% → stop) still fails. No geometry benefit (L-geom ≤ L-blind).
- Per the user's decision the ladder continues with P. Also queued H (planner approach + v2 L-geom skill), 10 units, oracle L0, to see whether the learned skill works from a planner-placed start.

## A100 worker 24734639 (2026-11-29 08:52): two scheduling bugs, fixed
- VLM planning units reserved 100 GB host memory each → the 200 GB worker had no memory left for the G1 units. Lowered to 40 GB.
- Shared-GPU sim units were placed on GPUs held exclusively by the VLM units (vLLM reserves ~92% of an A100). Worker now avoids exclusive GPUs for shared units (tested locally: exclusive on GPU0, all 4 shared on GPU1).
- This hour: the VLM units were stopped (both now failed 2/2, i.e. held) so the worker runs the v2 G1 re-test on all 4 GPUs. They are reset automatically when this worker ends.

## v2 models trained (DeltaAI 3687818, 2026-11-29 01:38–02:11, ~1.1 SU)
- lblind_v2: early stop 66k steps, best val_action_mse 0.00047 (train action MSE 0.0027). lgeom_v2: 67k steps, best val_action_mse 0.00035 (0.0015). Ran ~2× longer than v1 before stopping.
- Queued G1 re-test: eval/e1v2/L0/{L-geom,L-blind}/<task> (20 units, oracle, L0, same seeds as v1, out results/eval/e1_L0_v2/), placed right after the x86 VLM planning units.

## VLM planning attempt 2 failed: port collision (2026-11-28 21:58–22:58, A40 worker 24718798)
- Reasoner stage finished for every frame (full + nolift prompts cached for all 160 frames). Pointer stage failed: the two planning units ran on one node with fixed ports 8100/8101; the pointer servers collided ("server pointer timeout"). A second latent bug: the GPU-memory wait read the node's first GPU (nvidia-smi | head -1), not the unit's own.
- Fixes in both launchers (Delta and DeltaAI): ports 8100 + 20·GPU index; nvidia-smi -i $GPU0; skip the reasoner server when all reasoner outputs are cached (saves ~10 min/unit). vlm/e2x/L0/g0,g1 reset (max_attempts 2). Next A40 interactive worker submitted.

## VLM planning on Delta works (2026-11-28 15:00–16:00, A100 worker 24692419)
- First vLLM run on Delta x86: preflight ok (vLLM 0.32.0, torch 2.13+cu130, A100-SXM4-40GB); Qwen3.6-27B-FP8 reasoner ready after 692 s (weights from /work/hdd). Units hit the 1 h limit and were released (no attempt used).
- Reasoner raw outputs cached: full arm 157/160 frames (beat_block_hammer 13/20), nolift all but beat_block_hammer 0/20 and place_shoe 3/17. Pointer stage not started.
- Next A100 interactive worker 24734639 (other project's 24734515 saved + cancelled). DeltaAI 3687818 now 10 ahead.

## Queue state 2026-11-28 08:15 + hedge
- DeltaAI worker 3687818 pending ~19 h, 20 ahead on ghx4-interactive; DeltaAI batch estimated 2026-12-06. Delta: 5 workers pending.
- All E2 first frames are written (valid seeds per task: 5–27, matching E1). debug/g1_inference failed (killed during the H200 fix; superseded by the v2 retrain).
- Hedge: slurm/delta/vlm_arms_delta.sh (x86 vLLM env, GPU preflight exits 3 on failure) as units vlm/e2x/L0/g0,g1 on Delta workers; the 30 P-rollout units now depend on the x86 units. If DeltaAI's vlm/e2/L0/g* finish first, mark vlm/e2x/* done by hand.

## H200 worker 24542814 (2026-11-28 02:29): cuRobo/Warp kernel-compile race, fixed
- First sim run on H200: 16 parallel processes compiled cuRobo's Warp kernels into one shared cache (~/.cache/warp); a deleted .pch broke compilation, the planner never initialised ('Robot' has no attribute 'left_planner'), every seed failed, and sim_frames still exited 0 → 4 frame units marked done with no frames.
- Fixes: per-unit WARP_CACHE_PATH ($L3D_DATA/cache/warp/<host>/<unit>) prefixed on all pending render units; sim_frames exits 1 if any seed FAILED; falsely-done units reset; running sim processes on the node restarted. After the fix frames write normally on H200 (SAPIEN renders on H200 too).
- Data hygiene: removed 12 crash rows (errors containing left_planner / CUDA kernel build) from e1_L0/H_place_shoe (9) and e1_L0/P_pick_diverse_bottles (3); backups *.bak_20261128; P_pick_diverse_bottles unit reset to re-run those seeds.
- TODO: add WARP_CACHE_PATH per unit inside scripts/worker.py so future units get it without a prefix.

## Decision 2026-11-27 21:00: run the VLM comparison ladder with P now (user)
- Learned skills debugged in parallel (v2 retrain queued on DeltaAI 3687818); if fixed they become an extra rung.
- Units (scripts/make_e2_units.py → manifest/e2_ladder_units.jsonl, 42): frames/e2/<task>/L0 (E1 L0 eval seeds, paired), vlm/e2/L0/g0,g1 (DeltaAI, arms full/nolift/2d, 5 tasks each), eval/e2/L0/P/<arm>/<task>. Manifest reordered: E2 frames first, E1 learned leftovers last.
- A40 interactive worker submitted (other project's 24718767 saved + cancelled).

## G1 inference test + full L-geom L0 (2026-11-27 20:45, A40 worker 24596708)
- L-geom (v1) at L0 on oracle events, 10 train tasks: **1/148** valid episodes. L-blind 7/128. Expert 80–100%; P ≈ expert on 4 tasks.
- debug/g1_inference: L-geom with n_act 4 (DDIM 10): 0/30 on place_object_stand, place_empty_cup, click_bell. DDIM-50 settings did not finish within the worker's hour.
- Conclusion so far: systematic closed-loop failure of the learned executors not explained by observations (identical) or action execution (expert replay succeeds). v2 retrain (history + val-action early stop) queued on DeltaAI 3687818.
- Decision pending with the user: run the VLM comparison ladder with P as executor now (recommended) vs fix skills first.

## Fallback retrain v2 started (2026-11-27)
- Code: model.n_obs_steps (proprio history, stride = n_action_steps = 8 so training windows match runtime calls), train.early_stop_metric = val_action_mse (DDIM samples on 256 fixed val windows). Defaults unchanged; v1 checkpoints load bit-identically (tests 19/19).
- configs/{lblind,lgeom}_v2.yaml = v1 + n_obs_steps 2 + val_action_mse early stop. Data: full labels (beat_block_hammer 60 after converting 40 more).
- DeltaAI worker 3687818 (2 GH200) for train/lblind_v2/s0, train/lgeom_v2/s0. Runs in parallel with debug/g1_inference (existing L-geom, inference settings) on the next Delta worker.
- Known caveat: HybridExecutor reset() on each skill switch clears the history (padded by repetition).

## GATE G1 FAILED for the first models (2026-11-27 ~12:45)
- L-blind at L0 on oracle events: 7/128 valid episodes (~5%); expert 80–100% on the same scenes. Brief: stop new work, debug.
- debug/action_replay: replaying the expert's recorded action_qpos through env.take_action on training seeds SUCCEEDS (place_object_stand seeds 0,1: success at frame ~120, final joint dist 0.047) → labels and the execution path are correct; the policy is at fault.
- Next (in order): debug/g1_inference (existing L-geom: n_act 4 vs 8, DDIM 50 vs 10; 3 tasks) → if still < 50%, the one fallback retrain: 2 observation frames (needs dataset/model/runtime support) + early stop on val action error, on the full labels (beat_block_hammer now 60).
- New E1 work held until G1 passes. A100 worker 24692419 submitted (lane job 24692312 saved + cancelled).

## E1 L0 interim + G1 risk (2026-11-27 ~12:40, A100 worker 24626542)
- Interim screening (success/valid): expert high everywhere (beat_block_hammer 15/20 lowest). P = expert on click_bell 7/7, place_container_plate, place_empty_cup 9/9, place_object_stand 5/5; P 0/4 move_can_pot, 0/4 place_shoe (P limitation, to diagnose). L-blind 0/4 so far; H with oracle events (final L-geom) 0/2 in the demo.
- Many invalid seeds (instance-level draws, unstable scenes): pick_diverse_bottles 5 valid of 20. Top-up seeds needed so every cell has 20 valid.
- **debug_policy_replay (L-geom, train seeds 0–1 of place_empty_cup, place_object_stand):** live proprio == recorded (diff 0.0). Wrist cloud valid on 98% of training frames (only frame 0 empty: no active event yet) → not the cause. Closed loop: gripper timing tracks the expert and the event pointer advances, but joint distance to the expert trajectory grows to 1–3 rad (14-joint L2) within a few chunks → compounding error, model quality. Candidates: early stopping on noise loss (both stopped at 31k), n_obs_steps = 1 (no velocity), 10 DDIM steps (RoboTwin DP: 3 obs steps, 100 inference steps).
- If G1 fails on the full L0 units: one fallback retrain (brief §7): early stop on val action error, n_obs_steps 2, keep everything else.

## Final models trained; E1 L0 queued (2026-11-27 ~01:00)
- DeltaAI worker 3683641 (2 GH200, 16.7 min, ~1.1 SU): train/lblind/s0 early stop 31k steps, best val 0.0102 (train action MSE 0.0025); train/lgeom/s0 early stop 31k, best val 0.0087 (0.0016). Checkpoints: $L3D_DATA/ckpt/{lblind_s0,lgeom_s0}/best.pt.
- Queued 50 units eval/e1/L0/<ex>/<task> (E, P, L-blind, L-geom, H × 10 train tasks; 20 seeds, click_bell 50; oracle; out results/eval/e1_L0/). Oracle-plan demo switched to the final L-geom.

## Team board and repo (2026-11-27)
- Team board (artifact, shared store): https://claude.ai/artifact/YEonnguPBwkHXfXiSSW4PP. 6 chunks × 3 experiments; claims in `chunks/*`, per-experiment names in `assignees/*`, results in `results/*`, links in `meta/links`. SUMO holds A1, C1, E1, E3.
- GitHub: git@github.com:Sumo048/l3d_proj.git; this worktree's branch is pushed as `dev` (never to main).

## PROJECT THESIS (user decision 2026-11-26 ~17:00)
- **Claim to test: 3D tools help a VLM control robots better than standard ways.** E2 (VLM arms) is the headline; E1 is supporting (core cells kept, 100-episode finals trimmed to the headline comparison).
- Arms (same VLM/tasks/seeds): full system (VLM → pointer → 3D lift → H); VLM → lift → P (prior-work style); **VLM without 3D lift** (VLM writes 3D coordinates directly); **VLM 2D-only** (pixels → table plane); reactive vs one-shot; oracle and expert ceilings.
- Standard-way reference: **published RoboTwin DP/ACT/DP3/Pi0** (not retrained) → the headline table must score our system with **RoboTwin's own evaluation protocol** (their seeds/episode counts, Easy/Hard).
- Deviation from the brief's framing (§1 questions 1–4 remain answered as supporting results).

## Reactive VLM (user request 2026-11-26 ~16:45) — extension of the brief
- User: the VLM should see subsequent frames so the system is reactive. Brief §5 says plan once from the first frame; one-shot stays as E2's baseline, and reactive re-planning is an added arm on the same seeds.
- Design: tool-calling controller (look, point, lift, surface_normal, execute_skill [H/P/L for one event], optional check_success (oracle, off by default, logged), done). The reasoner sees the current frame at each turn; budget 12 turns. Models and simulator must share one job, so the VLM runs on Delta 4-GPU nodes (reasoner GPU0, pointer GPU1, sim GPU2–3) via the x86 env $L3D_DATA/envs/vlm (never run on GPU).
- ETA: code + CPU tests ~Nov 27; first GPU run + GIF ~Nov 28 (Delta queue); reactive vs one-shot numbers ~Dec 1–3.
- Baselines (for the report): expert (ceiling); oracle contact events per executor (spec upper bound); P open-loop planner (classical); VLM + P (closest prior work: MAESTRO / Embodied-R1 style); L-blind, field ablation, noise sweep; RoboTwin's published DP Easy/Hard (RGB reference, not retrained); for reactive: the same system planning once.

## Labels done (except one task) → final training started (2026-11-26 16:30)
- A100 interactive worker 24513899 (15:16–16:16) finished labels for pick_diverse_bottles, move_can_pot, place_bread_basket, click_bell, press_stapler and beat_block_hammer s0. Totals in train_cache: 9 tasks with 56–60 episodes, **beat_block_hammer 20** (s1, s2 pending; one attempt used each when killed to make room for the demo).
- **Deviation (decision 2026-11-26):** train the final models now with beat_block_hammer at 20 episodes instead of waiting another Delta queue wait for its last 40; the two hammer units stay queued but will not feed these models (train once, no reruns). convert/L0 run on the login node (555 episodes total) and marked done; its deps on the two hammer units dropped.
- DeltaAI worker 3683641 (2 GH200) submitted for train/lblind/s0 and train/lgeom/s0 (~40 min each at 42 steps/s).
- Delta A100 interactive worker 24626542 submitted (other project's 24626529 saved + cancelled) for demo/pipeline/preview4_oracle and the two hammer units.

## Full pipeline demo, VLM plans: 0/4 (2026-11-26 15:20–15:40, preview L-geom, executor H)
- place_empty_cup s0: cup off-camera → lift on table. s1: VLM chose right arm for a cup on the left → plan_fail:no_feasible_orientation. place_container_plate s0: VLM grasp point on the plate centre, not the container; skill closed on the plate as told. s1: ran to the end, no success (not yet inspected).
- All four failures trace to the VLM specification. Queued demo/pipeline/preview4_oracle (same seeds, oracle events) at the front of the manifest to separate specification from execution.
- Compressed GIFs (1–2.3 MB) published on the status page, Robot demos tab.

## First end-to-end pipeline GIF (A100 interactive worker 24513899, 2026-11-26 15:20)
- pipeline_place_empty_cup_H_vlm_s0.gif: all panels render (first frame → reasoner plan → pointer pixels → lifted 3D events re-projected → H rollout with phase labels: planner free-space, then learned skill near contact). Outcome FAILURE.
- Cause: in eval seed 100000 the cup is outside the head camera's view (oracle cup projects to u = 336 px in a 320 px image; coaster projection matches the image, so the geometry is right). The pointer marked the image edge; the lift hit the table (z = 0.740). On training seeds the cup is visible in 98% of episodes, so this is a rare scene.
- place_container_plate seed 0: container IS in view (u = 297) → its 27 cm contact error is a genuine VLM error (wrong arm, point off the container).
- **E2 attribution gets a third category: target not visible in the first frame** (computed from oracle object poses projected through the first-frame camera), separate from specification failure and execution failure.
- To make room for the demo in this worker: moved the demo unit to the front of the manifest; killed label units pick_diverse_bottles s2 (re-claimed, demo needed 8 cpus) and beat_block_hammer s1 (demo then claimed). Each used 1 of 2 attempts; saved episodes are kept.

## Preview model done + first VLM-vs-oracle numbers (2026-11-26 12:30)
- Preview L-geom early-stopped at 55k steps (~22 min), best val 0.0059, final train 0.0028. DeltaAI worker 3682716 then ran vlm/demo_plans/L0; 29 min total, exited cleanly.
- VLM demo plans: 6/6 frames ok (grasp→place on place tasks, press on stapler).
- **VLM vs oracle (screening, 5 frames with cached oracle on the same seed):** target points 0.8–2.2 cm on place tasks (7.5 cm on press); contact points 3.3–27 cm; arm choice differs from the expert in 3/5 events. Several VLM grasp points lie at z = 0.740 = table height → lift likely reading table depth beside the object (median window). Candidate E2 finding; brief specifies median depth, kept as is for now.

## Preview training + demo chain (2026-11-26 ~12:00)
- Converted 308 train-seed episodes (7 tasks; 4 complete: place_empty_cup 56, place_container_plate 60, place_object_stand 60, place_shoe 60; partial: pick_diverse_bottles 53, move_can_pot 20) in 3.5 min on the login node.
- **Preview L-geom (train/lgeom/preview4, DeltaAI job 3682716, 1 GH200):** real data trains at **42 steps/s** at batch 256 (mock was 16). 42,379 train samples, 31 val episodes. Val loss 0.061 @1k → 0.0087 @15k, train ≈ 0.007. Not an E1 model (ckpt/lgeom_preview4).
- Queued: vlm/demo_plans/L0 (aarch64, runs in the same DeltaAI worker after training) → demo/pipeline/preview4 (x86 shared-GPU; H executor with the preview ckpt on VLM plans; place_empty_cup + place_container_plate, seeds 0–1).
- Simulator first frames for the demo exist (place_container_plate s0–1, place_empty_cup s0–1, press_stapler s0); colours checked.

## A40 interactive worker 24516197 (2026-11-26 10:35–11:35, ~4 SU) — first label generation
- Shared-GPU packing works: 16 sim units at once on 4 A40s (4 cpus each); no OOM or crash so far.
- Labels complete for place_empty_cup, place_shoe, place_container_plate, place_object_stand (3 shards × 20 each; 19 in one shard because the shard count included oracle eval-seed episodes → fixed in generate.py). Typical tries per 20 saved: 19–40 (unstable scenes, expert failures).
- **P on place_empty_cup:** pre-grasp fix check with cameras OFF still 0/4, but every planned step succeeded (L3D_P_DEBUG). With cameras ON (`--cameras`): **4/4 valid seeds succeed**; the cameras-on GIF on seed 0 also succeeds. Cause of the cameras-off failure inside RoboTwin is UNEXPLAINED; episode time is ~2 s either way. **Rule: all evaluation runs keep cameras on** (rollout default changed; `--no-cameras` only for testing). The earlier cameras-off result (P 0/4, E 3/4) is superseded.

## Queue at 2026-11-26 01:00
- No worker has started (6 queued). A100 interactive worker 24513899: 7 ahead (best chance). H200 24542814: 31 ahead (its 21:28 estimate did not hold). A40 interactive 24516197: 18 ahead. A new 4-GPU A100 preempt job is now estimated 2026-11-30 14:22.

## H200 worker (user-approved 2026-11-25 17:30, ~24 SU)
- 24542814 l3d_worker_gpu_h200i: gpuH200x8-interactive, 4 GPU, 48 cpus, 160g, 1 h; est. start 21:28 (A100 preempt est. 11-26 12:35, A40 preempt 14:40).
- H200 billing weights: CPU=500, Mem=24G, GPU=6000 → kept ≤12 cpus/GPU so CPU billing ≤ GPU billing. Check actual `sacct -o AllocTRES` billing after the run.
- Sim units trimmed to 4 cpus / 12 GB (3 per GPU, ~12 concurrent). H200 rendering UNVERIFIED (A100 works).

## Queue reality check (2026-11-25 12:00)
- 5 GPU workers queued since 03:15–04:30, none started. A40-interactive 4-GPU worker went from 14 ahead (08:00) to 21 ahead (12:00); A40 preempt estimate slipped to 2026-11-26 ~14:30. Low fairshare lets newer jobs pass us.
- Response: more work per allocation. Worker now packs shared-GPU sim units (gpus=0, render) on the least-loaded GPU; 34 pending sim units switched to gpus 0 / 6 cpus / 16 GB, so a 4-GPU, 64-CPU node runs ~10 at once instead of 4. Tested locally (6 units, 2 fake GPUs, 8 cpus: 4 concurrent, 3/3 per GPU, clean exit). GPU memory per sim process on a real node is UNVERIFIED.

## First P vs expert (A40 job 24484160, 2026-11-25 04:02, 22 min, ~0.4 SU)
- Label smoke + check PASS on place_empty_cup (0.2/0.5 mm) and click_bell (0.7 mm). 4 of 10 train tasks now checked in sim.
- **P vs E (L0, eval seeds 0:5): click_bell P 2/2 = E 2/2; place_empty_cup P 0/4 vs E 3/4 (4 valid).** GIF shows P's fully-open gripper knocking the cup over. Fix: P opens only to the spec's finger-contact gap + 4 cm (gripper value from a gap fit on 1052 recorded frames: gap ≈ 0.0863·g + 0.0041 m); fully open without a closing axis. Unit check/P_pregrasp/place_empty_cup queued to verify.
- click_bell: 3 of 5 L0 eval seeds draw the held-out bell (L1) and are invalid; L0 cells for click_bell need ~2.5× seeds.
- Frame tests: fingertip FK matches sim links; only a loose 6 cm TCP bound failed (6.01 cm) → 7 cm. Depth lift is within 1–4 mm horizontally; the test compared visible-surface points to the cup's base origin → now checks xy < 1 cm and z within the cup.
- Timing: P ≈ 20 s/episode, E ≈ 2–7 s/episode on A40 (cameras off).
- Worker 24516197 (A40 interactive, 4 GPU, 1 h) submitted after saving + cancelling lane job 24516099.

## Pipeline wiring (2026-11-25 ~04:30)
- Manifest: 30 label units + 3 demo first-frame units (ready, x86 GPU) → convert/L0 (x86 CPU, deps = all label units) → train/lblind/s0, train/lgeom/s0 (aarch64 GPU, DeltaAI, 100 min windows, resume).
- Submit when labels finish: CPU worker `sbatch slurm/worker_cpu.sbatch`; DeltaAI worker `ssh -o BatchMode=yes gh-login.delta.ncsa.illinois.edu 'cd $L3D_DATA/code_mirror && sbatch --gpus-per-node=2 slurm/deltaai/worker.sbatch'` (sync_mirror.sh first).
- **Leakage found and blocked:** oracle.get_plan caches expert runs on EVAL seeds (100000+) into data/labels/, the training-label folder. convert.eligible now requires seed < 100000, and list_cache skips eval seeds; test added. Two eval-seed files already in data/train_cache are now ignored by the loader.
- Press target: now the displaced surface point (contact + tcp_end − tcp_at_first_contact) for oracle, P (TCP goal uses measured 0.043 m TCP–fingertip offset; refine from press labels) and VLM (2 cm stroke).
- End-to-end demo: scripts/demo_pipeline.py + scripts/demo_gpu.sh + slurm/deltaai/vlm_plan.sbatch; sim parts untested.

## First measurements
- Policy training on 1 GH200 (DeltaAI), lgeom, batch 256, workers=0, mock data: ~16 steps/s at 300 steps → 100k steps ≈ 1.7 h per run (real data loading may be slower).

## Status page
- Artifact: https://claude.ai/artifact/CvqfDhkAvhycPMPQKVn89A (source debug/artifact/l3d_status.html, GIF scripts scripts/make_status_gifs_vlm.py, make_mock_ckpt.py, make_policy_gif.py). Republish the same file path to update.

## Gates
- G1 (trinity v2 models, 2026-11-29): screening L-geom 54% pooled at L0 = pass; L-blind 34% = fail. 100-episode finals: L-geom s0 48.6%, 3-seed mean 36%, i.e. below 50% (see Chunk B section). G2: not reached.

## Spend log
| date | job | partition | SU / CPU-h | purpose |
|---|---|---|---|---|
| 2026-11-24 | DeltaAI 3673688, 3673759, 3674017, 3674246 | ghx4-interactive, 1 GPU | ~1.2 SU (3m + 13m + 8m + 11m at ~2 SU/GPU-h) | VLM env bring-up + sanity (+ rerun after colour fix) + training throughput |
| 2026-11-25 | Delta 24484160 | gpuA40x4-interactive, 1 GPU | ~0.4 SU | P vs E, label smoke on 2 tasks |
| 2026-11-25 | Delta 24504732 | gpuA100x4-interactive, 1 GPU | ~0.6 SU | sim rerun with fixes |
| 2026-11-24 | Delta 24492760 | gpuA100x4-interactive, 1 GPU | ~0.55 SU (16.5 min at ~2 SU/GPU-h) | first sim run |
| 2026-11-24 | Delta 24455592 etc. (Track E drain test), 24455666 (Track A build) | cpu-interactive / cpu | <2 CPU-h | manifest cross-node test, env build |

## Deviations from the brief
- A6000 → A40 (none on Delta).
- Manifest path moved out of repo (A2).
- DP head written from scratch (same ConditionalUnet1D+FiLM design) instead of copying RoboTwin's XPolicyLab DP code.
- beat_block_hammer trained with 20 episodes (brief: 50–100 per task); other 9 tasks 56–60.
- Policy size 22.1M params (brief: about 10–20M); accepted, test bound 25M.

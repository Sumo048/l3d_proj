# Project brief (verbatim substance of the user's brief, 2026-11-24)

## 1. Goal
Two-level manipulation system in simulation (RoboTwin 2.0).
- High level: open-source VLM reads scene image + instruction and writes a short list of 3D contact events (where the gripper contacts, from which direction, how fingers close, where the object goes). 2D→3D via depth.
- Low level: small learned skills execute events. Inputs: event spec, proprioception, optionally a small local point cloud. Never RGB or language.
- Tools: VLM calls skills plus classical 3D tools (pixel lifting, motion planner, optional grasp generator).

Questions measured:
1. Does a learned executor with no appearance input hold success on unseen objects, randomized scenes, held-out tasks given good specs?
2. Does a learned executor with local geometry tolerate spec errors better than an open-loop planner executing the same spec?
3. Which spec fields are necessary?
4. With a real VLM, do failures come from the spec or the execution?
Course project, 2–3 weeks compute. Clean proof of concept with honest numbers. A clear negative result is acceptable; an unfinished pipeline is not.

## 2. Done
`results/report.md` with: Table 1 success by executor × generalization level, oracle specs (E1); Figure 1 success vs spec noise per executor (E1); Table 2 field ablation (E1); Table 3 success with VLM specs, VLM 3D error, failure attribution (E2); Table 4 held-out tasks (E3) if reached; "what was and was not run" with every deviation. Code reproduces each table from cached artifacts with one command. `docs/STATE.md` kept current. Stop when E1+E2 complete or a gate fails. E3/E4 only if budget remains.

## 3. Operating constraints
- Queue is the bottleneck: do all non-GPU work without jobs. Never submit code that hasn't passed a dry run; every stage has `--smoke` (few steps, one episode). Worker jobs drain a manifest (one unit per line: pending/running/done/failed + deps), claim with a file lock, pack GPU training with CPU rollouts, keep pulling until walltime, exit if nothing ready. Keep a few workers queued while units remain; cancel when empty. Resumable/idempotent: checkpoint every few minutes, done-marker per unit, eval shards append per episode. Honest walltimes.
- Budget: train only what §7 lists, no sweeps. One seed until G1; 3 seeds only for final executor comparison. Screening 20 episodes/cell, final 100. Total <150 GPU-h. Cache every expensive artifact; never recompute.
- Subagents: orchestrator delegates; self-contained briefs; short returns; logs to disk; verify labels/frames/eval loop code.
- Boundaries: work inside repo + scratch; no pushing, no deleting outside repo, no paid APIs. Record assumptions in STATE.md.

## 4. Environment: RoboTwin 2.0
Facts to confirm against code: 50 dual-arm tasks, parallel-jaw grippers, 5 embodiments, 731 objects/147 categories. Objects annotated with contact/grasp points, functional points, placement points, key axes (oracle source). Easy (clean) and Hard (domain-randomized: clutter, backgrounds, lighting, table height). Scripted experts on a manipulation API; data-collection pipeline; cuRobo and mplib planners. Pre-collected 100k+ trajectories (check whether depth, object ids, per-episode scene info are stored). Policy integrations DP, DP3, ACT, Pi0 with a "deploy your policy" interface — use it for our executors. Published DP Easy/Hard results are the RGB reference.

Tasks (verify against expert code; swap freely, record final split):
- Train (~10): pick_diverse_bottles, place_empty_cup, place_container_plate, place_object_stand, place_shoe, move_can_pot, place_bread_basket, click_bell, press_stapler, beat_block_hammer.
- Held out (3–4): click_alarmclock, place_mouse_pad, place_phone_stand, place_bread_skillet.
Rule: each held-out task uses only event types and field combinations that occur in training.

Levels: L0 train tasks, seen instances, clean. L1 train tasks, held-out instances (split instance ids per category; exclude test ids from training). L2 train tasks, domain-randomized. L3 held-out tasks.

## 5. Contract: see contracts/event_schema.json and l3d/events.py
Robot base frame, metres. contact_points: 1 (centre) or 2 (finger landing points → closing axis). approach_dir: unit vector of travel into contact. target_point: where object ends up (place) or press stroke end. waypoints ≤4 optional. mask: which optional fields present; train with random field dropout. A task = ordered list of events; plan made once from first frame; execution closed-loop.

## 6. Labels (hindsight relabelling)
Route A: instrument the expert (hooks on manipulation API calls; true contacts from sim finger–object contacts + annotations; save wrist depth; costs sim time). Route B: offline heuristics on pre-collected data (gripper transitions, FK fingertips at closure, approach from preceding EE motion, target from release; press has no gripper transition; depth may be missing). Pick cheapest route passing the label test on every train task. Expected: Route A, 50–100 episodes/train task, if dataset lacks depth.
Label test (before any training), 20 episodes/task: contact points within 5 mm of object surface; labelled arm = acting arm; replaying oracle events through planner executor P succeeds at close to expert rate. Render 10 labelled frames/task to debug/labels/ and look at them.
Coordinate frames are the most likely silent bug: one function per transform, unit-tested against sim ground truth, used everywhere.

## 7. Executors
- P (planner): open-loop: plan to pre-contact pose along approach_dir, move in, actuate gripper, plan to target_point. RoboTwin's planner. Not trained.
- L-blind: learned multi-skill diffusion policy on event tokens + proprio. Trained once.
- L-geom: same + local point cloud. Trained once.
- H (hybrid): P for free-space until ~8 cm from contact, then L-geom. Not trained.
Two training runs + 2 extra seeds of the better learned executor after G1.
Policy defaults (change if impractical, record): inputs joint positions, both EE poses by FK (pos + 6D rot), gripper widths, tokens for current and next event; each 3D point in base frame and relative to acting EE. L-geom: 256 points from acting arm's wrist depth within 15 cm of gripper, in gripper frame, small PointNet, depth noise. Output: action chunks in RoboTwin default action space, DP head (start from RoboTwin DP code, replace image encoder), 10–20M params, DDIM ~10 steps. One network, skill as token. Augment: Gaussian jitter on contact/target points with std ~U(0,1 cm), up to 10° on directions, action labels stay true; same for L-blind; random field dropout. "Event done" head from hindsight segmentation. AdamW lr 1e-4, batch 256, early stop on val loss; one fallback lr. Should take a few GPU-h each.

## 8. Tracks
A env+labels (install, downloads, route, instance split, label test). B policy+training (loader, L-blind, L-geom, train script with resume and --smoke; done: CPU smoke passes, overfits 5 episodes; can start on mock data). C eval harness (executor interface, P and H, sharded headless rollouts, per-episode log, aggregation + bootstrap CIs; done: oracle events through P near-expert on 2 tasks). D VLM (serving, pointing prompts, 2D→3D lifting, offline spec cache, 3D error metric; done: 20-image sanity check, cache for one task). E manifest+reporting (worker job, manifest tooling, queue priming, report generator; done: fake manifest of sleep units drains across two workers).
Speed: P and L-blind need no camera rendering — disable if possible. VLM calls offline from saved first frames. Same eval seeds for every executor (paired).

## 9. Experiments and gates
E1 oracle specs: P, L-blind, L-geom, H on L0, L1, L2. Noise sweep: contact points perturbed 0, 0.5, 1, 2, 4 cm (random direction) at L0, L1. Field ablation on best learned executor: centre only; +approach_dir; +closing axis; +target point. H1: clean oracle → learned executors keep ≥0.8 of L0 success at L1 and L2. H2: under noise L-geom degrades slower than P and L-blind.
G1 (after E1 screening, 20 eps): if learned executors <50% at L0 with clean oracle specs, stop, debug labels/frames, report. If H1 fails but L0 fine, continue and report. Only after G1: 100-episode evals and 2 extra seeds.
E2 VLM in loop on L0–L2. Reasoner Qwen3.6-27B (quantize to fit one 48 GB GPU). Pointer: grounding-tuned 8B as a tool for contact/finger/target points; try Embodied-R1.5, then RynnBrain-8B, then Molmo2-ER or MolmoPoint-8B; first that loads and passes sanity check. Lifting: median depth in small window, intrinsics+extrinsics → base frame; sim depth + noise. Report VLM 3D error vs oracle per field; success per executor; failure attribution on paired seeds (VLM fails & oracle succeeds = spec failure; both fail = execution/interface). H3: most of oracle–VLM gap is spec error above E1 tolerance.
G2: if pointer median contact error > the 50%-success tolerance from E1 for every executor, report and skip E3.
E3 held-out tasks, best executor, oracle + VLM, L3. E4 stretch: second pointer; verify-and-retry; GraspGen; second embodiment; RGB DP baseline.
Stats: paired bootstrap 95% CIs over episodes (and seeds). Don't call differences <~10 pts effects unless CI excludes 0.

## 10. Reporting
Report failures, skipped stages, unverified items. Mark numbers screening (20) or final (100). Hypothesis → measurement → held or not. Too-good results: check leakage (task identity in tokens, test instances in training, oracle fields in VLM arm). Final message: four tables, 2–3 findings, deviations, GPU-hours used.

## 12. Links
RoboTwin code https://github.com/robotwin-Platform/RoboTwin (cloned at $L3D_DATA/third_party/RoboTwin, commit ea8b211); docs https://robotwin-platform.github.io/doc/ ; objects http://robotwin-platform.github.io/doc/objects/ ; leaderboard https://robotwin-platform.github.io/leaderboard ; paper arXiv 2506.18088 ; DP arXiv 2303.04137.
Models: Qwen3.6-27B https://huggingface.co/Qwen/Qwen3.6-27B ; Embodied-R1.5 arXiv 2606.11324 (find weights) ; Embodied-R1 arXiv 2508.13998 ; RynnBrain arXiv 2602.14979 (find) ; Molmo2-ER arXiv 2605.02881 (find) ; MolmoPoint arXiv 2603.28069 (find) ; vLLM (find official repo).
3D tools: GraspGen https://github.com/NVlabs/GraspGen , ckpts https://huggingface.co/adithyamurali/GraspGenModels , arXiv 2507.13097.
Prior work: Contact-Anchored Policies https://cap-policy.github.io/ , code https://github.com/jeffacce/cap-policy , arXiv 2602.09017 ; MAESTRO arXiv 2511.00917 ; A0 arXiv 2504.12636 ; 3D HAMSTER arXiv 2606.31329 ; Scaffolding Dexterous Manipulation with VLMs arXiv 2506.19212 ; GOTT https://dex-gott.github.io/ ; Point-It-Out arXiv 2509.25794.

# F1: held-out tasks with planner P (screening)

Run by lucky on trinity-0-13 (CMU), 2026-12-01, branch exp/f-lucky. **All numbers are screening** (20 seed indices per
task; place_bread_skillet 80 because the expert fails on about half its seeds). F2 was cut for Dec 3 and not run.

## Setup
- Tasks: the four held-out tasks (configs/tasks.yaml split heldout): click_alarmclock, place_mouse_pad, place_phone_stand,
  place_bread_skillet. Level L3 (demo_clean, simulator seed 400000 + index). No retraining: P is the planner executor.
- Plan sources: oracle (expert labels), VLM full arm (lifted 3D points), VLM 2d arm (points on the nominal table plane).
  VLM = Qwen3.6-27B-FP8 reasoner + Embodied-R1.5 pointer, corrected arm prompt (no armfix), planned on trinity with
  vLLM 0.32.0 on an RTX 6000 Ada (FP8 runs as Marlin weight-only there).
- P variants: plain P (as in A1/E2) and P-robust (`--p_robust`, the A2 fallbacks; on oracle specs also
  `--oracle_place_ref rest`, A2 round 2).
- Table A pairs all six arms on (task, seed) units valid in every arm, so a seed counts only if the expert produced a
  label for it. Table B pairs the two VLM arms only and keeps seeds without an expert label.
- 95% paired-bootstrap CIs (10,000 resamples). Full tables: f1_heldout.md; CSVs: f1_heldout_rates.csv,
  f1_heldout_diffs.csv; f1_heldout_table4.csv is in the format l3d/report/build.py renders as Table 4.

## Results (Table A, n = 94 units)

| task | n | P oracle | P VLM full | P VLM 2d | P-robust oracle |
|---|---|---|---|---|---|
| pooled | 94 | 24.5 [16.0, 33.0] | 11.7 [5.3, 18.1] | 0.0 | 26.6 [18.1, 35.1] |
| click_alarmclock | 18 | 100 | 61.1 [38.9, 83.3] | 0.0 | 100 |
| place_mouse_pad | 20 | 20.0 [5.0, 40.0] | 0.0 | 0.0 | 20.0 [5.0, 40.0] |
| place_phone_stand | 17 | 0.0 | 0.0 | 0.0 | 0.0 |
| place_bread_skillet | 39 | 2.6 [0.0, 7.7] | 0.0 | 0.0 | 7.7 [0.0, 17.9] |

P-robust on VLM plans gives exactly the same outcome as plain P on every unit (both arms).

Paired differences, pooled (percentage points):
- **VLM full − VLM 2d: +11.7 [5.3, 18.1]** (Table B, 138 units incl. seeds without an expert label: +8.0 [3.6, 13.0]).
  All of it comes from click_alarmclock: full 11/20 vs 2d 0/20.
- Oracle − VLM full: +12.8 [6.4, 19.1] (plain P); +14.9 [8.5, 22.3] (P-robust).
- P-robust − P on oracle specs: +2.1 [0.0, 5.3]; on VLM specs: 0.

## Why episodes fail (valid episodes, plain P unless noted)
- **click_alarmclock.** Oracle 18/18. VLM full 11/20: 4 press-plan failures, 1 no feasible orientation, 4 executed
  without success. VLM 2d 0/20: 9 executed without success, 6 press-plan failures, 3 no feasible orientation,
  2 pre-contact plan failures. The 2d arm puts the press point on the nominal table plane (z = 0.74 m on all 20
  seeds; full arm median 0.861 m), below the button.
- **place_mouse_pad.** Oracle 4/20; all 20 plans execute to the end. RoboTwin's success check also needs the mouse's
  orientation within a tolerance, and P does not control the placed object's orientation. VLM 0/20 on both arms
  (18/20 execute to the end).
- **place_phone_stand.** 0 everywhere. With oracle specs P fails to plan the hover above the stand (17/17; P-robust
  gets past the hover on 4 and then fails to plan the lower step). VLM plans: hover fails on 14/20, the other 6 execute without success. This
  is a planner limit; the specs never get tested.
- **place_bread_skillet.** The expert produces a label on 39 of 80 seeds. Oracle P 1/39, P-robust 3/39. VLM 0/78 on
  both arms: the hover of the third event fails on 77/78 (1 no feasible orientation). Every VLM plan (78/78, both arms)
  is grasp skillet, grasp bread, place bread. The expert's plan has a fourth event that moves the skillet towards the
  middle first. Without it, the place target is the skillet's original position on the other arm's side, out of
  the placing arm's reach (seed 3: VLM target y = -0.23 m for the left arm; oracle target y = +0.05 m after the right
  arm moves the skillet to y = -0.02 m).

## Reading
- On held-out tasks the lifted (full) specs beat the 2d specs only where the contact point is above the table
  (alarm-clock button). On the other three tasks no arm succeeds, so the comparison carries no information there.
- Most failures are not spec-accuracy failures. They come from P (phone stand hover, mouse orientation) or from the
  VLM's task decomposition (missing skillet move).
- The expert itself is not deterministic on some L3 seeds: a seed whose first expert run failed can get a label on a
  later run. scripts/drop_stale_noplan.py removes such no_plan rows so those seeds are played; 15 rows were affected
  (bread skillet 14, phone stand 1).

## Files
- episodes/: one rollout row per episode (48 jsonl files: task x variant x plan source x shard).
- vlm_plans/: the VLM plans used (full arm <task>_L3.jsonl, 2d arm <task>_L3_2d.jsonl). place_bread_skillet seeds
  21 and 53 have no plan: sim_frames skipped them as unstable scenes (bread, skillet), so those rows are invalid.
- Rebuild: `PYTHONPATH=. python scripts/f1_heldout.py results/eval/f1/episodes/*.jsonl --out_prefix results/eval/f1/f1_heldout`
- Re-run on a trinity node: scripts/chunk_f_node.sh (oracle, vlm stages), scripts/vlm_arms_trinity.sh (VLM plans).

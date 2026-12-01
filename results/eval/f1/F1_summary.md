# F1: held-out tasks with planner P (final)

Run by lucky on trinity-0-13 (CMU), 2026-12-01, branch exp/f-lucky. **Final numbers: 100 seed indices per task**
(place_bread_skillet 200, because the expert labels only about half its seeds). A 20-seed screening pass ran first on
the same seeds; its numbers are superseded by these.

## Setup
- Tasks: the four held-out tasks (configs/tasks.yaml split heldout): click_alarmclock, place_mouse_pad, place_phone_stand,
  place_bread_skillet. Level L3 (demo_clean, simulator seed 400000 + index). No retraining: P is the planner executor.
- Plan sources: oracle (expert labels), VLM full arm (lifted 3D points), VLM 2d arm (points on the nominal table plane).
  VLM = Qwen3.6-27B-FP8 reasoner + Embodied-R1.5 pointer, corrected arm prompt (no armfix), planned on trinity with
  vLLM 0.32.0 on an RTX 6000 Ada (FP8 runs as Marlin weight-only there).
- P variants: plain P (as in A1/E2) and P-robust (`--p_robust`, the A2 fallbacks; on oracle specs also
  `--oracle_place_ref rest`, A2 round 2).
- Table A pairs all six arms on (task, seed) units valid in every arm. A seed counts only if the expert produced a
  label for it: 92 of 100 for the alarm clock, 99 for the mouse pad, 77 for the phone stand, 92 of 200 for bread
  skillet. Table B pairs the two VLM arms only and keeps seeds without an expert label.
- 95% paired-bootstrap CIs (10,000 resamples). Full tables: f1_heldout.md; CSVs: f1_heldout_rates.csv,
  f1_heldout_diffs.csv; f1_heldout_table4.csv is in the format l3d/report/build.py renders as Table 4.

## Results (Table A, n = 360 units)

| task | n | P oracle | P VLM full | P VLM 2d | P-robust oracle | P-robust VLM full |
|---|---|---|---|---|---|---|
| pooled | 360 | 32.8 [28.1, 37.8] | 16.4 [12.8, 20.3] | 0.8 [0.0, 1.9] | 33.9 [29.2, 38.9] | 16.7 [13.1, 20.6] |
| click_alarmclock | 92 | 100 | 64.1 [54.3, 73.9] | 1.1 [0.0, 3.3] | 100 | 65.2 [55.4, 75.0] |
| place_mouse_pad | 99 | 24.2 [16.2, 33.3] | 0.0 | 2.0 [0.0, 5.1] | 24.2 [16.2, 33.3] | 0.0 |
| place_phone_stand | 77 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| place_bread_skillet | 92 | 2.2 [0.0, 5.4] | 0.0 | 0.0 | 6.5 [2.2, 12.0] | 0.0 |

Paired differences, pooled (percentage points):
- **VLM full − VLM 2d: +15.6 [11.7, 19.4]** (Table B, 492 units including seeds without an expert label:
  +11.8 [8.9, 14.6]). Almost all of it comes from click_alarmclock: full 61/100 vs 2d 1/100 (Table B).
- Oracle − VLM full: +16.4 [12.5, 20.3] (plain P); +17.2 [13.3, 21.1] (P-robust).
- P-robust − P: +1.1 [0.3, 2.2] on oracle specs (all from bread skillet, 6 vs 2 successes); +0.3 [0.0, 0.8] on VLM
  specs.

## Why episodes fail (valid episodes, plain P unless noted)
- **click_alarmclock.** Oracle 92/92. VLM full 61/100: 18 press-plan failures, 8 with no feasible orientation, 13
  executed without success. VLM 2d 1/100: 50 executed without success, 24 press-plan failures, 17 no feasible
  orientation, 8 pre-contact plan failures. The 2d arm puts the press point on the nominal table plane (z = 0.74 m on
  every seed; full arm median 0.861 m), below the button.
- **place_mouse_pad.** Oracle 24/99. Every oracle plan executes to the end. RoboTwin's success check also needs the
  mouse's orientation within a tolerance, and P does not control the placed object's orientation. VLM full 0/100
  (92 execute to the end), VLM 2d 2/100.
- **place_phone_stand.** 0 everywhere. With oracle specs P fails to plan the hover above the stand (77/77; P-robust
  gets past the hover on 11 and then fails to plan the lower step). VLM plans: hover fails on 64/100, the other 35
  execute without success. This is a planner limit; the specs never get tested.
- **place_bread_skillet.** The expert labels 92 of 200 seeds. Oracle P 2/92, P-robust 6/92. VLM 0/192 on both arms:
  the hover of the third event fails on 191/192 (1 no feasible orientation). Every VLM plan (192/192, both arms) is
  grasp skillet, grasp bread, place bread. The expert's plan has a fourth event that moves the skillet towards the
  middle first. Without it, the place target is the skillet's original position on the other arm's side, out of
  the placing arm's reach (seed 3: VLM target y = -0.23 m for the left arm; oracle target y = +0.05 m after the right
  arm moves the skillet to y = -0.02 m).

## Reading
- On held-out tasks the lifted (full) specs beat the 2d specs where the contact point is above the table (the alarm-clock
  button: 64% vs 1%). On the other three tasks neither arm succeeds (mouse pad 0 vs 2%), so the comparison carries
  little information there.
- Most failures are not spec-accuracy failures. They come from P (phone stand hover, mouse orientation) or from the
  VLM's task decomposition (missing skillet move).
- Even on the alarm clock the VLM plans fall short of the oracle (64% vs 100%), mostly through press-plan failures.
- The expert itself is not deterministic on some L3 seeds: a seed whose first expert run failed can get a label on a
  later run. scripts/drop_stale_noplan.py removes such no_plan rows so those seeds are played. Each oracle stage ran
  it twice; 26 rows were affected over the screening and final runs.

## Files
- episodes/: one rollout row per episode (task x variant x plan source x seed range x shard).
- vlm_plans/: the VLM plans used (full arm <task>_L3.jsonl, 2d arm <task>_L3_2d.jsonl). place_bread_skillet seeds
  21 and 53 have no plan: sim_frames skipped them as unstable scenes (bread, skillet), so those rows are invalid.
- Rebuild: `PYTHONPATH=. python scripts/f1_heldout.py results/eval/f1/episodes/*.jsonl --numbers final --out_prefix results/eval/f1/f1_heldout`
- Re-run on a trinity node: scripts/chunk_f_node.sh (oracle, vlm stages), scripts/vlm_arms_trinity.sh (VLM plans).

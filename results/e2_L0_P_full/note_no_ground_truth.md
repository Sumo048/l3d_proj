# L3D L0 screening, planner P on the full (depth-lift) VLM specs: what makes up the 160, and how the 15 no-ground-truth episodes were counted

Source: manifest units `eval/e2/L0/P/full/<task>`, rows in `$L3D_DATA/results/eval/e2_L0/P_full_<task>.jsonl` (Delta, `/work/hdd/bjmd/sbhattacharya5/l3d`). All 160 counted rows come from one code version (git `1452509`), run 2026-11-29 19:01–20:08 CST. Executor: planner P (the original version, without the later `--p_robust` fallbacks). Plans: the arm-corrected VLM plans `cache/vlm_plans/<task>_L0_armfix.jsonl` (the reasoner prompt stated the left/right convention backwards; every event's arm was swapped, the same for all arms). Simulator seed = 100000 + seed. Read only: nothing was re-run for this export.

## The 160

The runs asked for seeds 0–19 per task (0–49 for click_bell). An episode is in the 160 if the seed has a first frame and therefore a VLM plan. A seed with no first frame (the scene was unstable, or drew an object instance outside the L0 split) is recorded as invalid (`no_plan:LookupError`) and is not counted: 70 such rows. 160 valid episodes, 53 successes (33%).

| task | n | seeds |
|---|---|---|
| beat_block_hammer | 20 | 0–19 |
| click_bell | 27 | 0, 1, 2, 4, 5, 6, 7, 9, 14, 15, 16, 18, 21, 23, 26, 27, 30, 31, 35, 36, 37, 39, 40, 43, 46, 47, 49 |
| move_can_pot | 15 | 0–11, 14, 15, 19 |
| pick_diverse_bottles | 5 | 0, 9, 13, 14, 15 |
| place_bread_basket | 11 | 0, 1, 4, 5, 6, 7, 9, 10, 11, 16, 18 |
| place_container_plate | 15 | 0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 13, 14, 17, 18, 19 |
| place_empty_cup | 20 | 0–19 |
| place_object_stand | 15 | 0, 3–10, 12, 14–18 |
| place_shoe | 17 | 0, 1, 3–8, 10–15, 17, 18, 19 |
| press_stapler | 15 | 0, 1, 3, 6, 7, 8, 10–15, 17, 18, 19 |

The CSV has every row: `in_160` = 1 for the 160, 0 for the 70 excluded ones (with `invalid_reason`).

## The 15 episodes with no ground truth

These are 15 of the 160 for which there is no valid ground-truth (oracle) episode on the same seed, so the planner was never scored on the true contacts there:
- 11 seeds have no oracle label at all: RoboTwin's expert failed, or the seed's instance was outside the L0 split when labels were made.
- 3 have a label file now, but there was none when the oracle P run was made, and that run recorded no plan for them: beat_block_hammer 4 and 16, place_bread_basket 11.
- 1 had an oracle episode whose setup timed out, which was relabelled invalid: pick_diverse_bottles 0.

All 15 VLM episodes failed. They are listed in the CSV with `oracle_P_episode` = `invalid`. How they were counted:

1. **Success rate (53/160 = 33%) and the paired lift-vs-2D and lift-vs-no-lift comparisons: included, as failures.** They are valid VLM episodes, so they stay in the denominator. The 2D-only and no-lift arms have the same 160 seeds, so the paired comparisons pair them across arms.
2. **Failure attribution (C3): counted separately, never as spec or execution failures.** 14 are `unpaired_failure` (failed, target visible, no valid oracle episode to compare against) and 1 is `target_not_visible` (pick_diverse_bottles 0: an oracle contact or target point lies outside the head-camera image).
3. **3D spec error (C3): the 11 seeds with no oracle label are excluded,** because there is nothing to compare the VLM's points with. The error table therefore has 149 frames. The other 4 have labels and are included.

To reproduce exactly, use the same 160 (task, seed) pairs, count episodes on unlisted seeds as not run, and keep the 15 in the success-rate denominator as ordinary episodes.

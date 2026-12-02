# Chunk E: reactive vs one-shot VLM, planner P, L0, all 10 training tasks (screening, grogu, 2026-12-02)

Run on grogu-2-5 (8x RTX A6000, CMU), branch exp/e-aryan, run id grogu3. A third simulator install (neither Delta
nor trinity): compare numbers only within this run. The first 3 tasks ran at 0c1b20e; the other 7 were added later
the same day with the same code (only scripts/e_grogu.sh changed: two reasoner servers, 5 simulator GPUs).

**All 10 tasks: reactive 50/145 (34.5%) vs one-shot 41/145 (28.3%) on the same seeds: +6.2 pp [-0.7, +13.1]
(paired bootstrap over seeds, 10,000 resamples), not significant.** Discordant pairs: reactive wins 18, one-shot wins 9.
The 7 tasks added later alone: +4.9 pp [-2.9, +13.6].

## Setup
- Tasks: the 10 L0 training tasks; seed indices 0:20. Seeds whose object instance belongs to L1 are invalid in both
  arms, leaving 145 valid pairs (the same 145 frames as chunk F2 on trinity).
- Same VLM for both arms: Qwen3.6-27B-FP8 reasoner (two servers, GPUs 0 and 2) + Embodied-R1.5 pointer (GPU 1),
  vLLM 0.32.0, greedy, the corrected arm prompt. Executor P (planner, no checkpoint).
- One-shot: one plan from the first frame (l3d.vlm.plan --arm full), then P (l3d.eval.rollout --plan_source vlm).
  Run here, on the same sim and the same prompt version as reactive, so this pair has no armfix/prompt-version caveat.
  Per task it lands within 1 episode of Lucky's F2 Embodied arm on trinity on every task (41 vs 44 in total).
- Reactive: l3d.agent.rollout_reactive, tools look / point / lift / surface_normal / execute_skill / done, max 10 turns,
  420 s reasoner budget, check_success tool off (oracle_uses = 0 in every row).
- E1: mock smoke (scripted reasoner, real simulator) passed; reactive GIFs in $L3D_DATA/results/gifs/reactive/grogu3/
  on grogu (not in git).

## Results (valid paired seeds)

| task | n | one-shot P | reactive P | reactive wins | one-shot wins | reactive out of turns |
|---|---|---|---|---|---|---|
| click_bell | 12 | 10 | 12 | 2 | 0 | 5 |
| press_stapler | 15 | 9 | 12 | 3 | 0 | 5 |
| place_object_stand | 15 | 7 | 6 | 1 | 2 | 9 |
| place_empty_cup | 20 | 10 | 7 | 2 | 5 | 11 |
| place_container_plate | 15 | 3 | 10 | 8 | 1 | 3 |
| place_bread_basket | 11 | 1 | 2 | 1 | 0 | 9 |
| beat_block_hammer | 20 | 1 | 1 | 1 | 1 | 20 |
| move_can_pot | 15 | 0 | 0 | 0 | 0 | 15 |
| place_shoe | 17 | 0 | 0 | 0 | 0 | 1 |
| pick_diverse_bottles | 5 | 0 | 0 | 0 | 0 | 5 |
| **all** | **145** | **41 (28.3%)** | **50 (34.5%)** | **18** | **9** | **83** |

## What the numbers mean
- Retrying after a failed skill helps on presses only. 14 of the 50 reactive successes came after a failed skill call,
  all 14 on click_bell / press_stapler / place_object_stand (mostly `no_feasible_orientation` on a press, retried with
  a new point or approach). On the 7 added tasks no reactive success followed a failed skill.
- The big gain, place_container_plate (3 -> 10), is a better first plan, not re-planning: the winning reactive episodes
  ran grasp then place with no failed skill. The controller writes its own pointer queries ("the black container on
  the right"); in some one-shot plans the pointer put the container point on the plate (seed 3: grasp point 0.7 cm from
  the place target).
- The main loss, place_empty_cup (10 -> 7): the 10-turn budget runs out (11 of 20 episodes), e.g. a failed grasp
  retried with the other arm and no turns left to place (seed 5); one episode re-pointed the cup after grasping it,
  giving P a held point 7 cm higher than the grasp point, which likely spoiled the place (seed 14).
- 83 of 145 reactive episodes hit the 10-turn limit, 69 of them failures. Hammer, can, shoe and bottles stay at 0 in
  both arms: the failure is the plan's semantics or the missing orientation field (see A2/D3), which the controller
  cannot see or fix.

## Two harness bugs fixed before these numbers (both in the reactive code on dev 63849f4; the Delta run has them)
1. `SimBackend.run_event` never reset RoboTwin's `env.plan_success`. `Base_Task.move()` returns False at once while it
   is False, so after the first failed skill every later skill failed at its first motion (retries ended in
   `plan_fail:close_for_press` in 0.08 s). Fixed in 9f7c56b (flag cleared around each skill call; a failed plan does not
   move the arm).
2. The reactive harness read success only at episode end, after the arm retracted; the one-shot harness checks after
   every planner segment, so a press counts at the bottom of its stroke. Run grogu2 (fix 1 only) scored reactive 0/10
   with all 4 click_bell episodes ending in a completed press. Fixed in 0c1b20e (harness callback latches
   `eval_success` per segment; the agent never sees it).

## Caveats
- Screening, 145 pairs, one sim install; the CI includes 0.
- Cost: reactive episodes take a median 47-96 s per task (reasoner turns included); one-shot rollouts about 1-2 s after
  a one-time plan per frame.
- The turn budget (10) binds on most grasp-and-place episodes; a larger budget is untested.

## Files
reactive_grogu3_<task>.jsonl (+ _traces/), oneshot_P_full_<task>.jsonl, vlm_plan_<task>_L0.jsonl (one-shot plans),
scripts/e_grogu.sh (the run script).

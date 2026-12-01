# Chunk B: review notes (2026-12-01)

Answers to a review of the chunk B results (Lucky, trinity). Each point was checked against the code and the episode
rows on trinity-0-13. Two corrections came out of it, both applied to the committed tables. First, 43 rows (B3 36,
B1 7) were invalid only because the expert's label appeared after the rollout started; they were re-played. Second,
the B2 "all" row is a duplicate of "target", not a finding.

## 1. B2: "all" (waypoints) changes no outcome, because there are no waypoints to add

- The oracle labels carry no waypoints. All 1,329 events in the 704 L0 evaluation-seed labels on trinity have
  `waypoints = []` and `mask.waypoints = false`; the label recorder (`l3d/labels/recorder.py`) never writes them.
- The ablation does remove waypoints below "all" (`l3d/eval/perturb.py` `apply_fields` sets `waypoints = []` and the
  mask to false). There are simply none to remove, so "target" and "all" hand the policy the same plan. Checked
  directly: the event tokens (`l3d/policy/tokens.py` `build_token`) differ for 0 of the 1,329 events. The policy and the
  simulator are seeded per episode, so identical inputs give identical episodes on all 150 units.
- So the row says nothing about whether the model uses waypoints. It is a copy of "target". Earlier write-ups said
  "waypoints have no effect on L-geom"; that was wrong and is corrected.
- Test-time removal vs training: L-geom v2 was trained with each optional field (closing axis, approach direction,
  target, waypoints) dropped independently with probability 0.2 (`configs/lgeom_v2.yaml` `aug.drop_p`). It has seen
  events missing any one field. Events missing all three at once, as at the "centre" level, are under 1% of training
  tokens (0.2^3). B2 therefore measures how one model trained with field dropout copes as fields are withheld. It is
  not the value of each field to a model trained without it, which would need one model per field set.

## 2. trinity vs Delta: different checkpoints, and L-geom's own seed spread covers the gap

| executor | Delta (A1 / G1 re-test, dev STATE) | trinity (B1 0 cm, screening) | trinity (B3 finals) |
|---|---|---|---|
| E (expert) | ~88% | 96% (141/147) | - |
| P | 63% (92/145) | 65% | 65.5% |
| L-blind v2 s0 | 32% (47/149) | 34% | - |
| L-geom v2 | 27% (40/149), one checkpoint | 54% (s0) | s0 47.3%, s1 15.2%, s2 43.2% |

- The trinity models are not Delta's checkpoints. Chunk B regenerated the labels on trinity and trained its own v2
  models (seeds 0-2), so a different checkpoint is certain, not just possible.
- L-geom's three training seeds on trinity span 15.2% to 47.3% on identical units, in one simulator, with the same best
  validation loss. Delta's single L-geom checkpoint (27%) falls inside that range. Checkpoint-to-checkpoint variance
  alone can produce the gap. P and L-blind were each measured with one checkpoint (P needs none), so we do not know
  whether L-blind varies as much across seeds.
- The expert also scores higher on trinity (96% vs ~88%), so the simulators differ too. A depth or point-cloud
  rendering difference, which would affect only L-geom, is not ruled out.
- The decisive check is to evaluate Delta's `lgeom_v2_s0/best.pt` on trinity on the same seeds, or the reverse. It
  needs the checkpoint copied from Delta and was not run.
- For the report: never put Delta and trinity numbers in one comparison. Every table states its source.

## 3. One training seed is far worse

B3 finals per training seed (704 units, L0, 0 cm, oracle): s0 47.3% [43.6, 51.0], s1 15.2% [12.5, 17.9], s2 43.2%
[39.6, 46.9]. All three have the same best validation action MSE (0.00053-0.00054), so offline validation error does
not predict closed-loop success. With three seeds, the hierarchical bootstrap interval for the seed mean
(35.2% [15.6, 48.0]) is essentially the spread of the three seeds. The mean is fragile; report the per-seed numbers
next to it.

## 4. Units dropped: protocol filters fixed before anything runs, not outcomes

B3 planned 1,150 units (100 seed indices per task, click_bell 250). 704 are valid for P and all three L-geom seeds.
Why the other 446 dropped (P rows; the L-geom rows drop on the same units):

| task | planned | valid | object outside the L0 instance set | scene unstable at reset | expert gave no label |
|---|---|---|---|---|---|
| beat_block_hammer | 100 | 86 | 0 | 0 | 14 |
| click_bell | 250 | 127 | 123 | 0 | 0 |
| move_can_pot | 100 | 69 | 30 | 1 | 0 |
| pick_diverse_bottles | 100 | 20 | 21 | 51 | 8 |
| place_bread_basket | 100 | 56 | 44 | 0 | 0 |
| place_container_plate | 100 | 57 | 31 | 0 | 12 |
| place_empty_cup | 100 | 87 | 0 | 0 | 13 |
| place_object_stand | 100 | 58 | 39 | 0 | 3 |
| place_shoe | 100 | 78 | 19 | 0 | 3 |
| press_stapler | 100 | 66 | 31 | 0 | 3 |
| total | 1,150 | 704 | 338 | 52 | 56 |

- 338 units (76% of the drops): the seed draws an object instance that belongs to L1 or is excluded. That is the
  generalization split: L0 only uses training instances. It is decided when the scene is built, before any executor
  runs, so it cannot depend on how hard the episode is for an executor.
- 52 units: RoboTwin rejects the scene as unstable at reset (objects fall at spawn), 51 of them pick_diverse_bottles.
  Also decided before any executor runs. This, plus the instance filter, is why pick_diverse_bottles keeps 20 of
  100. The expert's 96% is over valid units; it did not fail on the dropped ones, they never ran.
- 56 units: the expert produced no label, so there is no oracle plan. This filter does depend on an outcome (the
  expert's) and keeps seeds the expert can solve. It removes the same units for every executor, so paired comparisons
  are unaffected, but absolute levels are on expert-solvable seeds.
- 36 more rows were invalid only because the label was written after the rollout process had started (the expert is
  not deterministic on every seed: a later run produced the label). They were re-played on 2026-12-01
  (`scripts/drop_stale_noplan.py`). That moved the paired set from 677 to 704 units. P went from 66.8% to 65.5%, and
  L-geom (3 seeds) from 36.2% to 35.2%.
- Task weighting: pooled rates weight each task by its valid units (click_bell 127, pick_diverse_bottles 20). The mean
  of per-task rates gives P 65.2% and L-geom 32.5% (pooled 65.5% and 35.2%). The ranking and the
  gap do not change.

## 5. B1: relative drops give the same ranking

Corrected B1 (150 units at L0 after the re-play), success % at 0 / 0.5 / 1 / 2 / 4 cm: P 65.3 / 62.7 / 63.3 / 58.7 /
39.3; L-geom 54.0 / 50.7 / 49.3 / 42.7 / 36.0; L-blind 34.0 / 34.0 / 36.7 / 36.7 / 25.3. L-blind starts lower and has
fewer points to lose. The relative drop gives the same ranking: at 4 cm L-blind keeps 74% of its 0 cm success, L-geom
67%, P 60%. In absolute terms L-geom also degrades faster than L-blind (difference of changes 7.3 pp [1.3, 14.0] at
1 cm, 14.0 [7.3, 20.7] at 2 cm; 9.3 [-0.7, 18.7] at 4 cm).

H2 (L-geom is more robust to contact noise than L-blind) is not supported either way.

## F2 part 1: contact-spec 3D error vs oracle, by pointer (L0, 10 training tasks, seeds 0:20, screening)

Median / mean error in cm (share within 2 cm), events whose skill matches the oracle. Both pointers read the same reasoner outputs, so event count, arm and skill agree by construction; only the points differ.

| pointer | arm | frames | plan ok | centre | fingers | target | approach (deg, median) | spec within 2 cm |
|---|---|---|---|---|---|---|---|---|
| Embodied-R1.5 | full | 135 | 135 | 4.7 / 7.6 (15%) | 8.3 / 16.7 (0%) | 1.7 / 3.3 (66%) | 1 | 12% |
| Embodied-R1.5 | 2d | 135 | 135 | 7.8 / 10.2 (4%) | 8.4 / 16.7 (0%) | 4.4 / 5.6 (29%) | 1 | 0% |
| RynnBrain-8B | full | 135 | 135 | 4.6 / 6.0 (11%) | 3.8 / 4.3 (7%) | 4.3 / 5.9 (16%) | 1 | 11% |
| RynnBrain-8B | 2d | 135 | 135 | 8.3 / 9.5 (3%) | 8.2 / 8.4 (0%) | 6.0 / 7.9 (1%) | 1 | 0% |

Paired, RynnBrain-8B minus Embodied-R1.5, mean over frames, 95% bootstrap CI (errors: > 0 = RynnBrain worse; 'within 2 cm' and 'plan ok': > 0 = RynnBrain better):

| arm | centre (cm) | fingers (cm) | target (cm) | approach (deg) | within 2 cm (pts) | plan ok (pts) |
|---|---|---|---|---|---|---|
| full | -1.3 [-2.4, -0.4] (n=135) | -9.4 [-20.0, -0.2] (n=5) | +2.5 [+1.8, +3.3] (n=113) | +0.0 [+0.0, +0.0] (n=135) | -0.7 [-4.4, +2.2] (n=135) | +0.0 [+0.0, +0.0] (n=135) |
| 2d | -0.6 [-1.5, +0.1] (n=135) | -8.6 [-19.2, +0.7] (n=5) | +2.2 [+1.5, +3.1] (n=113) | +0.0 [+0.0, +0.0] (n=135) | +0.0 [+0.0, +0.0] (n=135) | +0.0 [+0.0, +0.0] (n=135) |

Per task, full arm, centre error median cm (Embodied / RynnBrain), plan ok:

| task | frames | Embodied centre | RynnBrain centre | Embodied target | RynnBrain target | plan ok E / R |
|---|---|---|---|---|---|---|
| beat_block_hammer | 18 | 0.9 | 2.8 | - | - | 18 / 18 |
| click_bell | 12 | 0.9 | 1.0 | 1.1 | 1.3 | 12 / 12 |
| move_can_pot | 15 | 7.3 | 6.0 | 12.7 | 18.4 | 15 / 15 |
| pick_diverse_bottles | 4 | 6.1 | 5.3 | - | - | 4 / 4 |
| place_bread_basket | 11 | 6.3 | 4.8 | 1.6 | 5.1 | 11 / 11 |
| place_container_plate | 12 | 8.7 | 7.6 | 1.8 | 5.0 | 12 / 12 |
| place_empty_cup | 18 | 6.1 | 5.7 | 1.2 | 2.6 | 18 / 18 |
| place_object_stand | 15 | 3.3 | 3.4 | 1.9 | 4.0 | 15 / 15 |
| place_shoe | 17 | 4.2 | 4.2 | 1.4 | 4.5 | 17 / 17 |
| press_stapler | 13 | 2.0 | 2.3 | 2.0 | 2.5 | 13 / 13 |

## F2 part 2: P success on the full-arm plans (L0, screening)

### Table A: P on oracle, Embodied and RynnBrain plans, units valid in all three

| task | P oracle | P Embodied-R1.5 | P RynnBrain-8B |
|---|---|---|---|
| pooled | 61.5 [53.3, 69.6] (n=135) | 32.6 [25.2, 40.7] (n=135) | 29.6 [22.2, 37.8] (n=135) |
| beat_block_hammer | 55.6 [33.3, 77.8] (n=18) | 0.0 [0.0, 0.0] (n=18) | 0.0 [0.0, 0.0] (n=18) |
| click_bell | 100.0 [100.0, 100.0] (n=12) | 91.7 [75.0, 100.0] (n=12) | 100.0 [100.0, 100.0] (n=12) |
| move_can_pot | 0.0 [0.0, 0.0] (n=15) | 0.0 [0.0, 0.0] (n=15) | 0.0 [0.0, 0.0] (n=15) |
| pick_diverse_bottles | 75.0 [25.0, 100.0] (n=4) | 0.0 [0.0, 0.0] (n=4) | 0.0 [0.0, 0.0] (n=4) |
| place_bread_basket | 9.1 [0.0, 27.3] (n=11) | 9.1 [0.0, 27.3] (n=11) | 9.1 [0.0, 27.3] (n=11) |
| place_container_plate | 91.7 [75.0, 100.0] (n=12) | 25.0 [0.0, 50.0] (n=12) | 33.3 [8.3, 58.3] (n=12) |
| place_empty_cup | 100.0 [100.0, 100.0] (n=18) | 61.1 [38.9, 83.3] (n=18) | 50.0 [27.8, 72.2] (n=18) |
| place_object_stand | 100.0 [100.0, 100.0] (n=15) | 53.3 [26.7, 80.0] (n=15) | 20.0 [0.0, 40.0] (n=15) |
| place_shoe | 0.0 [0.0, 0.0] (n=17) | 0.0 [0.0, 0.0] (n=17) | 0.0 [0.0, 0.0] (n=17) |
| press_stapler | 100.0 [100.0, 100.0] (n=13) | 76.9 [53.8, 100.0] (n=13) | 84.6 [61.5, 100.0] (n=13) |

Paired differences (pp), pooled: P Embodied-R1.5 − P RynnBrain-8B 3.0 [-3.7, 9.6] (n=135); P Embodied-R1.5 − P oracle -28.9 [-37.0, -21.5] (n=135); P RynnBrain-8B − P oracle -31.9 [-40.0, -23.7] (n=135)

### Table B: the two pointers only, units valid in both (includes seeds without an oracle label)

| task | P Embodied-R1.5 | P RynnBrain-8B |
|---|---|---|
| pooled | 30.3 [22.8, 37.9] (n=145) | 27.6 [20.7, 35.2] (n=145) |
| beat_block_hammer | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) |
| click_bell | 91.7 [75.0, 100.0] (n=12) | 100.0 [100.0, 100.0] (n=12) |
| move_can_pot | 0.0 [0.0, 0.0] (n=15) | 0.0 [0.0, 0.0] (n=15) |
| pick_diverse_bottles | 0.0 [0.0, 0.0] (n=5) | 0.0 [0.0, 0.0] (n=5) |
| place_bread_basket | 9.1 [0.0, 27.3] (n=11) | 9.1 [0.0, 27.3] (n=11) |
| place_container_plate | 20.0 [0.0, 40.0] (n=15) | 26.7 [6.7, 46.7] (n=15) |
| place_empty_cup | 55.0 [35.0, 75.0] (n=20) | 45.0 [25.0, 65.0] (n=20) |
| place_object_stand | 53.3 [26.7, 80.0] (n=15) | 20.0 [0.0, 40.0] (n=15) |
| place_shoe | 0.0 [0.0, 0.0] (n=17) | 0.0 [0.0, 0.0] (n=17) |
| press_stapler | 66.7 [40.0, 86.7] (n=15) | 73.3 [53.3, 93.3] (n=15) |

Paired differences (pp), pooled: P Embodied-R1.5 − P RynnBrain-8B 2.8 [-3.4, 9.0] (n=145)

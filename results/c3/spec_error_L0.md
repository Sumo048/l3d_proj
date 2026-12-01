## C3: VLM contact-spec 3D error vs oracle (L0, screening)

Median / mean error in cm (share within 2 cm). Errors on events whose skill matches the oracle (one shared base frame; arm scored separately). Arm-corrected plans (l3d.vlm.armfix).

| arm | frames | event count ok | arm choice ok (raw → corrected) | skill ok | centre | fingers | target | approach (deg, median) | spec within 2 cm |
|---|---|---|---|---|---|---|---|---|---|
| full | 149 | 97% | 15% → 81% | 85% | 4.6 / 7.4 (21%) | 6.8 / 10.0 (0%) | 1.6 / 3.0 (68%) | 1 | 20% |
| nolift | 149 | 91% | 18% → 78% | 97% | 47.3 / 49.2 (0%) | - | 43.8 / 43.8 (0%) | 1 | 0% |
| 2d | 149 | 97% | 15% → 81% | 85% | 7.7 / 10.1 (4%) | 8.0 / 10.9 (0%) | 4.9 / 5.7 (26%) | 1 | 0% |

Paired difference, other arm minus full (> 0: the depth lift is more accurate), mean over frames, 95% bootstrap CI:

| comparison | centre (cm) | fingers (cm) | target (cm) | approach (deg) | spec within 2 cm (pts) | arm choice (pts) |
|---|---|---|---|---|---|---|
| nolift − full | +42.2 [+40.2, +44.1] (n=149) | - | +39.9 [+38.0, +41.9] (n=128) | -0.1 [-2.3, +2.3] (n=149) | +20.1 [+14.1, +26.2] (n=149) | +2.7 [-5.4, +10.7] (n=149) |
| 2d − full | +3.1 [+2.7, +3.6] (n=149) | +0.8 [+0.0, +1.8] (n=6) | +2.7 [+2.3, +3.2] (n=128) | -0.1 [-0.4, +0.0] (n=149) | +20.1 [+14.1, +26.2] (n=149) | -0.0 [-0.0, -0.0] (n=149) |

(For the last two columns the sign is flipped: > 0 means full is better.)

Per task, centre error median cm (full / nolift / 2d):

| task | full | nolift | 2d |
|---|---|---|---|
| beat_block_hammer | 1.2 | 44.0 | 6.7 |
| click_bell | 0.6 | 39.4 | 6.2 |
| move_can_pot | 7.4 | 60.5 | 17.8 |
| pick_diverse_bottles | 6.3 | 70.0 | 15.6 |
| place_bread_basket | 6.3 | 45.6 | 10.3 |
| place_container_plate | 8.4 | 55.2 | 9.4 |
| place_empty_cup | 5.9 | 46.7 | 8.5 |
| place_object_stand | 3.2 | 53.8 | 6.0 |
| place_shoe | 4.2 | 42.4 | 6.6 |
| press_stapler | 2.1 | 44.4 | 4.7 |

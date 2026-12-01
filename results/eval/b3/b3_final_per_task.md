### Success rate % [95% paired-bootstrap CI]

| level | noise_cm | fields | plan_source | task | executor | n | n_model_seeds | success |
|---|---|---|---|---|---|---|---|---|
| L0 | 0.0 | all | oracle | beat_block_hammer | L-geom | 70 | 3 | 9.5 [1.4, 20.0] |
| L0 | 0.0 | all | oracle | beat_block_hammer | P | 70 | 1 | 47.1 [35.7, 58.6] |
| L0 | 0.0 | all | oracle | click_bell | L-geom | 127 | 3 | 74.0 [41.7, 94.8] |
| L0 | 0.0 | all | oracle | click_bell | P | 127 | 1 | 100.0 [100.0, 100.0] |
| L0 | 0.0 | all | oracle | move_can_pot | L-geom | 68 | 3 | 18.1 [0.0, 35.3] |
| L0 | 0.0 | all | oracle | move_can_pot | P | 68 | 1 | 0.0 [0.0, 0.0] |
| L0 | 0.0 | all | oracle | pick_diverse_bottles | L-geom | 19 | 3 | 29.8 [8.8, 56.1] |
| L0 | 0.0 | all | oracle | pick_diverse_bottles | P | 19 | 1 | 94.7 [84.2, 100.0] |
| L0 | 0.0 | all | oracle | place_bread_basket | L-geom | 54 | 3 | 15.4 [6.8, 25.9] |
| L0 | 0.0 | all | oracle | place_bread_basket | P | 54 | 1 | 18.5 [9.3, 29.6] |
| L0 | 0.0 | all | oracle | place_container_plate | L-geom | 57 | 3 | 42.7 [14.0, 66.7] |
| L0 | 0.0 | all | oracle | place_container_plate | P | 57 | 1 | 87.7 [78.9, 94.7] |
| L0 | 0.0 | all | oracle | place_empty_cup | L-geom | 87 | 3 | 16.9 [4.6, 29.9] |
| L0 | 0.0 | all | oracle | place_empty_cup | P | 87 | 1 | 100.0 [100.0, 100.0] |
| L0 | 0.0 | all | oracle | place_object_stand | L-geom | 57 | 3 | 30.4 [10.5, 49.1] |
| L0 | 0.0 | all | oracle | place_object_stand | P | 57 | 1 | 98.2 [94.7, 100.0] |
| L0 | 0.0 | all | oracle | place_shoe | L-geom | 72 | 3 | 27.3 [13.0, 41.2] |
| L0 | 0.0 | all | oracle | place_shoe | P | 72 | 1 | 6.9 [1.4, 13.9] |
| L0 | 0.0 | all | oracle | press_stapler | L-geom | 66 | 3 | 63.6 [25.8, 89.4] |
| L0 | 0.0 | all | oracle | press_stapler | P | 66 | 1 | 100.0 [100.0, 100.0] |

### Paired difference a - b, percentage points [95% CI]

| level | noise_cm | fields | plan_source | task | a | b | n_paired | diff | CI excludes 0 |
|---|---|---|---|---|---|---|---|---|---|
| L0 | 0.0 | all | oracle | beat_block_hammer | L-geom | P | 70 | -37.6 [-51.9, -22.9] | yes |
| L0 | 0.0 | all | oracle | click_bell | L-geom | P | 127 | -26.0 [-58.3, -5.2] | yes |
| L0 | 0.0 | all | oracle | move_can_pot | L-geom | P | 68 | 18.1 [0.0, 35.3] | no |
| L0 | 0.0 | all | oracle | pick_diverse_bottles | L-geom | P | 19 | -64.9 [-89.5, -38.6] | yes |
| L0 | 0.0 | all | oracle | place_bread_basket | L-geom | P | 54 | -3.1 [-14.8, 8.6] | no |
| L0 | 0.0 | all | oracle | place_container_plate | L-geom | P | 57 | -45.0 [-73.7, -18.1] | yes |
| L0 | 0.0 | all | oracle | place_empty_cup | L-geom | P | 87 | -83.1 [-95.4, -70.1] | yes |
| L0 | 0.0 | all | oracle | place_object_stand | L-geom | P | 57 | -67.8 [-87.7, -49.1] | yes |
| L0 | 0.0 | all | oracle | place_shoe | L-geom | P | 72 | 20.4 [5.1, 35.6] | yes |
| L0 | 0.0 | all | oracle | press_stapler | L-geom | P | 66 | -36.4 [-74.2, -10.6] | yes |

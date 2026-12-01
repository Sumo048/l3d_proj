### Success rate % [95% paired-bootstrap CI]

| level | noise_cm | fields | plan_source | task | executor | n | n_model_seeds | success |
|---|---|---|---|---|---|---|---|---|
| L0 | 0.0 | all | oracle | beat_block_hammer | L-geom | 86 | 3 | 10.1 [1.2, 19.8] |
| L0 | 0.0 | all | oracle | beat_block_hammer | P | 86 | 1 | 46.5 [36.0, 57.0] |
| L0 | 0.0 | all | oracle | click_bell | L-geom | 127 | 3 | 74.0 [41.7, 94.8] |
| L0 | 0.0 | all | oracle | click_bell | P | 127 | 1 | 100.0 [100.0, 100.0] |
| L0 | 0.0 | all | oracle | move_can_pot | L-geom | 69 | 3 | 17.9 [0.0, 34.8] |
| L0 | 0.0 | all | oracle | move_can_pot | P | 69 | 1 | 0.0 [0.0, 0.0] |
| L0 | 0.0 | all | oracle | pick_diverse_bottles | L-geom | 20 | 3 | 28.3 [8.3, 55.0] |
| L0 | 0.0 | all | oracle | pick_diverse_bottles | P | 20 | 1 | 95.0 [85.0, 100.0] |
| L0 | 0.0 | all | oracle | place_bread_basket | L-geom | 56 | 3 | 14.9 [6.5, 25.0] |
| L0 | 0.0 | all | oracle | place_bread_basket | P | 56 | 1 | 17.9 [8.9, 28.6] |
| L0 | 0.0 | all | oracle | place_container_plate | L-geom | 57 | 3 | 42.7 [14.0, 66.7] |
| L0 | 0.0 | all | oracle | place_container_plate | P | 57 | 1 | 87.7 [78.9, 94.7] |
| L0 | 0.0 | all | oracle | place_empty_cup | L-geom | 87 | 3 | 16.9 [4.6, 29.9] |
| L0 | 0.0 | all | oracle | place_empty_cup | P | 87 | 1 | 100.0 [100.0, 100.0] |
| L0 | 0.0 | all | oracle | place_object_stand | L-geom | 58 | 3 | 30.5 [12.1, 48.3] |
| L0 | 0.0 | all | oracle | place_object_stand | P | 58 | 1 | 98.3 [94.8, 100.0] |
| L0 | 0.0 | all | oracle | place_shoe | L-geom | 78 | 3 | 26.1 [12.8, 39.7] |
| L0 | 0.0 | all | oracle | place_shoe | P | 78 | 1 | 6.4 [1.3, 12.8] |
| L0 | 0.0 | all | oracle | press_stapler | L-geom | 66 | 3 | 63.6 [25.8, 89.4] |
| L0 | 0.0 | all | oracle | press_stapler | P | 66 | 1 | 100.0 [100.0, 100.0] |

### Paired difference a - b, percentage points [95% CI]

| level | noise_cm | fields | plan_source | task | a | b | n_paired | diff | CI excludes 0 |
|---|---|---|---|---|---|---|---|---|---|
| L0 | 0.0 | all | oracle | beat_block_hammer | L-geom | P | 86 | -36.4 [-50.0, -22.5] | yes |
| L0 | 0.0 | all | oracle | click_bell | L-geom | P | 127 | -26.0 [-58.3, -5.2] | yes |
| L0 | 0.0 | all | oracle | move_can_pot | L-geom | P | 69 | 17.9 [0.0, 34.8] | no |
| L0 | 0.0 | all | oracle | pick_diverse_bottles | L-geom | P | 20 | -66.7 [-90.0, -40.0] | yes |
| L0 | 0.0 | all | oracle | place_bread_basket | L-geom | P | 56 | -3.0 [-14.3, 7.7] | no |
| L0 | 0.0 | all | oracle | place_container_plate | L-geom | P | 57 | -45.0 [-73.7, -18.1] | yes |
| L0 | 0.0 | all | oracle | place_empty_cup | L-geom | P | 87 | -83.1 [-95.4, -70.1] | yes |
| L0 | 0.0 | all | oracle | place_object_stand | L-geom | P | 58 | -67.8 [-86.2, -50.0] | yes |
| L0 | 0.0 | all | oracle | place_shoe | L-geom | P | 78 | 19.7 [5.1, 33.8] | yes |
| L0 | 0.0 | all | oracle | press_stapler | L-geom | P | 66 | -36.4 [-74.2, -10.6] | yes |

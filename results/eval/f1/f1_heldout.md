## F1: planner P on held-out tasks (L3, L0-style clean scenes), final

Success % [95% paired-bootstrap CI] (n = units). P = planner as in A1/E2; P-robust = --p_robust (A2 fallbacks), oracle place points at rest. VLM plans: Qwen3.6-27B-FP8 reasoner + Embodied-R1.5 pointer, corrected arm prompt (no armfix), planned on trinity.

### Episodes per arm (all rows): valid / successes / invalid reasons

| task | arm | rows | valid | success | invalid: top reasons |
|---|---|---|---|---|---|
| click_alarmclock | P oracle | 100 | 92 | 92 | no_plan:RuntimeError:no oracle plan for  ×8 |
| click_alarmclock | P vlm | 100 | 100 | 61 |  |
| click_alarmclock | P vlm_2d | 100 | 100 | 1 |  |
| click_alarmclock | P-robust oracle | 100 | 92 | 92 | no_plan:RuntimeError:no oracle plan for  ×8 |
| click_alarmclock | P-robust vlm | 100 | 100 | 62 |  |
| click_alarmclock | P-robust vlm_2d | 100 | 100 | 0 |  |
| place_bread_skillet | P oracle | 200 | 92 | 2 | no_plan:RuntimeError:no oracle plan for  ×108 |
| place_bread_skillet | P vlm | 200 | 192 | 0 | no_plan:LookupError:L3_s000021 not in /s ×1; no_plan:LookupError:L3_s000053 not in /s ×1 |
| place_bread_skillet | P vlm_2d | 200 | 192 | 0 | no_plan:LookupError:L3_s000021 not in /s ×1; no_plan:LookupError:L3_s000053 not in /s ×1 |
| place_bread_skillet | P-robust oracle | 200 | 92 | 6 | no_plan:RuntimeError:no oracle plan for  ×108 |
| place_bread_skillet | P-robust vlm | 200 | 192 | 0 | no_plan:LookupError:L3_s000021 not in /s ×1; no_plan:LookupError:L3_s000053 not in /s ×1 |
| place_bread_skillet | P-robust vlm_2d | 200 | 192 | 0 | no_plan:LookupError:L3_s000021 not in /s ×1; no_plan:LookupError:L3_s000053 not in /s ×1 |
| place_mouse_pad | P oracle | 100 | 99 | 24 | no_plan:RuntimeError:no oracle plan for  ×1 |
| place_mouse_pad | P vlm | 100 | 100 | 0 |  |
| place_mouse_pad | P vlm_2d | 100 | 100 | 2 |  |
| place_mouse_pad | P-robust oracle | 100 | 99 | 24 | no_plan:RuntimeError:no oracle plan for  ×1 |
| place_mouse_pad | P-robust vlm | 100 | 100 | 0 |  |
| place_mouse_pad | P-robust vlm_2d | 100 | 100 | 1 |  |
| place_phone_stand | P oracle | 100 | 77 | 0 | no_plan:RuntimeError:no oracle plan for  ×23 |
| place_phone_stand | P vlm | 100 | 100 | 0 |  |
| place_phone_stand | P vlm_2d | 100 | 100 | 0 |  |
| place_phone_stand | P-robust oracle | 100 | 77 | 0 | no_plan:RuntimeError:no oracle plan for  ×23 |
| place_phone_stand | P-robust vlm | 100 | 100 | 0 |  |
| place_phone_stand | P-robust vlm_2d | 100 | 100 | 0 |  |

### Table A: all arms, paired on units valid in every arm

| task | P oracle | P vlm | P vlm_2d | P-robust oracle | P-robust vlm | P-robust vlm_2d |
|---|---|---|---|---|---|---|
| pooled | 32.8 [28.1, 37.8] (n=360) | 16.4 [12.8, 20.3] (n=360) | 0.8 [0.0, 1.9] (n=360) | 33.9 [29.2, 38.9] (n=360) | 16.7 [13.1, 20.6] (n=360) | 0.3 [0.0, 0.8] (n=360) |
| click_alarmclock | 100.0 [100.0, 100.0] (n=92) | 64.1 [54.3, 73.9] (n=92) | 1.1 [0.0, 3.3] (n=92) | 100.0 [100.0, 100.0] (n=92) | 65.2 [55.4, 75.0] (n=92) | 0.0 [0.0, 0.0] (n=92) |
| place_bread_skillet | 2.2 [0.0, 5.4] (n=92) | 0.0 [0.0, 0.0] (n=92) | 0.0 [0.0, 0.0] (n=92) | 6.5 [2.2, 12.0] (n=92) | 0.0 [0.0, 0.0] (n=92) | 0.0 [0.0, 0.0] (n=92) |
| place_mouse_pad | 24.2 [16.2, 33.3] (n=99) | 0.0 [0.0, 0.0] (n=99) | 2.0 [0.0, 5.1] (n=99) | 24.2 [16.2, 33.3] (n=99) | 0.0 [0.0, 0.0] (n=99) | 1.0 [0.0, 3.0] (n=99) |
| place_phone_stand | 0.0 [0.0, 0.0] (n=77) | 0.0 [0.0, 0.0] (n=77) | 0.0 [0.0, 0.0] (n=77) | 0.0 [0.0, 0.0] (n=77) | 0.0 [0.0, 0.0] (n=77) | 0.0 [0.0, 0.0] (n=77) |

### Table A paired differences, percentage points [95% CI]

| comparison | pooled | click_alarmclock | place_bread_skillet | place_mouse_pad | place_phone_stand |
|---|---|---|---|---|---|
| P vlm − P vlm_2d | 15.6 [11.7, 19.4] (n=360) | 63.0 [53.3, 72.8] (n=92) | 0.0 [0.0, 0.0] (n=92) | -2.0 [-5.1, 0.0] (n=99) | 0.0 [0.0, 0.0] (n=77) |
| P oracle − P vlm | 16.4 [12.5, 20.3] (n=360) | 35.9 [26.1, 45.7] (n=92) | 2.2 [0.0, 5.4] (n=92) | 24.2 [16.2, 33.3] (n=99) | 0.0 [0.0, 0.0] (n=77) |
| P-robust vlm − P-robust vlm_2d | 16.4 [12.5, 20.3] (n=360) | 65.2 [55.4, 75.0] (n=92) | 0.0 [0.0, 0.0] (n=92) | -1.0 [-3.0, 0.0] (n=99) | 0.0 [0.0, 0.0] (n=77) |
| P-robust oracle − P-robust vlm | 17.2 [13.3, 21.1] (n=360) | 34.8 [25.0, 44.6] (n=92) | 6.5 [2.2, 12.0] (n=92) | 24.2 [16.2, 33.3] (n=99) | 0.0 [0.0, 0.0] (n=77) |
| P-robust oracle − P oracle | 1.1 [0.3, 2.2] (n=360) | 0.0 [0.0, 0.0] (n=92) | 4.3 [1.1, 8.7] (n=92) | 0.0 [0.0, 0.0] (n=99) | 0.0 [0.0, 0.0] (n=77) |
| P-robust vlm − P vlm | 0.3 [0.0, 0.8] (n=360) | 1.1 [0.0, 3.3] (n=92) | 0.0 [0.0, 0.0] (n=92) | 0.0 [0.0, 0.0] (n=99) | 0.0 [0.0, 0.0] (n=77) |

### Table B: VLM arms only, paired on units valid in both (includes seeds without an oracle label)

| task | P vlm | P vlm_2d | P-robust vlm | P-robust vlm_2d |
|---|---|---|---|---|
| pooled | 12.4 [9.6, 15.2] (n=492) | 0.6 [0.0, 1.4] (n=492) | 12.6 [9.8, 15.7] (n=492) | 0.2 [0.0, 0.6] (n=492) |
| click_alarmclock | 61.0 [51.0, 70.0] (n=100) | 1.0 [0.0, 3.0] (n=100) | 62.0 [52.0, 71.0] (n=100) | 0.0 [0.0, 0.0] (n=100) |
| place_bread_skillet | 0.0 [0.0, 0.0] (n=192) | 0.0 [0.0, 0.0] (n=192) | 0.0 [0.0, 0.0] (n=192) | 0.0 [0.0, 0.0] (n=192) |
| place_mouse_pad | 0.0 [0.0, 0.0] (n=100) | 2.0 [0.0, 5.0] (n=100) | 0.0 [0.0, 0.0] (n=100) | 1.0 [0.0, 3.0] (n=100) |
| place_phone_stand | 0.0 [0.0, 0.0] (n=100) | 0.0 [0.0, 0.0] (n=100) | 0.0 [0.0, 0.0] (n=100) | 0.0 [0.0, 0.0] (n=100) |

### Table B paired differences

| comparison | pooled | click_alarmclock | place_bread_skillet | place_mouse_pad | place_phone_stand |
|---|---|---|---|---|---|
| P vlm − P vlm_2d | 11.8 [8.9, 14.6] (n=492) | 60.0 [50.0, 69.0] (n=100) | 0.0 [0.0, 0.0] (n=192) | -2.0 [-5.0, 0.0] (n=100) | 0.0 [0.0, 0.0] (n=100) |
| P-robust vlm − P-robust vlm_2d | 12.4 [9.6, 15.4] (n=492) | 62.0 [52.0, 71.0] (n=100) | 0.0 [0.0, 0.0] (n=192) | -1.0 [-3.0, 0.0] (n=100) | 0.0 [0.0, 0.0] (n=100) |
| P-robust vlm − P vlm | 0.2 [0.0, 0.6] (n=492) | 1.0 [0.0, 3.0] (n=100) | 0.0 [0.0, 0.0] (n=192) | 0.0 [0.0, 0.0] (n=100) | 0.0 [0.0, 0.0] (n=100) |

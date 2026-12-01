## F1: planner P on held-out tasks (L3, L0-style clean scenes), screening

Success % [95% paired-bootstrap CI] (n = units). P = planner as in A1/E2; P-robust = --p_robust (A2 fallbacks), oracle place points at rest. VLM plans: Qwen3.6-27B-FP8 reasoner + Embodied-R1.5 pointer, corrected arm prompt (no armfix), planned on trinity.

### Episodes per arm (all rows): valid / successes / invalid reasons

| task | arm | rows | valid | success | invalid: top reasons |
|---|---|---|---|---|---|
| click_alarmclock | P oracle | 20 | 18 | 18 | no_plan:RuntimeError:no oracle plan for  ×2 |
| click_alarmclock | P vlm | 20 | 20 | 11 |  |
| click_alarmclock | P vlm_2d | 20 | 20 | 0 |  |
| click_alarmclock | P-robust oracle | 20 | 18 | 18 | no_plan:RuntimeError:no oracle plan for  ×2 |
| click_alarmclock | P-robust vlm | 20 | 20 | 11 |  |
| click_alarmclock | P-robust vlm_2d | 20 | 20 | 0 |  |
| place_bread_skillet | P oracle | 80 | 39 | 1 | no_plan:RuntimeError:no oracle plan for  ×41 |
| place_bread_skillet | P vlm | 80 | 78 | 0 | no_plan:LookupError:L3_s000021 not in /s ×1; no_plan:LookupError:L3_s000053 not in /s ×1 |
| place_bread_skillet | P vlm_2d | 80 | 78 | 0 | no_plan:LookupError:L3_s000021 not in /s ×1; no_plan:LookupError:L3_s000053 not in /s ×1 |
| place_bread_skillet | P-robust oracle | 80 | 39 | 3 | no_plan:RuntimeError:no oracle plan for  ×41 |
| place_bread_skillet | P-robust vlm | 80 | 78 | 0 | no_plan:LookupError:L3_s000021 not in /s ×1; no_plan:LookupError:L3_s000053 not in /s ×1 |
| place_bread_skillet | P-robust vlm_2d | 80 | 78 | 0 | no_plan:LookupError:L3_s000021 not in /s ×1; no_plan:LookupError:L3_s000053 not in /s ×1 |
| place_mouse_pad | P oracle | 20 | 20 | 4 |  |
| place_mouse_pad | P vlm | 20 | 20 | 0 |  |
| place_mouse_pad | P vlm_2d | 20 | 20 | 0 |  |
| place_mouse_pad | P-robust oracle | 20 | 20 | 4 |  |
| place_mouse_pad | P-robust vlm | 20 | 20 | 0 |  |
| place_mouse_pad | P-robust vlm_2d | 20 | 20 | 0 |  |
| place_phone_stand | P oracle | 20 | 17 | 0 | no_plan:RuntimeError:no oracle plan for  ×3 |
| place_phone_stand | P vlm | 20 | 20 | 0 |  |
| place_phone_stand | P vlm_2d | 20 | 20 | 0 |  |
| place_phone_stand | P-robust oracle | 20 | 17 | 0 | no_plan:RuntimeError:no oracle plan for  ×3 |
| place_phone_stand | P-robust vlm | 20 | 20 | 0 |  |
| place_phone_stand | P-robust vlm_2d | 20 | 20 | 0 |  |

### Table A: all arms, paired on units valid in every arm

| task | P oracle | P vlm | P vlm_2d | P-robust oracle | P-robust vlm | P-robust vlm_2d |
|---|---|---|---|---|---|---|
| pooled | 24.5 [16.0, 33.0] (n=94) | 11.7 [5.3, 18.1] (n=94) | 0.0 [0.0, 0.0] (n=94) | 26.6 [18.1, 35.1] (n=94) | 11.7 [5.3, 18.1] (n=94) | 0.0 [0.0, 0.0] (n=94) |
| click_alarmclock | 100.0 [100.0, 100.0] (n=18) | 61.1 [38.9, 83.3] (n=18) | 0.0 [0.0, 0.0] (n=18) | 100.0 [100.0, 100.0] (n=18) | 61.1 [38.9, 83.3] (n=18) | 0.0 [0.0, 0.0] (n=18) |
| place_bread_skillet | 2.6 [0.0, 7.7] (n=39) | 0.0 [0.0, 0.0] (n=39) | 0.0 [0.0, 0.0] (n=39) | 7.7 [0.0, 17.9] (n=39) | 0.0 [0.0, 0.0] (n=39) | 0.0 [0.0, 0.0] (n=39) |
| place_mouse_pad | 20.0 [5.0, 40.0] (n=20) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) | 20.0 [5.0, 40.0] (n=20) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) |
| place_phone_stand | 0.0 [0.0, 0.0] (n=17) | 0.0 [0.0, 0.0] (n=17) | 0.0 [0.0, 0.0] (n=17) | 0.0 [0.0, 0.0] (n=17) | 0.0 [0.0, 0.0] (n=17) | 0.0 [0.0, 0.0] (n=17) |

### Table A paired differences, percentage points [95% CI]

| comparison | pooled | click_alarmclock | place_bread_skillet | place_mouse_pad | place_phone_stand |
|---|---|---|---|---|---|
| P vlm − P vlm_2d | 11.7 [5.3, 18.1] (n=94) | 61.1 [38.9, 83.3] (n=18) | 0.0 [0.0, 0.0] (n=39) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=17) |
| P oracle − P vlm | 12.8 [6.4, 19.1] (n=94) | 38.9 [16.7, 61.1] (n=18) | 2.6 [0.0, 7.7] (n=39) | 20.0 [5.0, 40.0] (n=20) | 0.0 [0.0, 0.0] (n=17) |
| P-robust vlm − P-robust vlm_2d | 11.7 [5.3, 18.1] (n=94) | 61.1 [38.9, 83.3] (n=18) | 0.0 [0.0, 0.0] (n=39) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=17) |
| P-robust oracle − P-robust vlm | 14.9 [8.5, 22.3] (n=94) | 38.9 [16.7, 61.1] (n=18) | 7.7 [0.0, 17.9] (n=39) | 20.0 [5.0, 40.0] (n=20) | 0.0 [0.0, 0.0] (n=17) |
| P-robust oracle − P oracle | 2.1 [0.0, 5.3] (n=94) | 0.0 [0.0, 0.0] (n=18) | 5.1 [0.0, 12.8] (n=39) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=17) |
| P-robust vlm − P vlm | 0.0 [0.0, 0.0] (n=94) | 0.0 [0.0, 0.0] (n=18) | 0.0 [0.0, 0.0] (n=39) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=17) |

### Table B: VLM arms only, paired on units valid in both (includes seeds without an oracle label)

| task | P vlm | P vlm_2d | P-robust vlm | P-robust vlm_2d |
|---|---|---|---|---|
| pooled | 8.0 [3.6, 13.0] (n=138) | 0.0 [0.0, 0.0] (n=138) | 8.0 [3.6, 13.0] (n=138) | 0.0 [0.0, 0.0] (n=138) |
| click_alarmclock | 55.0 [35.0, 75.0] (n=20) | 0.0 [0.0, 0.0] (n=20) | 55.0 [35.0, 75.0] (n=20) | 0.0 [0.0, 0.0] (n=20) |
| place_bread_skillet | 0.0 [0.0, 0.0] (n=78) | 0.0 [0.0, 0.0] (n=78) | 0.0 [0.0, 0.0] (n=78) | 0.0 [0.0, 0.0] (n=78) |
| place_mouse_pad | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) |
| place_phone_stand | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) |

### Table B paired differences

| comparison | pooled | click_alarmclock | place_bread_skillet | place_mouse_pad | place_phone_stand |
|---|---|---|---|---|---|
| P vlm − P vlm_2d | 8.0 [3.6, 13.0] (n=138) | 55.0 [35.0, 75.0] (n=20) | 0.0 [0.0, 0.0] (n=78) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) |
| P-robust vlm − P-robust vlm_2d | 8.0 [3.6, 13.0] (n=138) | 55.0 [35.0, 75.0] (n=20) | 0.0 [0.0, 0.0] (n=78) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) |
| P-robust vlm − P vlm | 0.0 [0.0, 0.0] (n=138) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=78) | 0.0 [0.0, 0.0] (n=20) | 0.0 [0.0, 0.0] (n=20) |

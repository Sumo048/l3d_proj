| arm | task | succ / valid | execute_skill per success | reasoner turns per success | wall s per success | stop reasons |
|---|---|---|---|---|---|---|
| depth | click_bell | 8/8 | 2.0 | 10.0 | 71.1 | done:8 |
| depth | press_stapler | 4/6 | 5.8 | 14.0 | 169.5 | done:6 |
| depth | place_object_stand | 3/8 | 7.0 | 31.3 | 254.7 | done:7, max_turns:1 |
| depth | ALL | 15/22 | 4.0 | 15.3 | 134.1 |  |
| no_depth | click_bell | 1/8 | 9.0 | 34.0 | 318.3 | done:8 |
| no_depth | press_stapler | 1/6 | 6.0 | 24.0 | 266.0 | done:6 |
| no_depth | place_object_stand | 0/8 | inf (61 total) | inf (148 total) | inf (1405 total) | max_turns:6, done:2 |
| no_depth | ALL | 2/22 | 38.0 | 103.0 | 994.6 |  |

Failure modes (failed episodes, classified from traces):

| arm | task | modes |
|---|---|---|
| depth | place_object_stand | skill_done_no_success: 5 |
| depth | press_stapler | skill_done_no_success: 2 |
| no_depth | click_bell | skill_done_no_success: 6, skill_failed:plan_fail: 1 |
| no_depth | place_object_stand | skill_done_no_success: 5, skill_failed:plan_fail: 3 |
| no_depth | press_stapler | skill_done_no_success: 5 |
| depth | ALL | skill_done_no_success: 7 |
| no_depth | ALL | skill_done_no_success: 16, skill_failed:plan_fail: 4 |

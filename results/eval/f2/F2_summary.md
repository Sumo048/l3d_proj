# F2: second pointer model, RynnBrain-8B vs Embodied-R1.5 (screening)

Run by lucky on trinity-0-13 (CMU), 2026-12-01, branch exp/f-lucky. F2 was marked "cut for Dec 3" on the board; it ran
because the user asked for all of chunk F. **Screening numbers** (seed indices 0:20 per task).

## Setup (subset of C1-C2)
- L0, the 10 training tasks, seed indices 0:20. Frames whose object instance is excluded at L0 are skipped by
  sim_frames: 145 frames, 135 of them with an oracle label.
- Same reasoner outputs for both pointers: Qwen3.6-27B-FP8 ran once (Embodied plans); the RynnBrain plans start from a
  copy of that raw cache, so only the pointer answers differ. Corrected arm prompt, no armfix.
- Pointers: Embodied-R1.5 (`IffYuan/Embodied-R1.5`, the project's pointer) and RynnBrain-8B
  (`Alibaba-DAMO-Academy/RynnBrain-8B`, Qwen3-VL-8B based, the 1.0 release). RynnBrain is prompted in its own formats,
  verbatim from its cookbooks: single affordance point `<affordance> (x, y) </affordance>` for grasp/press, area points
  `<area> (x1, y1), ... </area>` for place targets and finger pairs; coordinates normalised to [0, 1000]. The first
  point is used, as for Embodied. Both served by vLLM 0.32.0, bf16, same settings.
- MolmoPoint-8B (the board's other option) was not used: it emits special point tokens through custom model code and
  needs a logits processor, which the vLLM setup does not support.
- Executor: plain P on the full-arm plans (depth lift). 3D spec error vs oracle per field
  (l3d.vlm.spec_error functions), for the full and 2d arms. Oracle reference: P on oracle specs from chunk B's B1 rows
  (same seeds, noise 0).

## Results

Spec error vs oracle, full arm, 135 frames (median / mean cm, share within 2 cm):

| pointer | centre | fingers (5 events) | target (113 events) | spec within 2 cm |
|---|---|---|---|---|
| Embodied-R1.5 | 4.7 / 7.6 (15%) | 8.3 / 16.7 (0%) | 1.7 / 3.3 (66%) | 12% |
| RynnBrain-8B | 4.6 / 6.0 (11%) | 3.8 / 4.3 (7%) | 4.3 / 5.9 (16%) | 11% |

Paired, RynnBrain − Embodied (mean over frames, 95% CI): centre −1.3 cm [−2.4, −0.4] (RynnBrain better), target
+2.5 cm [+1.8, +3.3] (RynnBrain worse), within 2 cm −0.7 pts [−4.4, +2.2]. Both pointers produce a usable plan for all
145 frames.

P success, units valid for P on oracle, Embodied and RynnBrain plans (n = 135):

| | P oracle | P Embodied-R1.5 | P RynnBrain-8B |
|---|---|---|---|
| pooled | 61.5 [53.3, 69.6] | 32.6 [25.2, 40.7] | 29.6 [22.2, 37.8] |

Paired: Embodied − RynnBrain +3.0 pp [−3.7, +9.6] (n = 135); on all 145 VLM units +2.8 [−3.4, +9.0]. Per task the
two pointers agree within one episode on 8 of 10 tasks. RynnBrain is lower on place_object_stand (3/15 vs 8/15) and
place_empty_cup (9/20 vs 11/20), and higher on click_bell (12/12 vs 11/12), place_container_plate (4/15 vs 3/15) and
press_stapler (11/15 vs 10/15).

## Reading
- Swapping the pointer changes no headline. Success is the same within the CI. RynnBrain lands contact centres
  slightly closer (about 1 cm) but place targets 2.5 cm farther. Its area answers spread points over a region and
  the pipeline takes the first one; Embodied's single target points are tighter (66% within 2 cm vs 16%).
- The gap to the oracle (about 30 points for both) is not a pointer problem. Neither pointer gets within 2 cm on most
  contacts. beat_block_hammer and pick_diverse_bottles fail with both pointers although P succeeds on oracle specs
  (56% and 75%); move_can_pot and place_shoe fail for P even on oracle specs.
- Cross-check: P on Embodied full-arm plans here (32.6%) matches Delta's C3 P/full (33.1%), and the Embodied centre
  error (4.7 cm median) matches C3's 4.6 cm. The trinity VLM pipeline reproduces Delta's on this subset.

## Files
- f2_pointer.md (all tables, per task), f2_pointer_rates.csv, f2_pointer_diffs_{A,B}.csv, f2_pointer_spec.json.
- episodes/: P rollouts (model_tag ptr_embodied / ptr_rynn). vlm_plans/: <task>_L0[_2d].jsonl (Embodied),
  <task>_L0_rynn[_2d].jsonl (RynnBrain).
- Rebuild (needs the oracle labels, so on the node): `PYTHONPATH=. python scripts/f2_pointer.py --rollouts
  $L3D_DATA/results/eval/f2/*.jsonl --oracle_rows $L3D_DATA/results/eval/b1/L0_*_P.jsonl --out_prefix ...`

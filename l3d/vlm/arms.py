"""Comparison arms against the full system (pointer -> depth lift), same input surface (rgb, depth file never used here).

  nolift: the reasoner writes the events' 3D points directly (metres, acting arm's base frame) from the image, the
          instruction and a text camera description. No depth map, no pointer, no lift.
  2d    : same pointer pixels as the full system, lifted by intersecting the camera ray with the table plane
          (l3d.vlm.lift.lift_pixel_table); implemented as plan.assemble(mode="2d").
Both arms emit ContactEvent plans in the same record format as plan.assemble. No oracle information enters:
only rgb.png / meta.json (and nothing for depth) are consulted; tests/test_arms.py enforces this.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from l3d.events import SKILLS, ContactEvent
from l3d.vlm import lift, prompts

MAX_ABS_COORD_M = 3.0  # a VLM-written coordinate beyond this is nonsense, reject the plan (status nolift_fail)


def nolift_prompt_for(fr) -> str:
    meta = fr.meta
    skills = meta.get("skills_available", list(SKILLS))
    cam = prompts.camera_description(meta, lift.table_height(meta))
    return prompts.nolift_prompt(meta["instruction"], skills, cam)


def run_nolift_reasoner(fr, rawc, client) -> List[dict]:
    p = nolift_prompt_for(fr)
    fn = None if client is None else (lambda: client.chat(fr.rgb, p, system=prompts.NOLIFT_SYSTEM, max_tokens=2000))
    return prompts.parse_nolift(rawc.get(p, fn), fr.meta.get("skills_available", list(SKILLS)))


def assemble_nolift(fr, rawc) -> dict:
    m = fr.meta
    c2w = np.array(m["cam_to_world"])
    rec = dict(frame_id=fr.frame_id, task=m.get("task"), level=m.get("level"), seed=m.get("seed"),
               instruction=m["instruction"], status="ok", events=[], arm="nolift")
    try:
        sk = run_nolift_reasoner(fr, rawc, None)
    except LookupError:
        rec.update(status="reasoner_missing")
        return rec
    except Exception as e:  # unparsable output
        rec.update(status=f"reasoner_fail: {e}")
        return rec
    grasp_centre: Dict[str, list] = {}
    for ev in sk:
        w2b = np.array(m["world_to_base"][ev["arm"]])
        cps, tp = ev["contact_points"], ev["target_point"]
        if any(abs(x) > MAX_ABS_COORD_M for p in cps + ([tp] if tp else []) for x in p):
            rec.update(status=f"nolift_fail:out_of_range:{ev['skill']}")
            return rec
        closing = False
        if ev["skill"] == "grasp":
            if len(cps) >= 2 and 0.005 < np.linalg.norm(np.subtract(cps[0], cps[1])) < 0.15:
                cps, closing = cps[:2], True
            elif cps:
                cps = [np.mean(cps, 0).tolist()]
            if cps:
                grasp_centre[ev["arm"]] = np.mean(cps, 0).tolist()
        elif ev["skill"] == "press":
            cps = cps[:1]
        else:  # place / move: the held object's grasp point (as in the full system), else the VLM's own point
            cg = grasp_centre.get(ev["arm"]) or (np.mean(cps, 0).tolist() if cps else None)
            cps = [cg] if cg is not None else []
            if tp is None:
                rec.update(status=f"nolift_fail:no_target:{ev['object']}")
                return rec
        if not cps:
            rec.update(status=f"nolift_fail:no_contact:{ev['skill']}:{ev['object']}")
            return rec
        ev_ap = ev["approach"]
        if ev["skill"] in ("place", "move") and ev_ap == "surface_normal":
            ev_ap = "from_above"
        ad = lift.to_base_dir(lift.approach_dir_world(ev_ap, c2w, None), w2b)  # no depth -> no surface normal
        target3 = tp
        if ev["skill"] == "press":
            target3 = (np.array(cps[0]) + prompts.PRESS_STROKE_M * np.array(ad)).tolist()
        try:
            ce = ContactEvent(
                skill=ev["skill"], arm=ev["arm"], contact_points=cps, approach_dir=ad, target_point=target3,
                mask=dict(closing_axis=closing, approach_dir=True, target_point=target3 is not None, waypoints=False),
                meta=dict(source="vlm_nolift", task=m.get("task"), frame_id=fr.frame_id, object=ev["object"],
                          part=ev["part"], approach_option=ev_ap,
                          press_stroke_m=(prompts.PRESS_STROKE_M if ev["skill"] == "press" else None)),
            ).validate()
        except ValueError as e:
            rec.update(status=f"nolift_fail:invalid_event:{e}")
            return rec
        rec["events"].append(ce.to_dict())
    return rec

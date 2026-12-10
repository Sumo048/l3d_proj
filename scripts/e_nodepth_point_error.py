import json, glob, os, collections, numpy as np
E = "/grogu/user/soumojib/l3d/results/eval"
def rows(run, t):
    return {r["seed"]: r for r in map(json.loads, open(f"{E}/reactive_{run}_{t}.jsonl")) if r.get("valid", True)}
def first_contact(tr):
    for s in tr:
        if s.get("tool") == "execute_skill" and isinstance(s.get("args"), dict) and not str(s["result"]).startswith("error"):
            return np.array(s["args"]["contact_points"][0], float), s["args"].get("skill")
    return None, None
for t in ["click_bell", "press_stapler", "place_object_stand"]:
    D, N = rows("nd1d", t), rows("nd1n", t)
    errs, done_reasons, tools = [], collections.Counter(), collections.Counter()
    for s in sorted(set(D) & set(N)):
        td = [json.loads(l) for l in open(D[s]["trace"])]
        tn = [json.loads(l) for l in open(N[s]["trace"])]
        pd, _ = first_contact(td); pn, sk = first_contact(tn)
        if pd is not None and pn is not None:
            errs.append(np.linalg.norm(pd - pn) * 100)
        if not N[s]["success"]:
            done_reasons[(N[s].get("done_reason") or N[s].get("stop_reason"))[:110]] += 1
        for x in tn:
            if x.get("tool") in ("lift", "surface_normal"): tools["called_removed_tool"] += 1
            if x.get("tool") is None: tools["parse_error"] += 1
    e = np.array(errs)
    print(f"== {t}: first contact point, no-depth vs depth-arm lift, cm: n={len(e)} median={np.median(e):.1f} min={e.min():.1f} max={e.max():.1f}; {dict(tools)}")
    for k, v in done_reasons.most_common(4): print(f"   {v}x {k}")

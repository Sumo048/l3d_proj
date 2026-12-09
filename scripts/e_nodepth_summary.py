"""Reactive agent with depth vs without depth (retry experiment), same tasks / seeds / install, paired on seeds valid
in both arms.

  python scripts/e_nodepth_summary.py --dir $L3D_DATA/results/eval --depth-run nd1d --nodepth-run nd1n [--out results/e_nodepth]
  python scripts/e_nodepth_summary.py --depth-files a.jsonl ... --nodepth-files b.jsonl ...      (explicit rows)

Per arm and task: successes/valid, execute_skill calls per success, reasoner turns per success, wall seconds per
success (each = sum over ALL paired episodes / number of successes: the cost of one success, failures included), and
the failure modes of failed episodes, classified from the trace of each episode:
  no_skill:<stop>          the reasoner never ran execute_skill (ran out of turns / wall, gave up, parse errors)
  skill_failed:<reason>    the last execute_skill returned failed:<reason> (e.g. plan / IK failure on a bad 3D point)
  skill_timeout            the last execute_skill timed out
  skill_done_no_success    every skill reported done but the task was not achieved (points off target, missed press)
  episode_error:<err>      harness error
"""
import argparse
import collections
import glob
import json
import os
import re

TASKS = ["click_bell", "press_stapler", "place_object_stand"]


def load(paths):
    out = collections.defaultdict(dict)
    for p in paths:
        if not os.path.exists(p):
            continue
        for l in open(p):
            if l.strip():
                r = json.loads(l)
                out[r["task"]][int(r["seed"])] = r
    return out


def trace_rows(r):
    p = r.get("trace")
    if not p or not os.path.exists(p):
        alt = os.path.join(os.path.dirname(os.path.abspath(r.get("_src", ""))), os.path.basename(os.path.dirname(p or "")),
                           os.path.basename(p or ""))
        p = alt if os.path.exists(alt) else None
    return [json.loads(l) for l in open(p) if l.strip()] if p else None


def failure_mode(r):
    if r.get("error") and r.get("error") != "reasoner_error":
        return "episode_error:" + re.split(r"[:(]", str(r["error"]))[0]
    tr = trace_rows(r)
    if tr is None:
        n = r.get("n_skill_calls") or 0
        return f"no_skill:{r.get('stop_reason')}" if n == 0 else "unknown(no trace)"
    sk = [t for t in tr if t.get("tool") == "execute_skill"]
    ran = [t for t in sk if not str(t.get("result", "")).startswith("error")]
    if not ran:
        return f"no_skill:{r.get('stop_reason')}"
    last = str(ran[-1]["result"]).split(";")[0]
    if last.startswith("failed:"):
        return "skill_failed:" + re.split(r"[:\s]", last[len("failed:"):])[0]
    if last.startswith("timeout"):
        return "skill_timeout"
    return "skill_done_no_success"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None)
    ap.add_argument("--depth-run")
    ap.add_argument("--nodepth-run")
    ap.add_argument("--depth-files", nargs="*", default=[])
    ap.add_argument("--nodepth-files", nargs="*", default=[])
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tasks = a.tasks.split(",")
    df = a.depth_files or [f"{a.dir}/reactive_{a.depth_run}_{t}.jsonl" for t in tasks]
    nf = a.nodepth_files or [f"{a.dir}/reactive_{a.nodepth_run}_{t}.jsonl" for t in tasks]
    arms = {}
    for name, files in (("depth", df), ("no_depth", nf)):
        d = load(files)
        for f in files:   # remember the source file so traces resolve when the results dir moved
            for t in d:
                for r in d[t].values():
                    r.setdefault("_src", f) if r["task"] in os.path.basename(f) else None
        arms[name] = d

    L = ["| arm | task | succ / valid | execute_skill per success | reasoner turns per success | wall s per success | "
         "stop reasons |", "|---|---|---|---|---|---|---|"]
    fails = collections.defaultdict(collections.Counter)
    out = {}
    for arm in ("depth", "no_depth"):
        tot = collections.Counter()
        for t in tasks + ["ALL"]:
            if t == "ALL":
                c = tot
            else:
                A, B = arms["depth"].get(t, {}), arms["no_depth"].get(t, {})
                both = sorted(s for s in set(A) & set(B) if A[s].get("valid", True) and B[s].get("valid", True))
                if not (A and B):   # only one arm present (dry run): use that arm's valid seeds
                    X = A or B
                    both = sorted(s for s in X if X[s].get("valid", True))
                rows = [arms[arm][t][s] for s in both if s in arms[arm].get(t, {})]
                c = collections.Counter(n=len(rows), succ=sum(bool(r["success"]) for r in rows),
                                        skills=sum(r.get("n_skill_calls") or 0 for r in rows),
                                        turns=sum(r.get("n_turns") or 0 for r in rows),
                                        wall=sum(r.get("wall_s") or 0 for r in rows))
                c["stops"] = 0
                stops = collections.Counter(r.get("stop_reason") for r in rows)
                for r in rows:
                    if not r["success"]:
                        fails[(arm, t)][failure_mode(r)] += 1
                tot.update({k: v for k, v in c.items() if k != "stops"})
            per = (lambda k: f"{c[k] / c['succ']:.1f}" if c["succ"] else f"inf ({c[k]:.0f} total)")
            st = "" if t == "ALL" else ", ".join(f"{k}:{v}" for k, v in stops.most_common())
            L.append(f"| {arm} | {t} | {c['succ']}/{c['n']} | {per('skills')} | {per('turns')} | {per('wall')} | {st} |")
            out[f"{arm}/{t}"] = dict(c)
    L += ["", "Failure modes (failed episodes, classified from traces):", "",
          "| arm | task | modes |", "|---|---|---|"]
    allf = collections.defaultdict(collections.Counter)
    for (arm, t), cnt in sorted(fails.items()):
        allf[arm].update(cnt)
        L.append(f"| {arm} | {t} | " + ", ".join(f"{k}: {v}" for k, v in cnt.most_common()) + " |")
    for arm, cnt in allf.items():
        L.append(f"| {arm} | ALL | " + ", ".join(f"{k}: {v}" for k, v in cnt.most_common()) + " |")
    md = "\n".join(L)
    print(md)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, "E_nodepth_summary.md"), "w").write(md + "\n")
        json.dump(dict(counts=out, failures={f"{k[0]}/{k[1]}": dict(v) for k, v in fails.items()}),
                  open(os.path.join(a.out, "E_nodepth_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

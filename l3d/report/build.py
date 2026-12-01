"""Build results/report.md from cached CSVs. Run: python -m l3d.report.build [--agg DIR] [--out FILE]

Inputs (written by l3d/eval/aggregate.py, Track C). TODO(trackC): confirm names/columns once
aggregate.py exists; until then each loader just renders whatever CSV is at the expected path
and prints a clear "not available yet" note otherwise.
  <agg>/table1.csv  success by executor x generalization level (+ oracle specs)   [E1]
  <agg>/fig1.csv    columns: executor,noise,success,lo,hi                         [E1]
  <agg>/table2.csv  field ablation                                                [E1]
  <agg>/table3.csv  VLM specs: success, 3D error, failure attribution            [E2]
  <agg>/table4.csv  held-out tasks                                                [E3, optional]
Default agg dir: $L3D_DATA/cache/agg (override with --agg or L3D_AGG).
"""
import argparse, csv, glob, os, re, sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TABLES = [
    ("table1.csv", "Table 1. Success by executor x generalization level (oracle specs, E1)"),
    ("table2.csv", "Table 2. Spec-field ablation (E1)"),
    ("table3.csv", "Table 3. Success with VLM specs, VLM 3D error, failure attribution (E2)"),
    ("table4.csv", "Table 4. Held-out tasks (E3; only if reached)"),
]


def md_table(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return "_(empty CSV)_\n"
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out) + "\n"


def figure1(agg, outdir):
    p = os.path.join(agg, "fig1.csv")
    if not os.path.exists(p):
        return "_Figure 1: not available yet (missing %s)._\n" % p
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "_Figure 1 skipped: matplotlib not installed in this python (data in %s)._\n" % p
    series = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            series.setdefault(r["executor"], []).append((float(r["noise"]), float(r["success"]), float(r.get("lo") or r["success"]), float(r.get("hi") or r["success"])))
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for name, pts in sorted(series.items()):
        pts.sort()
        x = [q[0] for q in pts]; y = [q[1] for q in pts]
        ax.plot(x, y, marker="o", label=name)
        ax.fill_between(x, [q[2] for q in pts], [q[3] for q in pts], alpha=0.2)
    ax.set_xlabel("contact noise (cm)"); ax.set_ylabel("success rate"); ax.set_ylim(0, 1); ax.legend(); fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, "fig1.png"), dpi=150)
    return "![Figure 1: success vs spec noise per executor](fig1.png)\n"


def deviations():
    p = os.path.join(REPO, "docs", "STATE.md")
    if not os.path.exists(p):
        return "_docs/STATE.md missing._\n"
    txt = open(p).read()
    m = re.search(r"^## Deviations.*?\n(.*?)(?=^## |\Z)", txt, re.S | re.M)
    return (m.group(1).strip() if m else "_No deviations section found in docs/STATE.md._") + "\n"


# Result write-ups committed in the repo, included verbatim when present (headings demoted one level). Each names its
# runner and marks its numbers screening (20 seed indices per task) or final (100).
SECTIONS = [
    ("Chunk B (Lucky, trinity): B1 noise sweep", "results/eval/b1/b1_degradation.md"),
    ("Chunk B (Lucky, trinity): B2 field ablation", "results/eval/b2/b2_fields.md"),
    ("Chunk B (Lucky, trinity): B3 finals", "results/eval/b3/b3_final.md"),
    ("Chunk B (Lucky, trinity): B3 per training seed", "results/eval/b3/b3_per_seed.md"),
    ("Chunk B (Lucky, trinity): review notes (waypoints, trinity vs Delta, seed spread, dropped units)",
     "results/eval/B_review_notes.md"),
    ("Chunk C (Delta): 3D spec error by arm", "results/c3/spec_error_L0.md"),
    ("Chunk C (Delta): failure attribution", "results/c3/attribution_L0.md"),
    ("Chunk A (Delta): A2 planner before/after", "results/a2/a2_L0.md"),
    ("Chunk F (Lucky, trinity): F1 held-out tasks", "results/eval/f1/F1_summary.md"),
    ("Chunk F (Lucky, trinity): F2 second pointer model", "results/eval/f2/F2_summary.md"),
]
CAVEATS = [
    "Fixed pipeline, not agentic tool calls: the VLM writes one plan from the first frame; skills run it open-loop.",
    "Arm convention corrected after the fact: plans made before the prompt fix were arm-corrected (l3d.vlm.armfix); "
    "plans made later (F1, F2) use the corrected prompt.",
    "Screening numbers (20 seed indices per task) are marked as such; only rows marked final use 100.",
    "Two simulator installs: chunks B and F ran on trinity with their own labels and checkpoints, the rest on Delta. "
    "No table mixes the two; compare numbers only within one source (results/eval/B_review_notes.md, point 2).",
    "B2's 'all' row duplicates 'target' (the oracle labels carry no waypoints), and L-geom's three training seeds "
    "range from 15% to 47%; see the chunk B review notes.",
    "Results that exist only on Delta when this report was built (A2 round 2, D3) are not included.",
]


def sections(outdir):
    out = []
    for title, rel in SECTIONS:
        p = os.path.join(REPO, rel)
        if not os.path.exists(p):
            continue
        txt = open(p).read()
        txt = re.sub(r"\A# [^\n]*\n", "", txt)  # the write-up's own title: the section heading replaces it
        txt = re.sub(r"^(#+) ", lambda m: "#" + m.group(1) + " ", txt, flags=re.M)
        out.append("## " + title + "\n\n_Source: `" + rel + "`._\n\n" + txt.strip() + "\n")
    gifs = sorted(glob.glob(os.path.join(REPO, "results", "gifs", "**", "*.gif"), recursive=True))
    if gifs:
        out.append("## GIFs\n")
        out += ["![%s](%s)\n" % (os.path.basename(g), os.path.relpath(g, outdir)) for g in gifs]
    out.append("## Caveats\n")
    out += ["- " + c for c in CAVEATS] + [""]
    return out


def main():
    ap = argparse.ArgumentParser()
    data = os.environ.get("L3D_DATA", "/work/hdd/bjmd/sbhattacharya5/l3d")
    ap.add_argument("--agg", default=os.environ.get("L3D_AGG", os.path.join(data, "cache", "agg")))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "report.md"))
    a = ap.parse_args()
    outdir = os.path.dirname(os.path.abspath(a.out))
    parts = ["# l3d results\n", "Generated by `python -m l3d.report.build` from cached CSVs in `%s`.\n" % a.agg]
    note = os.path.join(a.agg, "notes.md")  # optional: who built it, from what, what is missing
    if os.path.exists(note):
        parts.append(open(note).read().strip() + "\n")
    for i, (fn, title) in enumerate(TABLES):
        parts.append("## " + title + "\n")
        p = os.path.join(a.agg, fn)
        parts.append(md_table(p) if os.path.exists(p) else "_Not available yet (missing %s)._\n" % p)
        if i == 0:
            parts.append("## Figure 1. Success vs spec noise per executor (E1)\n")
            parts.append(figure1(a.agg, outdir))
            cap = os.path.join(a.agg, "fig1_caption.txt")
            if os.path.exists(cap):
                parts.append("_" + open(cap).read().strip() + "_\n")
    parts += sections(outdir)
    parts.append("## What was and was not run\n")
    parts.append("Deviations recorded in docs/STATE.md:\n")
    parts.append(deviations())
    os.makedirs(outdir, exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(parts))
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())

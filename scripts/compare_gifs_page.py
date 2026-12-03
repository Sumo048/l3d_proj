"""index.html for the compare-GIF artifact: task x method grid (two seeds per cell) from manifest.json / missing.json,
plus the rerun cost of every missing cell. python scripts/compare_gifs_page.py <dir>"""
import html
import json
import sys

d = sys.argv[1]
man = json.load(open(f"{d}/manifest.json"))
mis = json.load(open(f"{d}/missing.json"))
METHODS = [("ours", "Ours: VLM + depth tool", "33%"), ("table_plane", "Table plane (2D only)", "26%"),
           ("vlm_predicts_depth", "VLM predicts depth", "0%"), ("gt_contacts", "Planner on ground-truth contacts", "63%"),
           ("learned_subpolicy", "Learned sub-policy, ground truth", "35.2%"), ("reactive", "Reactive (E2)", "—")]
TASKS = ["place_empty_cup", "place_container_plate", "click_bell", "press_stapler", "place_object_stand",
         "beat_block_hammer", "place_bread_basket", "pick_diverse_bottles", "move_can_pot", "place_shoe", "click_alarmclock"]
have = {(m["task"], m["method"], m["seed"]): m for m in man}
gone = {(m["task"], m["method"], m["seed"]): m for m in mis}
seeds = {}
for x in man + mis:
    seeds.setdefault(x["task"], set()).add(x["seed"])
e = html.escape


def cell(t, meth):
    out = []
    for s in sorted(seeds.get(t, [])):
        k = (t, meth, s)
        if k in have:
            m = have[k]
            out.append(f'<figure><img src="{e(m["file"])}" width="320" height="240" loading="lazy" alt="{e(t)} {e(meth)} seed {s}">'
                       f'<figcaption>seed {s} · {"success" if m["success"] else "fail"}</figcaption></figure>')
        elif k in gone:
            out.append(f'<div class="gap"><b>seed {s}</b><span>{e(gone[k]["reason"])}</span></div>')
    return "".join(out) or '<div class="na">not in scope</div>'


rows = []
for t in TASKS:
    tds = "".join(f'<td data-l="{e(lbl)}">{cell(t, k)}</td>' for k, lbl, _ in METHODS)
    rows.append(f'<tr><th scope="row">{e(t)}</th>{tds}</tr>')
head = "".join(f'<th>{e(lbl)}<small>{e(num)}</small></th>' for _, lbl, num in METHODS)
n_have, n_miss = len(man), len(mis)
page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>L3D RoboTwin compare GIFs</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@600&family=Inter:wght@400;500&display=swap">
<style>
/* VOICE: a lab contact sheet: exact, honest about gaps.
   IDEA: the experiment grid itself, tasks down, methods across, each cell a filmstrip or a stated gap.
   PICTURE: the grid of GIFs.
   COLOUR and TYPE: white ground, ink text, green/red only in the GIFs' own tags; Inter Tight + Inter.
   LAYOUT: summary, cost table, then the wide grid in a horizontal scroller. */
:root{{color-scheme:light dark;--bg:light-dark(#fff,#14171a);--ink:light-dark(#14171a,#e8ebee);--muted:light-dark(#5a6470,#9aa4ae);
  --line:light-dark(#dfe3e7,#2b3137);--tint:light-dark(#f4f6f8,#1b1f23);--link:light-dark(#1d5fae,#7fb0ec)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}}
.band{{padding:clamp(24px,4vw,48px) max(4vw,16px)}}
h1{{font:600 clamp(28px,4vw,40px)/1.1 "Inter Tight",Inter,sans-serif;margin:0 0 10px;text-wrap:balance}}
h2{{font:600 21px/1.3 "Inter Tight",Inter,sans-serif;margin:32px 0 10px}}
p{{max-width:78ch}} a{{color:var(--link)}}
.scroll{{overflow-x:auto;border:1px solid var(--line);border-radius:8px}}
table{{border-collapse:collapse;font-size:14px}}
th,td{{text-align:left;vertical-align:top;padding:8px;border-bottom:1px solid var(--line)}}
thead th{{position:sticky;top:0;background:var(--tint);font-weight:500;min-width:180px}}
thead th small{{display:block;color:var(--muted);font-weight:400}}
tbody th{{font-weight:500;white-space:nowrap;background:var(--tint)}}
td{{min-width:180px}}
figure{{margin:0 0 8px;width:320px}} figure img{{display:block;width:320px;height:240px;border-radius:4px;background:#ddd}}
figcaption{{color:var(--muted);font-size:13px;margin-top:2px}}
.gap{{border:1px dashed var(--line);border-radius:6px;padding:8px;margin-bottom:8px;color:var(--muted);font-size:13px;max-width:240px}}
.gap b{{display:block;color:var(--ink);font-weight:500}}
.na{{color:var(--muted);font-size:13px}}
.cost td,.cost th{{min-width:0}} .cost td.n{{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}}
@media(max-width:600px){{.cost{{font-size:13px}}}}
</style></head><body><main class="band">
<h1>L3D RoboTwin compare GIFs</h1>
<p>Plain RoboTwin 2.0 scenes (L0), head camera, 320×240 at 10 fps, under 1.5 MB each. Only rollouts that were already saved as recordings are shown: nothing was re-simulated. {n_have} cells have a GIF; {n_miss} have no saved rollout and are marked with the reason. Files: <code>&lt;task&gt;/&lt;method&gt;_s&lt;seed&gt;.gif</code>, <a href="manifest.json">manifest.json</a>, <a href="missing.json">missing.json</a>.</p>
<p>Every GIF's outcome matches the scored episode on that seed. The VLM-arm GIFs were re-rendered with the scored run's code; the three ground-truth-contact GIFs come from an earlier recording job (same outcome, not the scored episode itself). A saved press_stapler ground-truth GIF was left out: it shows a success where the scored episode failed. The source of the 35.2% learned-sub-policy number is not in our results or on the team board (our learned skill alone scored 29–33%, planner + skill 45%).</p>
<h2>What a rerun would cost (nothing has been started)</h2>
<div class="scroll"><table class="cost"><thead><tr><th>missing cells</th><th>n</th><th>what it takes</th><th>GPU</th></tr></thead><tbody>
<tr><td>ours, table plane, VLM predicts depth, ground-truth contacts</td><td class="n">71</td><td>Re-simulate the scored seed with the saved plan files and record the head camera; render only. ~1–2 min per episode after a ~15 min first compile; 4 in parallel on one GPU, ~45 min.</td><td class="n">~1.5 SU</td></tr>
<tr><td>learned sub-policy</td><td class="n">20</td><td>Needs the run behind 35.2% identified first. With one of our checkpoints: ~3–5 min per episode, ~1 h on one GPU.</td><td class="n">~2 SU</td></tr>
<tr><td>reactive</td><td class="n">6</td><td>Aryan's runs are not on Delta; if he saved recordings, converting them costs nothing. Re-running our own reactive controller needs a 4-GPU node for ~1 h, which never got a slot on Dec 2.</td><td class="n">0 or ~8 SU</td></tr>
<tr><td>click_alarmclock, ours</td><td class="n">2</td><td>Never run (held-out task): first frames, VLM plans (reasoner + pointer) and planner rollouts, ~1 h on one GPU. No poster number exists for it.</td><td class="n">~2 SU</td></tr>
</tbody></table></div>
<p class="note" style="color:var(--muted);font-size:14px">GPU estimates use the 2× interactive rate; about 24 SU remain on the Delta grant.</p>
<h2>Grid</h2>
<div class="scroll"><table><thead><tr><th>task</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
</main></body></html>"""
open(f"{d}/index.html", "w").write(page)
print("wrote", f"{d}/index.html", n_have, n_miss)

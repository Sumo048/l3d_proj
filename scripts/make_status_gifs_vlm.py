"""reasoner.gif + pointer.gif from saved real outputs (no inference). Writes $W/debug/artifact/."""
import os, json, glob, textwrap
from PIL import Image, ImageDraw, ImageFont
import matplotlib
D = os.environ["L3D_DATA"]; W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(W, "debug", "artifact")
FD = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
F = lambda s, b=False: ImageFont.truetype(os.path.join(FD, "DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf"), s)
FR = f"{D}/cache/first_frames_probe/place_empty_cup"
plans = [json.loads(l) for l in open(f"{D}/cache/vlm_plans/ai_probe_place_empty_cup.jsonl")]
RED, GRN, BLU = (230, 30, 30), (20, 190, 20), (30, 60, 240)

def reasoner_raw(fid):  # first raw entry of the frame's file is the reasoner's JSON; the others are pointer replies
    r = json.load(open(f"{D}/cache/vlm_plans/ai_probe_place_empty_cup.jsonl.raw/{fid}.json"))
    for v in r.values():
        s = v.strip().strip("`").replace("json\n", "", 1)
        try:
            j = json.loads(s)
            if isinstance(j, dict) and "events" in j: return j["events"]
        except Exception: pass
    raise RuntimeError(fid)

def pts(p):
    out = []  # (xy, colour, label)
    for e in p["events"]:
        pix = e["meta"]["pix"]
        if "centre" in pix: out.append((pix["centre"], RED))
        for f in pix.get("fingers", []): out.append((f, GRN))
        if "target" in pix: out.append((pix["target"], BLU))
    return out

def draw_pts(im, P, s):
    d = ImageDraw.Draw(im)
    for (x, y), c in P:
        x, y = x * s, y * s; d.ellipse([x-6, y-6, x+6, y+6], outline=c, width=3)

def wrap(d, txt, font, w):
    lines = []
    for para in txt.split("\n"):
        cur = ""
        for word in para.split(" "):
            if d.textlength((cur + " " + word).strip(), font=font) <= w: cur = (cur + " " + word).strip()
            else: lines.append(cur); cur = word
        lines.append(cur)
    return lines

def text_block(d, xy, txt, font, w, fill=(20, 20, 20)):
    x, y = xy
    for l in wrap(d, txt, font, w): d.text((x, y), l, font=font, fill=fill); y += font.size + 3
    return y

# ---------------- GIF 1
HEAD = "Reasoner: Qwen3.6-27B-FP8 · Pointer: Embodied-R1.5 · DeltaAI GH200 · 2026-11-24"
Wd, IW, IH, HH = 640, 360, 270, 22
frames, durs = [], []
for k in range(6):
    p = plans[k]; fid = p["frame_id"]
    im0 = Image.open(f"{FR}/{fid}/rgb.png").convert("RGB").resize((IW, IH), Image.LANCZOS)
    rea = reasoner_raw(fid)
    for step in "abc":
        can = Image.new("RGB", (Wd, HH + IH + 64), "white"); d = ImageDraw.Draw(can)
        d.rectangle([0, 0, Wd, HH], fill=(30, 30, 40)); d.text((6, 4), HEAD, font=F(10), fill="white")
        im = im0.copy()
        if step == "c": draw_pts(im, pts(p), IW / 640)
        can.paste(im, (0, HH))
        d.text((IW + 8, HH + 2), f"{fid} · {step}) {'raw frame + instruction' if step=='a' else 'reasoner output' if step=='b' else 'pointer + events'}", font=F(9, True), fill=(60, 60, 60))
        y = HH + 18
        if step == "a":
            d.text((IW + 8, y), "Pipeline: frame -> reasoner -> pointer -> events", font=F(10), fill=(90, 90, 90))
        elif step == "b":
            for i, e in enumerate(rea):
                t = f"{i+1}. {e['skill']} · {e['arm']} arm\n   point at: {e['object']} / {e['part']}\n   target: {e.get('target') or '-'} · {e.get('approach')}"
                y = text_block(d, (IW + 8, y), t, F(10), Wd - IW - 14) + 6
        else:
            for i, e in enumerate(p["events"]):
                m = e["meta"]; pix = m["pix"]
                s = " ".join(f"{k2}={[round(v) for v in vv] if k2!='fingers' else [[round(a) for a in f] for f in vv]}" for k2, vv in pix.items())
                t = f"{i+1}. {e['skill']} · {e['arm']} · {m['object']}/{m['part']}\n   px {s}"
                y = text_block(d, (IW + 8, y), t, F(10), Wd - IW - 14) + 6
            d.text((IW + 8, y + 2), "3D lift: pending real sim depth", font=F(10, True), fill=(180, 80, 0))
        # instruction strip
        d.rectangle([0, HH + IH, Wd, HH + IH + 64], fill=(240, 240, 240))
        text_block(d, (6, HH + IH + 4), "Instruction: " + p["instruction"], F(11), Wd - 12)
        if step == "c":
            d.text((6, HH + IH + 46), "dots: red=cup centre, green=finger points, blue=coaster target (plan-run pointer output)", font=F(9), fill=(70, 70, 70))
        frames.append(can); durs.append(1200)
def save(fr, du, name):
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in fr]
    pal[0].save(os.path.join(OUT, name), save_all=True, append_images=pal[1:], duration=du, loop=0, optimize=True)
    print(name, os.path.getsize(os.path.join(OUT, name)))
save(frames, durs, "reasoner.gif")

# ---------------- GIF 2
fs = sorted(glob.glob(f"{D}/debug/vlm/L0_s*.png")); assert len(fs) == 20
PW, PH = 560, 420; fr = []
for k, f in enumerate(fs):
    im = Image.open(f).convert("RGB").resize((PW, PH), Image.LANCZOS)
    can = Image.new("RGB", (PW, PH + 40), (245, 245, 245)); can.paste(im, (0, 0)); d = ImageDraw.Draw(can)
    d.text((6, PH + 3), f"frame {k+1}/20 · red = cup centre · green = finger points", font=F(10), fill=(20, 20, 20))
    d.text((6, PH + 20), "blue = coaster target · probe frames, place_empty_cup", font=F(10), fill=(20, 20, 20))
    fr.append(can)
save(fr, [800] * 20, "pointer.gif")

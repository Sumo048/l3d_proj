"""Write manifest/label_units.jsonl (label generation units, 60 episodes per train task = 3 shards x 20)."""
import json
import os

TASKS = ("pick_diverse_bottles place_empty_cup place_container_plate place_object_stand place_shoe move_can_pot "
         "place_bread_basket click_bell press_stapler beat_block_hammer").split()
D = "/work/hdd/bjmd/sbhattacharya5/l3d"
PY = f"{D}/envs/robotwin/bin/python"
EST = float(os.environ.get("EST_MIN", 45))
out = []
for t in TASKS:
    for k in range(3):
        uid = f"label/{t}/L0/s{k}of3"
        out.append(json.dumps({
            "id": uid, "kind": "label",
            "cmd": f"{PY} -m l3d.labels.generate --task {t} --episodes 20 --shard {k}/3 --level L0 --out {D}/data/labels",
            "deps": [], "state": "pending",
            "res": {"gpus": 1, "cpus": 8, "mem_gb": 32, "est_min": EST, "render": True},
            "max_attempts": 2, "attempts": 0, "claimed_by": None, "heartbeat": None, "started": None,
            "finished": None, "log": f"logs/units/{uid}.log"}))
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "..", "manifest", "label_units.jsonl"), "w") as f:
    f.write("\n".join(out) + "\n")
print(len(out))

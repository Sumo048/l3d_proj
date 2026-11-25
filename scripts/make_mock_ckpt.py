"""Train L-geom on a 5-episode MOCK dataset (no aug) -> $L3D_DATA/ckpt/mock_overfit_lgeom. For status-page demo only."""
import os, sys, yaml, json, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from l3d import train
from l3d.data.mock import write_mock_dataset
D = os.environ["L3D_DATA"]; out = os.path.join(D, "ckpt", "mock_overfit_lgeom")
work = os.path.join(D, "debug", "mock_overfit_data")
cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "lgeom.yaml")))
cfg["data_dir"] = write_mock_dataset(work, 5); cfg["out_dir"] = out; cfg["device"] = "cpu"
cfg["aug"] = dict(jitter=False, dir_deg=0, drop_p=0.0)
cfg["train"].update(lr=3e-4, batch_size=32, workers=0, val_every=10**9, log_every=100, ckpt_minutes=5)
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
res = train.run(cfg, max_steps=steps, log=lambda s: print(s, flush=True))
print("DONE", res[0] if isinstance(res, tuple) else res)

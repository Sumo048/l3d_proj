#!/usr/bin/env bash
# One fixed GPU test run for track A (sim tests + smoke labels + debug renders). Exits when done.
#   srun -A bjmd-delta-gpu -p gpuA40x4-interactive --gpus=1 -t 00:30:00 --mem=48g -c 8 -J l3d_trackA_test bash scripts/trackA_gpu_test.sh
export L3D_DATA=${L3D_DATA:-/work/hdd/bjmd/sbhattacharya5/l3d} PYTHONPYCACHEPREFIX=$HOME/.pycache
export PYTHONPATH=$PWD:$PYTHONPATH
PY=$L3D_DATA/envs/robotwin/bin/python
LOG=$L3D_DATA/logs/trackA
nvidia-smi -L
export L3D_SIM=1
echo "== sim frame tests"; $PY -m pytest tests/test_frames.py -q -s --tb=short -p no:warnings 2>&1 | grep -v -i warn | tail -60
for t in ${TASKS:-place_empty_cup click_bell}; do
  echo "== smoke $t"
  $PY -m l3d.labels.generate --task $t --smoke --out $L3D_DATA/data/labels_smoke --debug-dir $PWD/debug/labels 2>&1 | tail -15
  $PY -m l3d.labels.check --task $t --root $L3D_DATA/data/labels_smoke 2>&1 | tail -8
done
if nvidia-smi -L | grep -q A100; then
echo "== rollout GIFs (status page; failure-isolated, not eval data)"
PYTHONPATH=$PWD timeout 900 $PY scripts/record_rollout_gifs.py --tasks $(echo ${TASKS:-place_empty_cup click_bell} | tr " " ",") --executors E,P --seed 0 2>&1 | grep -E "^(GIF|GIFFAIL|SKIP)|Error" | tail -12
fi
echo TRACKA_TEST_DONE

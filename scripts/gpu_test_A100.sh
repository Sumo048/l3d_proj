#!/usr/bin/env bash
# A100 sign-of-life (orchestrator, 2026-11-24): does RoboTwin/SAPIEN render on A100 (Vulkan)? If yes, A100 queues can
# run simulation too. Also label smoke + check on two tasks NOT covered by the A40 test, so the run is never duplicate
# work. Fixed commands; exits when done.
echo "git rev: $(git rev-parse HEAD 2>/dev/null)  host: $(hostname)  start: $(date)"
nvidia-smi -L
export L3D_DATA=${L3D_DATA:-/work/hdd/bjmd/sbhattacharya5/l3d} PYTHONPYCACHEPREFIX=$HOME/.pycache
export PYTHONPATH=$PWD:$PYTHONPATH
PY=$L3D_DATA/envs/robotwin/bin/python
echo "== vulkan/sapien render check"
timeout 600 $PY - <<'EOF'
import sapien, numpy as np
sc = sapien.Scene()
cam = sc.add_camera("c", 64, 48, 1.0, 0.01, 10)
sc.update_render(); cam.take_picture()
d = cam.get_picture("Position")
print("SAPIEN_RENDER_OK", sapien.__version__, d.shape)
EOF
echo "render check exit=$?"
TASKS="place_container_plate press_stapler" bash scripts/trackA_gpu_test.sh
echo "GPU_TEST_A100_DONE $(date)"

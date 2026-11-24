#!/usr/bin/env bash
# Reproduce the RoboTwin env. Run on a CPU node (not login):
#   srun -A bjmd-delta-cpu -p cpu-interactive -t 01:00:00 --mem=32g -c 16 -J l3d_build bash scripts/setup_env.sh
# Idempotent-ish: steps skip when their outputs exist. Logs to $L3D_DATA/logs/trackA/.
set -eo pipefail
export L3D_DATA=${L3D_DATA:-/work/hdd/bjmd/sbhattacharya5/l3d}
export PYTHONPYCACHEPREFIX=$HOME/.pycache
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
UV=$HOME/.local/bin/uv
ENV=$L3D_DATA/envs/robotwin
RT=$L3D_DATA/third_party/RoboTwin
ASSETS=$L3D_DATA/assets
mkdir -p $L3D_DATA/logs/trackA

# 1. venv (python 3.10, as RoboTwin docs)
[ -x $ENV/bin/python ] || $UV venv --python 3.10 $ENV
source $ENV/bin/activate

# 2. python deps (torch 2.4.1 default PyPI wheel is cu121)
$UV pip install -r $RT/scripts/requirements.txt
$UV pip install setuptools==69.5.1   # sapien imports pkg_resources (removed in setuptools>=81)

# 3. pytorch3d: prebuilt wheel for py310/cu121/torch2.4.1 (only used for FPS in point clouds; optional)
$UV pip install --no-deps pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt241/download.html || echo "WARN: pytorch3d wheel failed (optional)"

# 4. patches from RoboTwin scripts/_install.sh (sapien urdf loader utf-8, mplib screw collide check)
SITE=$(python -c "import sapien,os;print(os.path.dirname(os.path.dirname(sapien.__file__)))")
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' $SITE/sapien/wrapper/urdf_loader.py
sed -i -E 's/srdf_file = urdf_file\[:-4\] \+ "srdf"/srdf_file = urdf_file[:-4] + ".srdf"/' $SITE/sapien/wrapper/urdf_loader.py
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' $SITE/mplib/planner.py

# 5. cuRobo v0.7.8 (needs nvcc: CUDA 12.9 module + system gcc; archs A100/A40/H100)
if ! python -c "import curobo" 2>/dev/null; then
  set +e; module load cudatoolkit/26.5_12.9-unsupported; set -e
  export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/cuda/12.9
  export PATH=$CUDA_HOME/bin:$PATH
  export CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++
  export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"
  [ -d $L3D_DATA/third_party/curobo ] || git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git $L3D_DATA/third_party/curobo
  $UV pip install wheel ninja
  (cd $L3D_DATA/third_party/curobo && $UV pip install -e . --no-build-isolation)
  $UV pip install warp-lang==1.12.0 setuptools==69.5.1
fi

# 6. assets (HF dataset TianxingChen/RoboTwin2.0), kept under $L3D_DATA/assets, symlinked into the RoboTwin tree
mkdir -p $ASSETS
if [ ! -d $ASSETS/embodiments ]; then
  (cd $ASSETS && python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(repo_id="TianxingChen/RoboTwin2.0", allow_patterns=["background_texture.zip","embodiments.zip","objects.zip"], local_dir=".", repo_type="dataset")
PY
  for z in background_texture embodiments objects; do [ -d $z ] || unzip -q -o $z.zip; done)
fi
for d in embodiments objects background_texture; do
  [ -L $RT/assets/$d ] || { rm -rf $RT/assets/$d; ln -s $ASSETS/$d $RT/assets/$d; }
done
(cd $RT && python scripts/update_embodiment_config_path.py)   # writes absolute paths into curobo_*.yml from *_tmp.yml

# 7. XPolicyLab (deploy-your-policy stack; submodule of RoboTwin)
if [ -z "$(ls -A $RT/XPolicyLab 2>/dev/null)" ]; then git clone https://github.com/XPolicyLab/XPolicyLab.git $RT/XPolicyLab; fi
$UV pip install -e $RT/XPolicyLab || echo "WARN: XPolicyLab install failed"

# 8. freeze
$UV pip install pytest
$UV pip freeze > $HERE/../env/requirements-robotwin.txt
echo SETUP_DONE

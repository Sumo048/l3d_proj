#!/bin/bash
# Build the whole L3D stack on a grogu GPU node's local /scratch (grogu port of scripts/setup_env.sh + the vLLM env):
#   $L3D_DATA/envs/robotwin  py3.10 RoboTwin env (pins from env/requirements-robotwin.txt), cuRobo v0.7.8 built with
#                            /usr/local/cuda-12.1 nvcc + conda gcc-12 (system gcc is 8.5)
#   $L3D_DATA/envs/stdcxx    libstdc++/libgcc_s of gcc-12 only (GLIBCXX >= 3.4.30 for the cuRobo extension)
#   $L3D_DATA/envs/vlm       py3.12 vLLM 0.33.0 (as env/requirements-vlm-deltaai.txt)
#   $L3D_DATA/weights        Qwen/Qwen3.6-27B-FP8, IffYuan/Embodied-R1.5
#   $L3D_DATA/assets         RoboTwin2.0 embodiments / objects / background_texture, symlinked into RoboTwin @ ea8b211
# Idempotent: every step is skipped when its output exists. Run inside a job on the target node:
#   L3D_DATA=/scratch/$USER/l3d bash scripts/setup_grogu.sh
set -eo pipefail
D=${L3D_DATA:?set L3D_DATA}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
UV=$HOME/.local/bin/uv
CONDA=$HOME/miniconda3/bin/conda
export UV_HTTP_TIMEOUT=900 UV_CONCURRENT_DOWNLOADS=4
export UV_CACHE_DIR=${UV_CACHE_DIR:-/dev/shm/$USER-l3d-uv} UV_LINK_MODE=copy PYTHONPYCACHEPREFIX=$D/pycache HF_HOME=$D/cache/hf
mkdir -p $D/{envs,weights,assets,third_party,cache,logs/setup}
L=$D/logs/setup
echo "setup start $(date) host $(hostname)"; df -h $D | tail -1
AVAIL=$(df -BG --output=avail $D | tail -1 | tr -dc 0-9)
[ "$AVAIL" -ge 90 ] || [ -f $D/weights/Embodied-R1.5/.done ] || { echo "need >=90 GB free on $D, have ${AVAIL} GB"; exit 1; }

# ---------------------------------------------------------------- downloads (background)
if [ ! -x $D/envs/hf/bin/hf ]; then
  $UV venv -q --python 3.12 $D/envs/hf && $UV pip install -q -p $D/envs/hf/bin/python "huggingface_hub[hf_transfer]>=0.34"
fi
download() {
  export HF_HUB_ENABLE_HF_TRANSFER=1
  for m in Qwen/Qwen3.6-27B-FP8 IffYuan/Embodied-R1.5; do
    n=${m##*/}; [ -f $D/weights/$n/.done ] && continue
    $D/envs/hf/bin/hf download $m --local-dir $D/weights/$n && touch $D/weights/$n/.done
  done
  if [ ! -f $D/assets/.done ]; then
    $D/envs/hf/bin/hf download TianxingChen/RoboTwin2.0 --repo-type dataset --local-dir $D/assets \
        --include background_texture.zip embodiments.zip objects.zip
    (cd $D/assets && for z in background_texture embodiments objects; do [ -d $z ] || unzip -q -o $z.zip; done \
        && rm -f *.zip) && touch $D/assets/.done
  fi
  echo "DOWNLOADS DONE $(date)"
}
download > $L/download.log 2>&1 &
DL=$!

# ---------------------------------------------------------------- vLLM env (background)
vlm() {
  [ -x $D/envs/vlm/bin/vllm ] && { echo "vlm env exists"; return 0; }
  $UV venv -q --python 3.12 $D/envs/vlm
  for k in 1 2 3; do $UV pip install -p $D/envs/vlm/bin/python vllm==0.33.0 openai pillow pyyaml numpy && break; echo "retry $k"; done
  $D/envs/vlm/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
  echo "VLM ENV DONE $(date)"
}
vlm > $L/vlm.log 2>&1 &
VL=$!

# ---------------------------------------------------------------- gcc-12 toolchain + stdcxx
if [ ! -x $D/envs/gcc12/bin/g++ ]; then
  $CONDA create -q -y -p $D/envs/gcc12 -c conda-forge "gcc=12" "gxx=12" > $L/gcc12.log 2>&1
fi
mkdir -p $D/envs/stdcxx
for f in $D/envs/gcc12/lib/libstdc++.so* $D/envs/gcc12/lib/libgcc_s.so*; do ln -sf $f $D/envs/stdcxx/; done
export LD_LIBRARY_PATH=$D/envs/stdcxx

# ---------------------------------------------------------------- RoboTwin + env
RT=$D/third_party/RoboTwin
if [ ! -d $RT/.git ]; then
  git clone -q https://github.com/robotwin-Platform/RoboTwin $RT && git -C $RT checkout -q ea8b211
fi
ENV=$D/envs/robotwin
if [ ! -f $ENV/.pydeps_done ]; then
  [ -x $ENV/bin/python ] || $UV venv -q --python 3.10 $ENV
  # exact pins of the env the results were produced with; editable / source-only lines handled separately
  grep -v -E '^-e |^pytorch3d==|^cwevals==' $REPO/env/requirements-robotwin.txt > $D/cache/req-robotwin.txt
  if ! $UV pip install -p $ENV/bin/python -r $D/cache/req-robotwin.txt > $L/robotwin_pip.log 2>&1; then
    echo "pinned install failed (see $L/robotwin_pip.log); falling back to RoboTwin requirements + key pins"
    $UV pip install -p $ENV/bin/python -r $RT/script/requirements.txt 2>/dev/null \
      || $UV pip install -p $ENV/bin/python -r $RT/scripts/requirements.txt
    $UV pip install -p $ENV/bin/python torch==2.4.1 torchvision==0.19.1 sapien==3.0.0b1 mplib==0.2.1 numpy==1.26.4 \
        setuptools==69.5.1 trimesh==4.4.3 openai pytest pyyaml warp-lang==1.12.0 transforms3d
  fi
  $UV pip install -p $ENV/bin/python --no-deps pytorch3d \
      -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt241/download.html || echo "WARN: pytorch3d (optional)"
  SITE=$($ENV/bin/python -c "import sapien,os;print(os.path.dirname(os.path.dirname(sapien.__file__)))")
  sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' $SITE/sapien/wrapper/urdf_loader.py
  sed -i -E 's/srdf_file = urdf_file\[:-4\] \+ "srdf"/srdf_file = urdf_file[:-4] + ".srdf"/' $SITE/sapien/wrapper/urdf_loader.py
  sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' $SITE/mplib/planner.py
  touch $ENV/.pydeps_done
fi
if ! $ENV/bin/python -c "import curobo.curobolib.kinematics_fused_cu" 2>/dev/null; then
  export CUDA_HOME=/usr/local/cuda-12.1 PATH=/usr/local/cuda-12.1/bin:$D/envs/gcc12/bin:$PATH
  export CC=$D/envs/gcc12/bin/gcc CXX=$D/envs/gcc12/bin/g++ CUDAHOSTCXX=$D/envs/gcc12/bin/g++
  export TORCH_CUDA_ARCH_LIST="8.6;8.9" MAX_JOBS=${SLURM_CPUS_PER_TASK:-8}
  [ -d $D/third_party/curobo ] || git clone -q --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git $D/third_party/curobo
  $UV pip install -p $ENV/bin/python wheel ninja
  (cd $D/third_party/curobo && $UV pip install -p $ENV/bin/python -e . --no-build-isolation) > $L/curobo.log 2>&1 \
    || { echo "cuRobo build FAILED"; tail -40 $L/curobo.log; exit 1; }
  $UV pip install -p $ENV/bin/python warp-lang==1.12.0 setuptools==69.5.1
fi
$ENV/bin/python -c "import sapien, mplib, torch, curobo, openai; print('robotwin env OK torch', torch.__version__)"
echo "ROBOTWIN ENV DONE $(date)"

wait $VL || { echo "vLLM env FAILED"; tail -30 $L/vlm.log; exit 1; }
wait $DL || { echo "downloads FAILED"; tail -30 $L/download.log; exit 1; }
for d in embodiments objects background_texture; do
  [ -L $RT/assets/$d ] || { mkdir -p $RT/assets; rm -rf $RT/assets/$d; ln -s $D/assets/$d $RT/assets/$d; }
done
(cd $RT && $ENV/bin/python script/update_embodiment_config_path.py 2>/dev/null || $ENV/bin/python scripts/update_embodiment_config_path.py)
ls $D/weights/*/ | head -20; du -sh $D/weights/* $D/assets 2>/dev/null
rm -rf "$UV_CACHE_DIR"
echo "SETUP DONE $(date)"

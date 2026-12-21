#!/usr/bin/env bash
# Ubuntu source host only. Run as "chrt -i 0 taskset -c 20-31 bash verify_l4_bundle.sh ARCHIVE".
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
archive="$(realpath "$1")"
test -f "$archive"
cd "$(dirname "$archive")"
sha256sum -c "$(basename "$archive").sha256"
testdir="$(mktemp -d "$here/checks/l4prep/unpack.XXXXXXXX")"
echo "Isolated bundle at $testdir"
tar xzf "$archive" -C "$testdir"
cd "$testdir/s0_l4"
sha256sum --quiet -c SHA256SUMS
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
export LIBGL_ALWAYS_SOFTWARE=1 MESA_LOADER_DRIVER_OVERRIDE=swrast GALLIUM_DRIVER=llvmpipe MESA_SHADER_CACHE_DISABLE=true
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json MUJOCO_GL=egl EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
r="$HOME/dexgym/artifacts/hand_s0/runtime_v1"
export PYTHONPATH="$r/dexgym-numpy-fresh:$r/dexgym-isaaclab-fresh:$r/dexgym-scipy-fresh:$r/dexgym-omniclient-fresh:$r/dexgym-usd-overlay:/dev/shm/dexgym-v1f-seed49-runtime312"
export L4_PYTHON="$HOME/isaacsim-6.0.1/bin/python" L4_EXTRA_SITE="$HOME/dexgym/.venv/lib/python3.12/site-packages"
launch=tools/s0_stage2_1220/run_l4.sh
bash "$launch" l4_dagger.py --plan > "$testdir/plan.json"
bash "$launch" l4_probe.py | tee "$testdir/probe.log"
strace -f -qq -e trace=openat -o "$testdir/files.log" bash "$launch" check_l4.py --pool-smoke | tee "$testdir/check.log"
if grep -E -m 4 'openat.*"/home/ubuntu/(dexgym/(worktrees|tools/s0_(fixed|d435)_)|hoi_ws/).* = [[:digit:]]+' "$testdir/files.log"; then
  echo "Loaded assets outside the bundle" >&2
  exit 1
fi
test ! -e tools/s0_stage2_1220/runs
sha256sum --quiet -c SHA256SUMS
echo "Verified packed L4 tree, no run created"

#!/usr/bin/env bash
# Run from a tested checkout with the CUDA Python environment activated.
# Each invocation writes a private directory. No automatic upload.
set -euo pipefail
cd "$(dirname "$0")/.."
profile=${1:-laptop}
case "$profile" in
  laptop|large) ;;
  *) echo "Usage: bash benchmarks/cuda_followup.sh [laptop|large]" >&2; exit 2 ;;
esac
py="$("${PYTHON:-python}" -c 'import sys; print(sys.executable)')"
root="$(mktemp -d "${TMPDIR:-/tmp}/jaxpolrt-gpu.XXXXXXXX")"
root="$(cd "$root" && pwd -P)"
origin="$PWD"
revision="$(git rev-parse HEAD)"
archive_path="$root/jaxpolrt-cuda-$profile-${revision:0:12}.tar.gz"
out="$root/report"
mkdir "$out" "$out/logs" "$out/resources" "$out/regression" "$root/source"
printf 'command\texit_code\n' > "$out/status.tsv"
sampler=""
archive() {
  if [[ -n "$sampler" ]]; then
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
  fi
  git -C "$origin" rev-parse HEAD > "$out/git-head-at-exit.txt" || true
  tar -czf "$archive_path" -C "$root" report
  printf 'Local archive: %s\n' "$archive_path"
}
trap archive EXIT
# Pin this job to the local commit, even if the user pulls while CUDA runs.
printf '%s\n' "$revision" > "$out/git-head.txt"
git status --short --branch --untracked-files=no > "$out/git-status.txt"
git archive "$revision" | tar -x -C "$root/source"
printf 'Testing %s at %s\n' "$profile" "$revision"
if ! git diff --quiet "$revision"; then
  echo "Using committed sources only. Local edits are excluded from the snapshot." >&2
fi
cd "$root/source"
uname -srm > "$out/host.txt"
if command -v lscpu >/dev/null; then lscpu >> "$out/host.txt"; fi
printf '%s\n' "$profile" > "$out/profile.txt"
"$py" -m pip list --format=json > "$out/dependencies.json"
export PYTHONPATH="$PWD" JAX_ENABLE_X64=1 JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=0
unset XLA_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_ALLOCATOR
unset XLA_PYTHON_CLIENT_COLLECTIVE_MEM_SIZE_MB

failed=()
record() {
  local name=$1 rc=0
  shift
  printf '%s\n' "$name"
  printf '%s\t%s\tstart\n' "$(date -Is)" "$name" >> "$out/timing.tsv"
  "$@" > "$out/logs/$name.log" 2>&1 || rc=$?
  printf '%s\t%s\tend\n' "$(date -Is)" "$name" >> "$out/timing.tsv"
  printf '%s\t%s\n' "$name" "$rc" >> "$out/status.tsv"
  if ((rc)); then
    failed+=("$name")
    tail -n 25 "$out/logs/$name.log" >&2
  fi
  return "$rc"
}

# Match the source fingerprint written by the forward workflow.
record source env JAX_PLATFORMS=cpu "$py" - <<'PYTHON'
import sys
from pathlib import Path

import jax
import jaxpolrt
from jaxpolrt.workflow import _package_source_sha256

print(sys.version, jax.__version__)
package = Path(jaxpolrt.__file__).resolve().parent
if package != Path.cwd() / "jaxpolrt" or jax.__version__ != "0.12.1":
    raise SystemExit(f"Expected the snapshot and JAX 0.12.1, found {package} and JAX {jax.__version__}")
print("jaxpolrt_source_sha256", _package_source_sha256(package))
PYTHON
cp "$out/logs/source.log" "$out/python.txt"

# A failed CUDA probe prevents device checks. Other jobs can fail independently.
independent() { record "$@" || :; }
independent hardware nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
# Optional device-wide telemetry. Some WSL drivers have only partial support.
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,temperature.gpu,clocks.sm \
  --format=csv -lms 1000 > "$out/device-samples.csv" 2> "$out/logs/sampling.log" &
sampler=$!
record probe "$py" benchmarks/cuda_regression.py --probe-only --report-dir "$out/probe"
independent regression "$py" benchmarks/cuda_regression.py --report-dir "$out/regression"
export JAX_PLATFORMS=cuda

# Fetch only the three pinned, hash-checked text catalogs.
raw=https://raw.githubusercontent.com
gas="$raw/polaris-MCRT/POLARIS/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas"
co="$raw/dullemond/radmc3d-2.0/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1"
catalog() {
  local url=$1 file=$2 digest=$3
  curl -fLsS --retry 2 --max-time 90 "$url/$file" -o "$root/$file" || return
  printf '%s  %s\n' "$digest" "$root/$file" | sha256sum --check | tee -a "$out/catalog-sha256.txt"
}
co_ok=1 cn_ok=1
record molecule_co.inp catalog "$co" molecule_co.inp dff14afbae7ec8cff5b9ba144519d3ef45075a4e2fc32fac3394683c7a2068c9 || co_ok=0
record cn.dat catalog "$gas" cn.dat 8c12dede498e00619074a30b38b2e945ee8dcae2e071fc60760e856cb0544179 || cn_ok=0
record cn_zeeman.dat catalog "$gas" cn_zeeman.dat 69a2c6a054f7243cd1ca4eb9b9d302e6093e4e96e07933956f59554e3c1cd818 || cn_ok=0
if ((co_ok)); then
  independent co-six "$py" -m benchmarks.nonlocal_cartesian --streamed --levels 6 \
    --co-catalog "$root/molecule_co.inp" --report "$out/regression/co-six.json"
fi
if ((cn_ok)); then
  independent cn-resolved "$py" benchmarks/anomalous_cn.py --gas "$root/cn.dat" \
    --zeeman "$root/cn_zeeman.dat" --cats-field-scale 100 --no-plot --output-dir "$out/regression/cn"
fi

measure() {
  local label=$1 platform=$2
  shift 2
  record "$label" env JAX_PLATFORMS="$platform" "$py" benchmarks/solver_resources.py \
    --platform "$platform" --operation gradient --repeats 5 --report "$out/resources/$label.json" "$@"
}
for platform in cpu cuda; do
  for fixture in rayleigh-cartesian mueller-cartesian; do
    measure "$fixture-12-$platform" "$platform" --fixture "$fixture" --geometry compare --size 12 --cartesian-axes || continue
  done
  oblique=(--fixture mueller-cartesian --size 8 --polar 2 --azimuth 4)
  measure "mueller-8-oblique-$platform" "$platform" --geometry compare "${oblique[@]}" || :
  measure "mueller-8-sweep-$platform" "$platform" --geometry sweep "${oblique[@]}" || :
  measure "rank-8-$platform" "$platform" --geometry sweep "${oblique[@]}" --mueller-angular-rank 9 || :
  for pre in isotropic diffusion; do
    measure "thick-12-$pre-$platform" "$platform" --fixture mueller-cartesian --geometry streamed \
      --size 12 --thick-cloud --cartesian-axes --krylov-restart 8 --mueller-preconditioner "$pre" || :
  done
  for mode in full restricted camera; do
    measure "core-8-$mode-$platform" "$platform" --geometry sweep "${oblique[@]}" --scattering-core "$mode" || :
  done
done

# Check whether the small six-axis timing anomaly persists after larger runs.
for side in 16 32 12; do
  measure "rayleigh-repeat-$side" cuda --fixture rayleigh-cartesian --geometry streamed \
    --size "$side" --cartesian-axes || continue
done
if [[ "$profile" == large ]]; then
  if ((co_ok)); then
    for platform in cpu cuda; do
      measure "scalar-$platform" "$platform" --fixture scalar-camera --size 24 --scalar-polarized-oblique \
        --co-catalog "$root/molecule_co.inp" --arrays "$out/resources/scalar-$platform.npz" || continue
    done
  fi
  if ((cn_ok)); then
    measure cn-resolved-cuda cuda --fixture cn-cats --cn-gas "$root/cn.dat" \
      --cn-zeeman "$root/cn_zeeman.dat" --cats-field-scale 100 || :
  fi
  measure mueller-14-sweep cuda --fixture mueller-cartesian --geometry sweep \
    --size 14 --polar 4 --azimuth 8 --linear-solver gmres || :
  for mode in full restricted camera; do
    measure "core-20-$mode-cuda" cuda --fixture mueller-cartesian --geometry sweep \
      --size 20 --polar 4 --azimuth 8 --scattering-core "$mode" || :
  done
  dense=(--fixture mueller-cartesian --geometry sweep --size 20 --polar 4 --azimuth 8)
  measure dense-20-cuda cuda "${dense[@]}" || :
  measure rank-20-cuda cuda "${dense[@]}" --mueller-angular-rank 9 || :
  measure short-20-cuda cuda "${dense[@]}" --krylov-restart 4 || :
  # Stop increasing grid size only for the solver that failed.
  for solver in source_iteration gmres bicgstab; do
    for side in 14 24 32; do
      measure "mueller-$side-$solver" cuda --fixture mueller-cartesian --geometry streamed \
        --size "$side" --polar 4 --azimuth 8 --ray-batch-size 512 --linear-solver "$solver" || break
    done
  done
fi
independent parity env JAX_PLATFORMS=cpu "$py" benchmarks/cuda_parity.py "$out/resources" "$profile"
if ((${#failed[@]})); then
  printf 'Failed jobs: %s\n' "${failed[*]}" >&2
  exit 1
fi

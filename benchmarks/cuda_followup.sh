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
py="${PYTHON:-python}"
root="$(mktemp -d "${TMPDIR:-/tmp}/jaxpolrt-gpu.XXXXXXXX")"
out="$root/report"
mkdir "$out" "$out/logs" "$out/resources"
printf 'command\texit_code\n' > "$out/status.tsv"
sampler=""
archive() {
  if [[ -n "$sampler" ]]; then
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
  fi
  tar -czf "$root/jaxpolrt-cuda-report.tar.gz" -C "$root" report
  printf 'Local archive: %s\n' "$root/jaxpolrt-cuda-report.tar.gz"
}
trap archive EXIT
git rev-parse HEAD > "$out/git-head.txt"
git status --short --branch > "$out/git-status.txt"
uname -srm > "$out/host.txt"
if command -v lscpu >/dev/null; then lscpu >> "$out/host.txt"; fi
printf '%s\n' "$profile" > "$out/profile.txt"
"$py" -c 'import sys, jax; print(sys.version, jax.__version__); assert jax.__version__ == "0.12.1"' > "$out/python.txt"
"$py" -m pip list --format=json > "$out/dependencies.json"
export PYTHONPATH="$PWD" JAX_ENABLE_X64=1 JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_COMPILATION_CACHE=0
unset XLA_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_ALLOCATOR
unset XLA_PYTHON_CLIENT_COLLECTIVE_MEM_SIZE_MB

record() {
  local name=$1 rc=0
  shift
  printf '%s\n' "$name"
  printf '%s\t%s\tstart\n' "$(date -Is)" "$name" >> "$out/timing.tsv"
  "$@" > "$out/logs/$name.log" 2>&1 || rc=$?
  printf '%s\t%s\tend\n' "$(date -Is)" "$name" >> "$out/timing.tsv"
  printf '%s\t%s\n' "$name" "$rc" >> "$out/status.tsv"
  if ((rc)); then tail -25 "$out/logs/$name.log" >&2; fi
  return "$rc"
}
record hardware nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
# Optional device-wide telemetry. Some WSL drivers have only partial support.
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,temperature.gpu,clocks.sm \
  --format=csv -lms 1000 > "$out/device-samples.csv" 2> "$out/logs/sampling.log" &
sampler=$!
record probe "$py" benchmarks/cuda_regression.py --probe-only --report-dir "$out/probe"
record regression "$py" benchmarks/cuda_regression.py --report-dir "$out/regression"
export JAX_PLATFORMS=cuda
record source-iteration "$py" -m benchmarks.mueller_cartesian --linear-solver source_iteration \
  --report "$out/regression/mueller-source.json"

# Fetch only the three pinned, hash-checked text catalogs.
raw=https://raw.githubusercontent.com
gas="$raw/polaris-MCRT/POLARIS/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas"
co="$raw/dullemond/radmc3d-2.0/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1"
catalog() {
  local url=$1 file=$2 digest=$3
  record "$file" curl -fLsS --retry 2 "$url/$file" -o "$root/$file"
  printf '%s  %s\n' "$digest" "$root/$file" | sha256sum --check >> "$out/catalog-sha256.txt"
}
catalog "$co" molecule_co.inp dff14afbae7ec8cff5b9ba144519d3ef45075a4e2fc32fac3394683c7a2068c9
catalog "$gas" cn.dat 8c12dede498e00619074a30b38b2e945ee8dcae2e071fc60760e856cb0544179
catalog "$gas" cn_zeeman.dat 69a2c6a054f7243cd1ca4eb9b9d302e6093e4e96e07933956f59554e3c1cd818
record co-six "$py" -m benchmarks.nonlocal_cartesian --streamed --levels 6 \
  --co-catalog "$root/molecule_co.inp" --report "$out/regression/co-six.json"
record cn-resolved "$py" benchmarks/anomalous_cn.py --gas "$root/cn.dat" \
  --zeeman "$root/cn_zeeman.dat" --cats-field-scale 100 --no-plot --output-dir "$out/regression/cn"

measure() {
  local label=$1 platform=$2
  shift 2
  record "$label" env JAX_PLATFORMS="$platform" "$py" benchmarks/solver_resources.py \
    --platform "$platform" --operation gradient --repeats 5 --report "$out/resources/$label.json" "$@"
}
for platform in cpu cuda; do
  for fixture in rayleigh-cartesian mueller-cartesian; do
    measure "$fixture-12-$platform" "$platform" --fixture "$fixture" --geometry compare --size 12 --cartesian-axes
  done
done

# Check whether the small six-axis timing anomaly persists after larger runs.
for side in 16 32 12; do
  measure "rayleigh-repeat-$side" cuda --fixture rayleigh-cartesian --geometry streamed \
    --size "$side" --cartesian-axes
done
record parity-axes env JAX_PLATFORMS=cpu "$py" benchmarks/cuda_parity.py "$out/resources" laptop
if [[ "$profile" == large ]]; then
  for platform in cpu cuda; do
    measure "scalar-$platform" "$platform" --fixture scalar-camera --size 24 --scalar-polarized-oblique \
      --co-catalog "$root/molecule_co.inp" --arrays "$out/resources/scalar-$platform.npz"
  done
  measure cn-resolved-cuda cuda --fixture cn-cats --cn-gas "$root/cn.dat" \
    --cn-zeeman "$root/cn_zeeman.dat" --cats-field-scale 100
  for side in 14 24 32; do
    for solver in source_iteration gmres bicgstab; do
      measure "mueller-$side-$solver" cuda --fixture mueller-cartesian --geometry streamed \
        --size "$side" --polar 4 --azimuth 8 --ray-batch-size 512 --linear-solver "$solver"
    done
  done
  record parity env JAX_PLATFORMS=cpu "$py" benchmarks/cuda_parity.py "$out/resources" large
fi

# JAXPolRT CUDA 本地验证交接

在 Linux 或 WSL2 上验证 `extreme` 的 CUDA 正向、梯度和科学基准，并测量相同物理配置下的运行时间与显存。 [CUDA 使用说明](../docs/cuda.md) · [CPU 测量与原始对照参数](extreme.md)

## 推荐复测方式

在 Linux 或 WSL2 上进入仓库根目录，激活带 JAX 0.12.1 的 CUDA 环境。首次安装使用 `python -m pip install -e '.[cuda13,test,prototype]'`。CUDA 12 环境将 `cuda13` 改为 `cuda12`。之后每轮运行同一命令即可。

```sh
git switch extreme && git pull --ff-only && bash benchmarks/cuda_followup.sh large
```

- `laptop` 适合小显存设备。包含探针、完整回归、严格压力测试、六能级 CO、强场 CN 和 12³ 六方向散射梯度。8³ Mueller 算例在 CPU 和 CUDA 上对照八个斜方向的显式路径、流式路径和扫描法。非零 Stokes V 另用独立稠密求解器核验。随后依次重测 16³、32³、12³ 轴向 Rayleigh 流式梯度。
- `large` 适合 4090 等大显存设备。追加 24³ 斜视 CO 全图与梯度、强场 CN 资源测量，以及 14³、24³、32³ 三档 32 方向 Mueller 流式求解。14³ 还用相同的 GMRES 参数对照扫描法。资源测量每组执行五次预热后的计时。建议使用空闲的单卡 Linux 主机，多卡时可先设 `CUDA_VISIBLE_DEVICES`。

两档均在 `regression/` 下保存独立参考对照。先看 `mueller-angular.json` 和 `mueller-restricted.json` 中非零 V、切向与伴随的核验结果，再看 `mueller-thick.json` 中扩散预条件单独运行和搭配四个角度模态时的稠密矩阵对照。部分诊断刻意限制迭代预算，`invalidated` 列出被求解器拒绝的输出。

在 `resources/parity.json` 核对四幅 Stokes 图和所选梯度后，再比较 `resources/` 下同名 JSON 的耗时与内存。各组运行五次同步热计时，包含正向成图和标量信号的梯度。应分别报告编译时间、热运行中位数、设备分配器实测峰值和编译器临时缓冲区估计。角度基缩减后仍会保留完整角度解，基向量的缩减倍数不能直接当做显存节省倍数。

- 两档均对照 CPU 和 CUDA。8³ 散射核用 `core-8-full-*` 分别核对 `core-8-restricted-*` 和 `core-8-camera-*`。后两者的散射体素数上限相同，只有 `camera` 的 `mueller_camera_only` 为真。比较后两组的耗时与实测显存，可单独判断仅输出相机结果的效果。
- 8³ 稠密云比较 `mueller-8-sweep-*` 和 `rank-8-*`，保持八个方向和 GMRES 重启长度 24，仅将完整角度基改成九个模态。
- 两档均在 12³ 高光深云上比较 `thick-12-isotropic-*` 与 `thick-12-diffusion-*`。采用六个轴向、重启长度 8、偏振入射，沿 y 的单格光深为 4–8，反照率约为 0.9999。该测试考察固定离散下的迭代效率，角度和空间分辨率的收敛性需要另行验证。
- `large` 追加 20³、32 方向的 CUDA 对照。散射核重复 `core-20-{full,restricted,camera}-cuda` 三组。稠密云用 `dense-20-cuda` 作基线，`rank-20-cuda` 只改角度模态数为 9，`short-20-cuda` 只改重启长度为 4。分别记录显存与耗时变化。

[脚本](cuda_followup.sh)从启动时的本地提交创建独立快照，不包含未提交的修改。运行中可继续更新原仓库。回传的压缩包名为 `jaxpolrt-cuda-<档位>-<提交前12位>.tar.gz`。`git-head.txt` 为实际测试提交，`git-head-at-exit.txt` 为结束时原仓库的提交，`python.txt` 记录 JAX 版本和与正向工作流一致的包源码 SHA-256。

CUDA 探针失败时停止设备测试。三个固定版本谱表分别校验 SHA-256，下载或校验失败时跳过依赖该谱表的任务。大网格测量若某种求解器失败，停止扩大该求解器的网格。其余独立任务仍会运行。检查 `status.tsv` 和 [数值配对](cuda_parity.py)的 `resources/parity.json`，缺失配对会标记失败。任一失败会让脚本最终返回非零退出码。脚本打印压缩包路径，不会自动上传。回传前可检查依赖列表、Git 状态、硬件信息和日志。

若出现 `pinned host staging buffer` 错误，先核对探针阶段的锁页主机内存错误和可用主机内存，再看设备显存。可查看 `allocator_environment.json`、`allocator_peak_first_observed_at` 和 `allocator_peak_grew_during_execution`。如果编译阶段已经达到累计峰值，执行期间的独立峰值仍未知。`device-samples.csv` 每秒记录一次整卡数据，配合 `timing.tsv` 查看设备负载和频率变化，可能遗漏短时峰值，也包含其他进程。部分 WSL 驱动不支持所有采样字段。

下文为手动复现旧版相机基线和独立测量的可选流程。仅在明确需要比较预分配策略时设置 `JAXPOLRT_TEST_PREALLOC=1`。

## 准备独立环境

手动流程默认检出克隆时的 `origin/extreme`，可用 `JAXPOLRT_REVISION` 指定复测提交。相机优化的对照基线为 `8e1971470e17e2965973b102db5db2724089f121`。准备 Python 3.12、Git、`curl` 和 `nvidia-smi`。使用可读取仓库的现有 Git 身份，或将 `JAXPOLRT_SOURCE` 设为已有仓库的本地路径。先根据 GPU 和驱动选定 `JAXPOLRT_CUDA_EXTRA=cuda12` 或 `cuda13`。如有多张卡，可将 `JAXPOLRT_GPU_INDEX` 设为 `nvidia-smi` 显示的目标 GPU 索引，默认物理索引为 0。下面各代码块在同一个 Bash 会话依次执行。 [JAX 的 NVIDIA 硬件与驱动要求](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)

```bash
set -euo pipefail
revision="${JAXPOLRT_REVISION:-origin/extreme}"
source_repo="${JAXPOLRT_SOURCE:-https://github.com/S-Yuan137/JAXPolRT.git}"
cuda_extra="${JAXPOLRT_CUDA_EXTRA:-cuda12}"
gpu_index="${JAXPOLRT_GPU_INDEX:-0}"
case "$cuda_extra" in
  cuda12|cuda13) ;;
  *) printf 'Use JAXPOLRT_CUDA_EXTRA=cuda12 or cuda13\n' >&2; exit 2 ;;
esac

run_root="$(mktemp -d "${TMPDIR:-/tmp}/jaxpolrt-cuda.XXXXXXXX")"
report="$run_root/report"
mkdir -p "$report/logs" "$report/resources"
printf 'Report directory: %s\n' "$report"
printf 'command\texit_code\n' > "$report/status.tsv"

run_log() {
  local label="$1" rc=0
  shift
  "$@" 2>&1 | tee "$report/logs/$label.log" || rc=$?
  printf '%s\t%s\n' "$label" "$rc" >> "$report/status.tsv"
  return "$rc"
}

run_log nvidia-smi nvidia-smi -i "$gpu_index" \
  --query-gpu=index,name,driver_version,memory.total,memory.used,memory.free --format=csv
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu_index" --query-gpu=uuid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES
run_log clone git clone "$source_repo" "$run_root/JAXPolRT"
cd "$run_root/JAXPolRT"
run_log checkout git switch --detach "$revision"
git rev-parse HEAD > "$report/git-head.txt"
git status --short --branch > "$report/git-status.txt"
{
  uname -srm
  python3.12 --version
  printf 'JAX CUDA extra: %s\nGPU index on host: %s\n' "$cuda_extra" "$gpu_index"
  if command -v lscpu > /dev/null; then
    lscpu
  fi
} > "$report/host.txt"

run_log venv python3.12 -m venv "$run_root/venv"
py="$run_root/venv/bin/python"
run_log install "$py" -m pip install -e ".[test,prototype,$cuda_extra]"
"$py" -m pip list --format=json > "$report/dependencies.json"
"$py" -c 'from importlib.metadata import version; assert version("jax") == "0.12.1"'

default_allocator=(env -u PYTHONPATH -u XLA_PYTHON_CLIENT_PREALLOCATE \
  -u XLA_PYTHON_CLIENT_MEM_FRACTION -u XLA_PYTHON_CLIENT_ALLOCATOR \
  -u XLA_CLIENT_MEM_FRACTION -u XLA_PYTHON_CLIENT_COLLECTIVE_MEM_SIZE_MB)
safe_allocator=("${default_allocator[@]}" XLA_PYTHON_CLIENT_PREALLOCATE=false)
```

## 验证 GPU 与科学结果

先运行 FP64 CUDA 探针，再运行完整套件。探针记录 `device.json` 并检查编译结果的 CUDA 设备归属。完整套件运行 pytest、严格科学压力基准和独立散射、相机及可见度对照，各项沿用仓库内的数值门槛。命令失败时先回传当前日志与退出码，定位首个失败环节。 [验证驱动](cuda_regression.py)

```bash
run_log cuda-probe "${safe_allocator[@]}" "$py" benchmarks/cuda_regression.py \
  --probe-only --report-dir "$report/probe"
run_log cuda-regression "${safe_allocator[@]}" "$py" benchmarks/cuda_regression.py \
  --report-dir "$report/regression"
run_log coupled-cats-reference "${safe_allocator[@]}" JAX_PLATFORMS=cuda "$py" \
  benchmarks/coupled_forward.py --report "$report/regression/coupled-cats.json"
```

## 测量配对时间与内存

下面的 `profile` 每次启动一个新的 Python 进程。`solver_resources.py` 再为显式与流式几何、正向与梯度分别创建子进程，禁用持久编译缓存并同步每次计时。`default` 使用 JAX 默认显存分配策略，`no-prealloc` 设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false`。每次比较保持网格、角度、精度、求解器、重启长度、光线批量与重复次数相同。使用同一提交和 Python 环境重跑 CPU，便于配对核对结果与计时。 [资源基准](solver_resources.py)

```bash
profile() {
  local platform="$1" allocator="$2" label="$3"
  shift 3
  local allocator_override=()
  if [[ "$allocator" == no-prealloc ]]; then
    allocator_override=(XLA_PYTHON_CLIENT_PREALLOCATE=false)
  fi
  run_log "$label" "${default_allocator[@]}" "${allocator_override[@]}" \
    JAX_PLATFORMS="$platform" "$py" benchmarks/solver_resources.py \
    --platform "$platform" --device-index 0 --repeats 7 \
    --report "$report/resources/$label.json" "$@"
}

for fixture in rayleigh-cartesian mueller-cartesian; do
  opts=(--fixture "$fixture" --geometry compare --operation both --size 12 \
    --cartesian-axes --ray-batch-size 64 --linear-solver gmres --krylov-restart 24)
  profile cpu default "$fixture-12-axes-cpu" "${opts[@]}"
  if [[ "${JAXPOLRT_TEST_PREALLOC:-0}" == 1 ]]; then
    profile cuda default "$fixture-12-axes-cuda-default" "${opts[@]}"
  fi
  profile cuda no-prealloc "$fixture-12-axes-cuda-no-prealloc" "${opts[@]}"
done
```

关注 `parity.forward.pass`、`parity.gradient.pass` 和各项 `converged`。对照 `camera_iquv_differences_over_peak_i` 和 `max_gradient_difference_over_peak` 核对显式与流式结果。每对记录 `compilation_seconds`、`first_execution_seconds`、`warm_execution_median_seconds`，以及 `allocator_peak_in_use_bytes` 和 `allocator_bytes_by_phase`。`process_peak_rss_bytes` 是含编译的宿主进程累计峰值，`compiler_executable_buffer_estimates` 是静态估计，CUDA 分配器的累计峰值用于显存比较。保留缺失字段的 `null`。解释预分配时同时查看使用量和保留量，后者由后端在可用时提供。 [过往 CPU 资源报告](results/extreme_volume_report.json)

### 测量本轮相机优化

两次均用候选提交中的同一基准脚本。通过 `PYTHONPATH` 选择基线或候选的求解器源码。比较绝对 Stokes 与直接对比度两个产品，以及对密度、磁场和温度的所选梯度。报告同时保留编译、热运行与分配器峰值。

```bash
baseline_rev=8e1971470e17e2965973b102db5db2724089f121
run_log baseline-worktree git worktree add --detach "$run_root/baseline" "$baseline_rev"
printf '%s\n' "$baseline_rev" > "$report/baseline-git-head.txt"
catalog="$run_root/molecule_co.inp"
catalog_url='https://raw.githubusercontent.com/dullemond/radmc3d-2.0/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp'
run_log catalog curl --fail --location --output "$catalog" "$catalog_url"
printf '%s  %s\n' dff14afbae7ec8cff5b9ba144519d3ef45075a4e2fc32fac3394683c7a2068c9 "$catalog" \
  | sha256sum --check | tee "$report/catalog-sha256.txt"

profile_camera() {
  local label="$1" checkout="$2"
  shift 2
  run_log "$label" "${default_allocator[@]}" PYTHONPATH="$checkout" \
    XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda "$py" \
    "$run_root/JAXPolRT/benchmarks/solver_resources.py" --platform cuda \
    --operation both --repeats 7 --report "$report/resources/$label.json" "$@"
}

for variant in baseline JAXPolRT; do
  profile_camera "coupled-cats-$variant-cuda" "$run_root/$variant" \
    --fixture coupled-cats --channel-batch-size 8
  profile_camera "scalar-co-$variant-cuda" "$run_root/$variant" \
    --fixture scalar-camera --co-catalog "$catalog" --size 24 --scalar-polarized-oblique \
    --ray-batch-size 64 --channel-batch-size 8
done
```

标量 CO 报告记录完整相机数据的哈希、每个分量的峰值、中心像素谱和密度体素梯度。GPU 舍入差异可能改变哈希，此时核对数值差异。两组相机测量均采用关闭预分配的配置。

## 可选扩展

通过基本配对验证且显存有余量时，增加一个采用八个斜向输运方向的配对场景，或逐级测量更大的流式网格。逐项保留退出码和日志。遇到 OOM 时记录求解器、网格及分配策略，并停止该序列的继续放大。

```bash
for platform in cpu cuda; do
  profile "$platform" no-prealloc "mueller-8-oblique-$platform" --fixture mueller-cartesian \
    --geometry compare --operation both --size 8 --polar 2 --azimuth 4 \
    --ray-batch-size 64 --linear-solver gmres --krylov-restart 24
done

for solver in gmres bicgstab; do
  profile cuda no-prealloc "mueller-16-axes-cuda-$solver" --fixture mueller-cartesian \
    --geometry streamed --operation gradient --size 16 --cartesian-axes \
    --ray-batch-size 64 --linear-solver "$solver" --krylov-restart 24
done

for side in 16 24 32; do
  profile cuda no-prealloc "rayleigh-$side-axes-cuda-streamed" --fixture rayleigh-cartesian \
    --geometry streamed --operation both --size "$side" --cartesian-axes \
    --ray-batch-size 64 --linear-solver gmres --krylov-restart 24 || break
done
```

非 LTE CO 扩展使用与已归档 CPU 测量相同的 LAMDA 文件。`co` 资源基准测量一维平板的正向与梯度。独立的 `nonlocal_cartesian` 基准检查流式三维场景的前向、JVP 与 VJP。 [固定版本 CO 谱线数据](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp)

```bash
profile cpu default co-slab-cpu --fixture co --co-catalog "$catalog" --operation both
if [[ "${JAXPOLRT_TEST_PREALLOC:-0}" == 1 ]]; then
  profile cuda default co-slab-cuda-default --fixture co --co-catalog "$catalog" --operation both
fi
profile cuda no-prealloc co-slab-cuda-no-prealloc --fixture co --co-catalog "$catalog" --operation both
run_log co-3d-cuda "${safe_allocator[@]}" JAX_PLATFORMS=cuda "$py" \
  -m benchmarks.nonlocal_cartesian --streamed --co-catalog "$catalog" \
  --report "$report/resources/co-3d-cuda.json"
```

后端分配器统计缺失时，可在单个代表性 GPU 任务期间采集板卡总显存用量。此采样包含驱动和同卡其他进程，约每 250 毫秒取样一次，作为进程统计的补充。

```bash
(
  nvidia-smi -i "$gpu_index" --query-gpu=timestamp,memory.used,memory.total \
    --format=csv -lms 250 > "$report/gpu-memory-samples.csv" &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
  profile cuda no-prealloc mueller-12-axes-cuda-sampled --fixture mueller-cartesian \
    --geometry streamed --operation gradient --size 12 --cartesian-axes \
    --ray-batch-size 64 --linear-solver gmres --krylov-restart 24
)
```

## 回传结果

回传 `report/`，其中包括提交 SHA、GPU 型号、驱动、依赖版本、探针和科学报告、各资源报告与退出码。附一份简短摘要，逐项列出科学检查是否通过、首个失败或 OOM 的配置、各配对的正向与梯度热运行中位数、显存峰值、宿主 RSS，以及采用的分配策略。分别标记 CPU 和 CUDA 结果。需要单文件时，在同一会话执行归档命令。

```bash
tar -czf "$run_root/jaxpolrt-cuda-report.tar.gz" -C "$run_root" report
printf '%s\n' "$run_root/jaxpolrt-cuda-report.tar.gz"
```

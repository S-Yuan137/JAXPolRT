# 在 NVIDIA CUDA 上运行

[English](cuda.md) · 简体中文

在有 NVIDIA GPU 的 Linux 机器上，按显卡和驱动支持的版本选择 CUDA 可选依赖。在运行 JAXPolRT 的 Python 环境里安装 `cuda12` 或 `cuda13`。两个选项都使用 JAX 0.12.1。[JAX 显卡与驱动要求](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)

```sh
python -m pip install 'JAXPolRT[cuda12]'
JAX_PLATFORMS=cuda python -c 'import jax; print(jax.devices())'
```

使用 CUDA 13 时将包名改为 `JAXPolRT[cuda13]`。要计算 CATS 裁剪块，请先[获取与安装版本对应的示例](../README.zh-CN.md#获取示例)，再从仓库根目录运行。

```sh
python -m examples.cats_scene
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 JAX_DEFAULT_MATMUL_PRECISION=highest \
  jaxpolrt forward --config examples/cats_forward.toml
```

`JAX_PLATFORMS=cuda` 要求 CUDA 初始化成功。CPU 与 CUDA 共用同一套 TOML 和 Python 接口。连续物理场可以保留在 CUDA 设备上，目录读取、固定相机准备和 NPZ 文件读写在主机完成。正向工作流默认使用 FP64。主回归套件使用 `JAX_DEFAULT_MATMUL_PRECISION=highest`。[TOML 设置与 Python 接口](forward.zh-CN.md)

CUDA 回归另起进程，关闭 x64 并清除全局矩阵精度覆盖，检验 FP32 路径。其余科学对照仍以 FP64 运行。

## 在显卡上验证

在计划使用的显卡机器上检出仓库。`--probe-only` 验证编译后的 FP64 运算确实在 CUDA 设备上执行，并记录设备和 JAX 版本。完整命令运行数值回归、严格科学压力测试以及散射、相机和干涉可见度的独立对照。它沿用 CPU 检查的科学容差，报告保存在 `benchmarks/results/local/cuda/`。[科学对照算例](../benchmarks/README.zh-CN.md)

```sh
python -m pip install -e '.[cuda12,test,prototype]'
python benchmarks/cuda_regression.py --probe-only
python benchmarks/cuda_regression.py
```

独立驱动和手动 GPU 工作流会用源迭代和斜向扫描分别核对全 Stokes Mueller 参考解。可在默认报告旁查看 `mueller-source.json` 和 `mueller-sweep.json`。同一独立参考解还会核验含非零 V 的两种求解设置，`mueller-restricted.json` 限制 GMRES 基的空间范围，`mueller-angular.json` 每格保留九个角度模态。高光深报告 `mueller-thick.json` 将正向、切向和伴随解与稠密矩阵解对照，覆盖单用扩散预条件及搭配四个角度模态的情况。部分诊断刻意用尽迭代预算，可在各项的 `invalidated` 列表中查看求解器拒绝的输出。

GitHub Actions 的 **CUDA numerical regression** 采用手动触发。运行时填写已经配置好的 NVIDIA Linux runner 标签，并选择 CUDA 运行时。GitHub 要求该工作流先出现在默认分支，才能从 Actions 页面触发。实验分支可以直接在显卡机器上检出后运行同一验证脚本。用报告记录各工作负载和导数在指定硬件上的验证情况。[CUDA 工作流](../.github/workflows/cuda-regression.yml)

M23 的分子谱线测试按网格大小分开验证 LTE 相机、单次辐射更新和耦合非局域求解。可先用 32³ 估计显存与运行成本。 [规模、科学精度与硬件开销](../benchmarks/cats_co_scale.zh-CN.md)

## 收集 CPU 和 GPU 配对结果

激活上述环境后，在仓库根目录执行以下命令，即可在 RTX 4090 等大显存设备上测试最新的 `extreme` 提交。小显存设备把 `large` 换成 `laptop`。

```sh
git switch extreme && git pull --ff-only && bash benchmarks/cuda_followup.sh large
```

[脚本](../benchmarks/cuda_followup.sh)把本地 Git 提交导出到临时目录，核验导入的软件包路径与 JAX 版本，再从该目录运行基准。测试中途拉取新代码不会改变本轮结果的版本归属。快照不含本地未提交的修改或未跟踪文件。两个档位都关闭 JAX 显存预分配，下载三个固定版本谱表并校验 SHA-256。

- `laptop` 运行完整回归、含非零 V 的 Mueller 独立对照、六能级 CO、强场 CN 和 12³ 散射梯度配对。8³ Mueller 算例使用八个斜方向，对照显式路径、流式路径与扫描法在 CPU 和 CUDA 上的 Stokes 图像和导数。
- `large` 还在 14³、32 个方向上比较扫描法与流式 GMRES，测量 14³、24³、32³ 网格的三种流式求解器，比较 24³ CO 的完整光谱图像和梯度，并测量 CN 资源消耗。

下表列出 `resources/` 下的 Mueller 对照。两档都会在 8³ 和 12³ 算例中交叉核验 CPU 和 CUDA 结果，并在同一设备上比较不同求解设置。

| 档位 | 场景 | 对照报告 |
| --- | --- | --- |
| 两档 | 8³ 散射核 | 分别把 `core-8-restricted-*` 和 `core-8-camera-*` 与 `core-8-full-*` 对照。 |
| 两档 | 8³ 稠密云，八个方向 | `mueller-8-sweep-*` 与 `rank-8-*` 分别用完整角度基和九个角度模态，重启长度均为 24。 |
| 两档 | 12³ 高光深云，六个轴向，沿 y 的单格光深为 4–8 | `thick-12-isotropic-*` 与 `thick-12-diffusion-*` 比较局部和空间扩散预条件，重启长度均为 8。 |
| `large` | 20³，32 个方向，仅 CUDA | 散射核重复三种设置，报告为 `core-20-{full,restricted,camera}-cuda`。稠密云比较重启长度为 24 的 `dense-20-cuda` 和 `rank-20-cuda`，另用 `short-20-cuda` 测试完整角度基、重启长度为 4 的情况。 |

散射核算例中，`full` 在全网格求解。`restricted` 和 `camera` 的 `mueller_active_cells` 都等于实际参与散射的体素数，只有 `camera` 将 `mueller_camera_only` 设为真。对比后两组可衡量散射区域相同时，仅输出相机结果对显存的影响。外围体素仍参与吸收和发射。

资源测试对图像和梯度一起计时，分别记录编译耗时和五次同步热运行的耗时中位数。Mueller 对照覆盖四幅 Stokes 图和一个标量信号对吸收、散射、热辐射三个全局对数缩放量的导数。仅缩减 GMRES 基仍需保留完整角度解。请同时查看目标显卡的分配器实测峰值和编译器的临时缓冲区估计。

压缩包名带有测试档位和提交 SHA 前 12 位，分享前可自行检查，脚本不会自动上传。查看 `status.tsv` 获取命令退出码，查看 `resources/parity.json` 获取数值对照结果。CUDA 探针失败会停止设备测试。其他任务失败后，独立任务继续执行。测试不完整或失败时，脚本最终返回非零退出码。[详细复测说明](../benchmarks/cuda_handoff.md)

若探针申请锁页主机暂存区失败，应分别检查传输所需的主机内存和设备显存。查看资源报告里的 `allocator_peak_first_observed_at` 和 `allocator_peak_grew_during_execution`。若编译阶段已经达到累计峰值，执行阶段独立峰值仍未知。每秒一次的整卡采样包含其他进程，也可能漏掉短时峰值。单独使用 [solver_resources.py](../benchmarks/solver_resources.py) 时可加 `--arrays /tmp/run.npz`，在计时后保存相应的完整数组，用于核对弱偏振谱分量。

# 在 NVIDIA CUDA 上运行

[English](cuda.md) · 简体中文

在有 NVIDIA GPU 的 Linux 机器上，按显卡和驱动支持的版本选择 CUDA 可选依赖。在运行 JAXPolRT 的 Python 环境里安装 `cuda12` 或 `cuda13`。两个选项都使用 JAX 0.12.1。[JAX 显卡与驱动要求](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)

```sh
python -m pip install -e '.[cuda12]'
python -m examples.cats_scene
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 JAX_DEFAULT_MATMUL_PRECISION=highest \
  jaxpolrt forward --config examples/cats_forward.toml
```

`JAX_PLATFORMS=cuda` 要求 CUDA 初始化成功。CPU 与 CUDA 共用同一套 TOML 和 Python 接口。连续物理场可以保留在 CUDA 设备上，目录读取、固定相机准备和 NPZ 文件读写在主机完成。正向工作流默认使用 FP64。CUDA 回归也设定 `JAX_DEFAULT_MATMUL_PRECISION=highest`，包括其中使用 FP32 的案例。[TOML 设置与 Python 接口](forward.zh-CN.md)

## 在显卡上验证

在计划使用的显卡机器上检出仓库。`--probe-only` 验证编译后的 FP64 运算确实在 CUDA 设备上执行，并记录设备和 JAX 版本。完整命令运行数值回归、严格科学压力测试以及散射、相机和干涉可见度的独立对照。它沿用 CPU 检查的科学容差，报告保存在 `benchmarks/results/local/cuda/`。[科学对照算例](../benchmarks/README.zh-CN.md)

```sh
python -m pip install -e '.[cuda12,test,prototype]'
python benchmarks/cuda_regression.py --probe-only
python benchmarks/cuda_regression.py
```

GitHub Actions 的 **CUDA numerical regression** 采用手动触发。运行时填写已经配置好的 NVIDIA Linux runner 标签，并选择 CUDA 运行时。GitHub 要求该工作流先出现在默认分支，才能从 Actions 页面触发。实验分支可以直接在显卡机器上检出后运行同一验证脚本。用报告记录各工作负载和导数在指定硬件上的验证情况。[CUDA 工作流](../.github/workflows/cuda-regression.yml)

## 收集 CPU 和 GPU 配对结果

在上述 CUDA 测试环境和当前仓库中执行 `bash benchmarks/cuda_followup.sh laptop`。[脚本](../benchmarks/cuda_followup.sh)运行完整回归、Mueller 源迭代独立稠密对照、六能级 CO、强场 CN 和 12³ 散射梯度配对。它通过 HTTPS 下载三个固定版本谱表并校验哈希。将参数换成 `large` 可以追加 24³ CO 相机全图和梯度对照、CN 资源测量，以及 14³、24³、32³ 网格上三种求解器的 32 方向对照。两个档位都关闭 JAX 显存预分配。脚本打印本地压缩包路径，包含 Git 提交和工作树状态、依赖列表、整卡采样、日志与数值报告。分享前可自行检查，脚本不会上传文件。[详细复测说明](../benchmarks/cuda_handoff.md)

若探针申请锁页主机暂存区失败，应分别检查传输所需的主机内存和设备显存。查看资源报告里的 `allocator_peak_first_observed_at` 和 `allocator_peak_grew_during_execution`。若编译阶段已经达到累计峰值，执行阶段独立峰值仍未知。每秒一次的整卡采样包含其他进程，也可能漏掉短时峰值。单独使用 [solver_resources.py](../benchmarks/solver_resources.py) 时可加 `--arrays /tmp/run.npz`，在计时后保存相应的完整数组，用于核对弱偏振谱分量。

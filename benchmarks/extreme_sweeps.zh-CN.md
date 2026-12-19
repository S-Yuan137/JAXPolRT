# 斜向和轴向散射扫描

[English](extreme_sweeps.md) · 简体中文

[斜向测量](results/extreme_sweep_report.json) · [轴向单独测量](results/extreme_axial_report.json) · [传输方程、几何与文献](../docs/scattering_scalability.zh-CN.md#斜向扫描)

## 如何选择几何算法

在均匀、开放边界的笛卡尔网格上，`sweep` 按共同的网格面穿越顺序推进全部体素中心，平移上游场并屏蔽每个出界位置。表格化 Mueller 传输用一次矩阵乘法形成全部方向的源项。`streamed` 限制在用的射线批量，逐个出射方向计算 Mueller 源项，适合内存紧张的情况。两种方法都保留完整的 Mueller 角度辐射场。空间均匀的入射边界现在每个方向只需一份输入 Stokes 样本。

[资源算例](solver_resources.py)使用非均匀云体，峰值相机光深为 2.76–2.88，相机为 10×10 斜视，Mueller 算例采用实 Jones 表。梯度覆盖吸收、散射和热辐射强度的对数尺度。配对双方使用**同一版运行库**、相同的物理输入、角度采样及 $10^{-10}$ 的相对残差门槛，只改变体积传输算法。GMRES 重启长度为 24。24³ 算例两侧均使用源迭代。

| CPU FP64，分块 → 扫描 | 编译 (s) | 预热中位数 (s) | 加速 | XLA 临时内存估计 (MB) | 峰值 RSS (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mueller 8³，8 方向，正向和梯度 | 8.39 → 10.04 | 0.119 → 0.052 | 2.28× | 4.81 → 4.98 | 596 → 637 |
| Mueller 14³，32 方向，正向 | 4.95 → 5.74 | 1.899 → 0.814 | 2.33× | 95.78 → 98.89 | 573 → 605 |
| Mueller 14³，32 方向，正向和梯度 | 6.38 → 9.96 | 5.262 → 1.977 | 2.66× | 99.27 → 102.53 | 724 → 746 |
| Rayleigh 14³，32 方向，正向和梯度 | 6.23 → 9.42 | 3.829 → 2.377 | 1.61× | 6.94 → 7.53 | 605 → 627 |
| Rayleigh 24³，8 方向，正向和梯度 | 5.46 → 6.91 | 14.593 → 7.099 | 2.06× | 9.77 → 24.29 | 761 → 559 |

各独立进程使用 JAX 0.12.1，绑定一个 AMD EPYC 9V74 核心，OpenBLAS 单线程。同机还在运行其他验证。预热后同步计时，8³、14³、24³ 分别采样五、四、三次。扫描法编译较慢，五组的 CPU 临时内存估计均增大。主机 RSS 包含编译。设备速度和显存占用仍待 [CUDA 实测](../docs/cuda.zh-CN.md#收集-cpu-和-gpu-配对结果)。

## 数值核验

五组对照均通过既有分量和导数门槛。每个非零 Stokes 分量按自身峰值归一化的最大差异小于 $1.06\times10^{-14}$，梯度最大差异小于其峰值的 $4.28\times10^{-17}$。计时算例的 V 为零。

[独立稠密参考解](mueller_cartesian.py)产生非零 V，检验完整角度场、相机图像、对比度、JVP 与投影 VJP。峰值光深 2.27 时，角度场和相机各分量的最大相对误差分别低于 $4.20\times10^{-9}$ 和 $2.78\times10^{-10}$。相机 JVP 最大误差低于 $9.06\times10^{-10}$，投影 VJP 最大误差低于 $4.97\times10^{-10}$。角度求积守恒缺陷为 0.00346，独立计算得到的缺陷与其相差不到 $5.56\times10^{-16}$。仍需单独验证角度加密收敛。

[Rayleigh 回归](../tests/test_scattering.py)在体素边长不等的 3×4×2 网格上将 30 个方向与逐条追踪的射线对照，覆盖同时穿越多个网格面、空间变化的边界样本及真空体素的加性扰动。[双频段教程](../docs/tutorials/tabulated-mueller.zh-CN.md#4-refine-the-angles-and-compare-a-physical-model)的 16 方向漫射图差异小于强度峰值的 $5.22\times10^{-17}$。

## 轴向半格复用

沿坐标轴时，对同一均匀半格连续做两次传输即可推进一格。[单独对照](results/extreme_axial_report.json)仅在 `8476c22` 基础上改变该递推。六方向、预热后九次采样时，12³ Rayleigh 梯度耗时 14.93 → 11.51 ms，Mueller 为 32.37 → 26.25 ms。24³ Rayleigh 为 116.43 → 106.80 ms。24³ Mueller 两次分进程对照均变慢，第一组为 419 → 467 ms。在同一进程交替运行两个已编译版本时为 459 → 426 ms。该规模的速度变化尚无定论。

## 复现

在已安装测试和原型依赖的仓库目录运行下列命令，保存两种几何和独立参考结果。其他各行按表调整模型、操作、网格及采样次数。八方向使用 `--polar 2 --azimuth 4`，24³ 另需 `--linear-solver source_iteration`。用 `solver_resources._compare_cartesian` 对照两份 JSON 中相同操作的结果。

```sh
export OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=0
for mode in streamed sweep; do
  python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry "$mode" \
    --size 14 --polar 4 --azimuth 8 --operation both --repeats 4 --ray-batch-size 64 \
    --report "/tmp/mueller-$mode.json"
done
python -m benchmarks.mueller_cartesian --oblique-sweep --report /tmp/mueller-dense-sweep.json
```

# 光学厚云体与局部散射云体中的 Mueller 传输

[English](extreme_mueller.md) · 简体中文 · [实测数据和源码哈希](results/extreme_mueller_report.json) · [公式与参考文献](../docs/scattering_scalability.zh-CN.md#mueller-求解参数)

使用 JAX 0.12.1、CPU FP64，共享 AMD EPYC 9V74 主机。每个进程绑定一个核心，OpenBLAS 单线程。热运行逐次同步。编译耗时不含跟踪和降级，报告分别记录各阶段。编译器临时内存估计与进程峰值 RSS 的统计范围不同，后者包含编译。CUDA 目标导出在 CPU 上完成，硬件耗时和显存待测。

## 高光深

[独立测试](mueller_thick.py)使用非均匀 4³ 立方体，体素宽度为 1，单格光深 8–24，反照率 0.999860–0.999939，边界带偏振。合成退偏相矩阵仅有 $P_{11}=1+0.45\mu$ 非零。六个有正负号的轴向方向能精确积分它的角归一化。用 NumPy 独立累加光线贡献，构造 384×384 稠密强度矩阵，求正向、固定消光下的切向和转置解。逐光线边界 VJP 除以透射率可恢复伴随解。本例的 QUV 全来自边界透射。此处检验固定分辨率下的离散方程，空间收敛性及真实云体适用性需要另行判断。

| 已收敛的运行 | 重启长度 | maxiter | 编译 (s) | 热运行中位数 (ms) | XLA 临时内存 (kB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 对角预条件 GMRES | 24 | 48 | 6.57 | 87.30 | 488 |
| 各向同性预条件 GMRES | 24 | 48 | 6.31 | 2.70 | 464 |
| 各向同性预条件 GMRES | 4 | 48 | 7.14 | 3.79 | 208 |
| 加速源迭代 | 24 | 512 | 5.43 | 45.24 | 132 |

每次计算包含角度场、JVP 和 VJP。在相同重启长度、预算和 $10^{-12}$ 求解容差下，五次热运行中位数显示 GMRES 提速 **32.3 倍**。局域校正后独立重算的正向、切向和伴随相对残差分别为 $4.88\times10^{-13}$、$2.45\times10^{-12}$ 和 $2.47\times10^{-12}$。独立切向右端使用稠密参考场，残差中会体现正向误差的传播。三者均须小于 $10^{-10}$。开发时曾使用 $10^{-11}$ 的求解容差，对角预条件的切向残差超过此门槛。该审计随后对两种求解器统一收紧容差。

只给一轮 24 步时，对角预条件的残差为 0.0224，解和导数全部失效，局域校正在一轮内通过。给 1,152 次扫描时，普通源迭代残差为 0.0528，解无效。加速源迭代得到有效正向和伴随解，但拒绝了 JVP。扫描预算增至 12,288 后全部通过。这些数字是预算上限。名称含 `accurate_or_rejected` 的诊断允许准确通过或明确拒绝，请查看各次运行的 `invalidated` 列表。

[单位辐射浴测试](../tests/test_thick_scattering.py)发现原有求解器会出现假收敛。单个纯散射体素从中心到边界的光深为 40 时，原对角求解器报告残差为零，强度却仅为 0.0375，解析解应为 1。新增精度保护会拒绝无法分辨局域逃逸的解，遇到这种情况应细化空间网格。

## 减少基向量存储

[配对测试](solver_resources.py)把散射限制在归一化网格坐标中的中心球体，所有体素仍发射和吸收。每对测试使用相同物理系数、斜向扫描、10×10 相机、重启长度 24 的对角预条件 GMRES 和 $10^{-10}$ 容差。梯度针对吸收、散射和热辐射强度的对数缩放。

| 完整 → 缩减 | 编译 (s) | 热运行中位数 (s) | XLA 临时内存 (MB) | 峰值 RSS (MB) |
| --- | ---: | ---: | ---: | ---: |
| 8³，8 方向，正向和梯度 | 7.96 → 10.97 | 0.031 → 0.028 | 4.98 → 2.76 | 609 → 682 |
| 20³，32 方向，正向 | 4.32 → 5.98 | 2.036 → 2.033 | 287.4 → 149.0 | 799 → 696 |
| 20³，32 方向，正向和梯度 | 7.74 → 7.62 | 5.897 → 5.449 | 297.7 → 159.3 | 942 → 859 |

每项单独启动进程，8³ 和 20³ 分别热运行五次和三次。小网格的实测 RSS 反而增大。较大网格的 8,000 个体素中有 912 个散射，基向量由 196.61 降至 22.41 MB。全域传输及恢复角度场仍需要内存。在 20³ 上，IQUV 最大差值相对 I 峰值不超过 $1.62\times10^{-12}$，梯度相对峰值差为 $1.15\times10^{-12}$。这些计时场景的 V 为零。

[另一组偏振检验](mueller_cartesian.py)采用两颗恒星，八个体素中四个有散射，独立求解稠密方程。相机峰值光深 1.58，V 峰值 0.00400。两项优化同时启用时，角度场、相机和相机 JVP 各分量最大相对误差依次不超过 $9.40\times10^{-9}$、$7.36\times10^{-10}$ 和 $3.33\times10^{-9}$，投影 VJP 误差小于 $5.66\times10^{-11}$。角度求积缺陷为 0.00346。[真空微扰测试](../tests/test_scattering_integrity.py)还用单侧有限差分验证了对未选中体素新增散射的响应。

## 复现

在检出的仓库中安装 test 和 prototype 依赖。小网格使用 `--size 8 --polar 2 --azimuth 4 --operation gradient --repeats 5`。[CUDA 操作说明](../docs/cuda.zh-CN.md#收集-cpu-和-gpu-配对结果)

```sh
export OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=0
python benchmarks/mueller_thick.py --strict --report /tmp/mueller-thick.json
python -m benchmarks.mueller_cartesian --restricted --oblique-sweep --report /tmp/mueller-restricted.json
for mode in full restricted; do
  python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry sweep \
    --size 20 --polar 4 --azimuth 8 --scattering-core "$mode" --operation both --repeats 3 \
    --report "/tmp/core-$mode.json"
done
```

## 稠密角度场与空间加速

[本轮实测与源码哈希](results/extreme_dense_report.json) · [推导与参考文献](../docs/scattering_scalability.zh-CN.md#稠密角度场和高光深) · [命令行示例](../docs/tutorials/tabulated-mueller.zh-CN.md#7-保留完整角度场并缩小-gmres-迭代基)

每行数据来自独立的 CPU 进程。20³ 同步热运行 3 次，其余 5 次，取中位数。其他核心同时在跑测试。MB 按十进制计。GMRES 最多运行 32 个重启周期，相对残差上限为 $10^{-10}$。含梯度的运行计算 10×10 斜视相机图像，再对吸收、散射和热辐射强度三个全局对数缩放参数求 Stokes 加权均值的梯度。计时包括编译后程序内部的求解器准备工作。XLA 估计临时缓冲区大小，进程峰值 RSS 实测包含编译和 JAX 运行库。

| 算例 | 编译 (s) | 热运行中位数 (s) | XLA 临时内存 (MB) | 峰值 RSS (MB) |
| --- | ---: | ---: | ---: | ---: |
| 20³ 正向，完整基，重启长度 24 | 5.51 | 2.823 | 287.4 | 806 |
| 20³ 正向，秩 9，重启长度 24 | 7.14 | 4.584 | 105.8 | 636 |
| 20³ 含梯度，完整基，重启长度 24 | 11.08 | 9.768 | 297.7 | 953 |
| 20³ 含梯度，秩 9，重启长度 24 | 12.80 | 13.136 | 116.1 | 830 |
| 20³ 含梯度，完整基，重启长度 4 | 13.21 | 9.854 | 133.8 | 755 |
| 16³ 高光深正向，局域预条件，重启长度 8 | 7.22 | 0.513 | 13.11 | 523 |
| 16³ 高光深正向，扩散预条件，重启长度 8 | 7.09 | 0.105 | 12.98 | 522 |
| 16³ 高光深含梯度，局域预条件，重启长度 8 | 12.40 | 0.939 | 15.25 | 654 |
| 16³ 高光深含梯度，扩散预条件，重启长度 8 | 11.86 | 0.272 | 14.92 | 658 |

**稠密云体。** 全部 8,000 个体素参与散射，32 个方向，相机峰值光深 2.79。重启长度 24 时，将每个体素的 128 个方向和 Stokes 分量投影到 9 个模式，FP64 Arnoldi 基从 196.61 MB 降到 13.82 MB。仍需保存完整场、残差和其他工作数组。含梯度的热运行慢了 34%，本例单独缩短重启长度的进程 RSS 最低。8³、8 个方向时，秩 9 反而将 RSS 从 611 MB 提高到 657 MB。20³ 的两种节省内存方案与参考梯度的最大差异均低于梯度峰值的 $2.3\times10^{-11}$。本计时场景完整解的 V 为零。

**高光深。** 另一个合成云体沿 $y$ 方向的单格光深为 4–8，反照率为 0.99986–0.99994，采用六个带正负号的轴向方向。直角散射时两个 Jones 振幅的模和相位均有差别，入射场有偏振，相机测得非零 V。16³ 时相机峰值光深为 129.2。空间预条件器使正向和含梯度的热运行分别加速 4.88 和 3.45 倍。逐个分量比较，最大图像差值均小于各自峰值的 $5.63\times10^{-10}$，最大梯度差值不超过梯度峰值的 $3.72\times10^{-9}$。12³ 时局域和扩散预条件的含梯度耗时分别为 0.224 和 0.102 秒。扩散预条件再加秩 9 或 16 后分别耗时 0.141 和 0.161 秒。秩 9 时弱 V 的差值为 V 峰值的 $5.64\times10^{-9}$，相当于 I 峰值的 $7.72\times10^{-12}$，满足原有的逐分量联合容差 $5\times10^{-9}\max|S|+5\times10^{-12}\max|I|$，其中 $S$ 为各 Stokes 分量。

**独立验证。** 另用 8 个体素和两颗恒星做[独立稠密对照](mueller_cartesian.py)，秩 9 时相机 V 峰值 0.00557。完整辐射场、相机、相机 JVP 的逐分量相对误差分别不超过 $2.55\times10^{-9}$、$9.91\times10^{-11}$ 和 $2.41\times10^{-10}$。五个投影 VJP 误差均小于 $1.73\times10^{-10}$。角度求积守恒偏差为 0.00346。4³ [高光深独立参考](mueller_thick.py)中，扩散预条件搭配重启长度 4 或角度秩 4，独立计算的正向、切向和伴随残差均低于 $3.47\times10^{-12}$。预算不足时仍拒绝输出，包括只做 1 个周期的对角预条件 GMRES、48 个周期的普通源迭代，以及 48 个周期的局域加速源迭代的切向解。这些对照检验固定分辨率的离散方程，空间和角度收敛需要另行验证。

### 复现稠密云和高光深运行

在安装了基准依赖的仓库中运行。小型稠密例用 `--size 8 --polar 2 --azimuth 4 --repeats 5`。小型高光深例将尺寸改为 12。给扩散预条件命令增加 `--mueller-angular-rank 9` 或 `16` 可复现组合设置。

```sh
export OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=0
python -m benchmarks.mueller_cartesian --oblique-sweep --angular-rank 9 --report /tmp/angular.json
python benchmarks/mueller_thick.py --strict --report /tmp/thick.json

measure() {
  label=$1
  shift
  python benchmarks/solver_resources.py --fixture mueller-cartesian \
    --report "/tmp/$label.json" "$@"
}
for op in forward gradient; do
  measure dense-$op --geometry sweep --size 20 --polar 4 --azimuth 8 --operation "$op" --repeats 3
  measure rank-$op --geometry sweep --size 20 --polar 4 --azimuth 8 --operation "$op" --repeats 3 \
    --mueller-angular-rank 9
  for pre in isotropic diffusion; do
    measure thick-$op-$pre --geometry streamed --cartesian-axes --thick-cloud --size 16 \
      --operation "$op" --repeats 5 --krylov-restart 8 --mueller-preconditioner "$pre"
  done
done
measure short-gradient --geometry sweep --size 20 --polar 4 --azimuth 8 --operation gradient \
  --repeats 3 --krylov-restart 4
```

## 单视角稀疏相机

[CPU 实测、完整对照与源码哈希](results/extreme_mueller_camera_report.json) · [方程和适用条件](../docs/scattering_scalability.zh-CN.md#局部散射与单相机求解) · [教程](../docs/tutorials/tabulated-mueller.zh-CN.md#8-为局部散射云体生成单视角图像)

三种模式使用相同的有限光深散射核，外围体素保留发射和吸收。`full` 在完整网格上求解，`restricted` 仅缩减 Arnoldi 基，`camera` 还从常驻角度场中消去零散射体素。均用 FP64 GMRES，重启长度 24，最多 32 个周期，容差 $10^{-10}$。20³ 算例有 912 个散射体素、32 个方向，相机峰值光深 1.90。单个角度迭代向量从 8.192 MB 降到 0.934 MB，24 个向量组成的基从 196.61 MB 降到 22.41 MB。8³ 算例使用八个方向。计时包含 10×10 斜向 Stokes 相机。梯度针对吸收、散射和热辐射强度的全局对数缩放量。

| 网格 | 运算 | 模式 | 编译 (s) | 热运行中位数 (s) | XLA 临时内存 (MB) | 峰值 RSS (MB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 8³ | `gradient` | `full` | 11.19 | 0.0342 | 4.98 | 629.2 |
| 8³ | `gradient` | `restricted` | 14.63 | 0.0391 | 2.76 | 694.9 |
| 8³ | `gradient` | `camera` | 12.02 | 0.0368 | 1.11 | 747.2 |
| 20³ | `forward` | `full` | 4.38 | 2.7962 | 287.43 | 797.6 |
| 20³ | `forward` | `restricted` | 6.85 | 2.3429 | 149.05 | 695.1 |
| 20³ | `forward` | `camera` | 5.13 | 2.6707 | 31.83 | 583.7 |
| 20³ | `gradient` | `full` | 10.96 | 7.7901 | 297.67 | 946.5 |
| 20³ | `gradient` | `restricted` | 12.53 | 7.1971 | 159.29 | 839.5 |
| 20³ | `gradient` | `camera` | 10.05 | 9.9861 | 35.78 | 778.9 |

每行在共享主机上用独立进程绑定单个 CPU 核心，其他核心同时执行测试。20³ 同步热运行 3 次，8³ 运行 5 次。和 `restricted` 相比，20³ 上 `camera` 的含梯度临时内存估计降低 77.5%，重复传播使耗时增加 39%。8³ 上进程峰值 RSS 反而上升。RSS 包含 JAX 编译开销。显存和 GPU 耗时须在硬件上另测。

20³ 相机最大差异不超过 I 峰值的 $1.62\times10^{-12}$，梯度最大差异小于梯度峰值的 $1.15\times10^{-12}$。计时场景的 V 为零。另用[独立双星参考](mueller_cartesian.py)验证非零 V，峰值为 0.00400。显式路径和斜向扫描均与逐体素射线求交、稠密解对照。将一个零散射体素的散射系数作加性扰动，使用步长 0.002 m⁻¹ 的四阶单侧差分核对整幅相机响应。四条相机射线中三条不穿过此体素，这三条射线的逐 Stokes 分量 JVP 相对误差均低于 $6.48\times10^{-10}$。[十方向回归](../tests/test_scattering_integrity.py)覆盖最后一个不满的方向块、真空、容量富余、容量不足及迭代预算耗尽。

从仓库根目录运行以下命令。复现小型资源算例时用 `--size 8 --polar 2 --azimuth 4 --operation gradient --repeats 5`。

```sh
export OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=0
python -m benchmarks.mueller_cartesian --restricted --camera-only --oblique-sweep \
  --report /tmp/mueller-camera.json
python -m benchmarks.mueller_cartesian --restricted --camera-only \
  --report /tmp/mueller-camera-explicit.json
for mode in full restricted camera; do
  for op in forward gradient; do
    python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry sweep \
      --size 20 --polar 4 --azimuth 8 --operation "$op" --repeats 3 \
      --scattering-core "$mode" --report "/tmp/mueller-core-$mode-$op.json"
  done
done
```

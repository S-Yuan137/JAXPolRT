# Extreme 分支的基准范围

[English](extreme.md) · 简体中文

[斜向和轴向散射扫描](extreme_sweeps.zh-CN.md)

相对 `4d04013` 的新对照包括[源迭代](#源迭代)与[显式路径求导](extreme_paths.zh-CN.md)。

本页按开发先后记录各次测量。相对 `d35a163` 的结果见[散射求解工作内存](#散射求解工作内存)、[谱道分块和多能级激发](#谱道分块和多能级激发)与[强场 CN](extreme_resolved.zh-CN.md)。

对照基线为 `v0.1.1`，提交 `48d12ce`。比较时固定物理输入、精度、角度与谱道规则、求解容差和导数扰动。分别计量几何准备、编译、同步预热后运行时间、主机峰值 RSS 和 GPU 分配器峰值。用独立进程测量峰值 RSS，以 `jaxpolrt/` 的 Python 源码物理行数衡量运行时代码量。

| CPU FP64 算例 | 结果与范围 |
| --- | --- |
| $24^3$ 云体、24 个方向的显式路径表 | 主机准备从逐条追踪的 1.47 秒降至模板平移的 0.215 秒，生成几何时的进程峰值 RSS 从 682 MB 降至 345 MB。两种方法都生成同样大小的 191 MB 路径表，与独立追踪的标量传输强度相差 $2.22\times10^{-16}$。 |
| 各向异性 $24^3$ 云体、24 个方向、每块 64 条射线的分块几何 | 显式路径数组占 250,822,656 字节，模板加一个路径块占 101,952 字节，约少 **2,460 倍**。几何测量的进程峰值 RSS 从约 983 MB 降至 253 MB。抽样有效索引完全一致，最大路径长度差为最长体素边长的 $4.03\times10^{-15}$。这些内存数据覆盖几何准备和单个在用的路径块。 |
| 完整有限光深 $2\times2\times3$ CO 模型、16 个方向、81 个谱道 | 对照独立 SciPy 解，光谱峰值归一化误差为 $4.82\times10^{-11}$，最大 JVP 误差为 $2.68\times10^{-9}$，投影 VJP 误差为 $1.19\times10^{-9}$。两条线的峰值光深分别为 6.06 和 14.80。显式和分块路径均通过原有五项科学检查。 |
| 完整取向颗粒散射 $16^3$ 云体、六轴规则、点源与斜视相机 | 同一 CPU FP64 算例预热后执行中位数从 5.76 秒降至 0.573 秒，约 **10.1 倍**加速。相机 IQUV 各分量峰值归一化差异均小于 $9.25\times10^{-16}$。编译器估算临时内存均约 25.4 MB，实测进程峰值 RSS 从 682 MB 升至 799 MB。 |
| 完整有限光深 $10^3$ CO 云、8 个斜方向、41 个谱道 | 单核 CPU 的热运行中位数由 2.75 秒降至 1.37 秒，两边均收敛于 32 次迭代。光谱峰值归一化差异为 $1.33\times10^{-15}$。编译器临时内存从 1.67 MB 降到 1.43 MB，进程峰值 RSS 从 443 MB 升到 507 MB。初版分块扫描较基线慢，后续跳过每条射线都处于填充状态的扫描步。 |

```sh
mkdir -p benchmarks/results/local/extreme
python benchmarks/scattering_storage.py --side 24 --block 2048 --reference-geometry \
  --report benchmarks/results/local/extreme/host_reference.json
python benchmarks/scattering_storage.py --side 24 --block 2048 \
  --report benchmarks/results/local/extreme/host_extreme.json
python -m benchmarks.nonlocal_cartesian --streamed --co-catalog /path/to/molecule_co.inp \
  --report benchmarks/results/local/extreme/nonlocal.json
python -m benchmarks.aligned_cloud_scaling --size 16 --cartesian-axes \
  --report benchmarks/results/local/extreme/aligned.json
```

对照取向颗粒时，在独立检出目录使用 `v0.1.1` 的软件包运行同一驱动。加 `--gradient` 可测量求值加导数。CO 基准使用[固定版本谱表](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp)。[CUDA 验证](../docs/cuda.zh-CN.md)

[测量归档](results/extreme_initial_report.json)

## 有界散射路径和分谱块

以下均用 JAX 0.12.1 在 CPU FP64 下计算，物理输入、求积和容差固定。散射对照使用相同角度规则和斜视相机。分别记录编译器估算的临时缓冲、实测进程峰值 RSS 和 GPU 分配器峰值。

| 完整算例 | 热运行中位数 | 编译器临时缓冲估算 | 进程峰值 RSS |
| --- | --- | --- | --- |
| Rayleigh $12^3$，六个有符号轴向，求值加梯度 | 41.94 → 18.07 ms | 29.87 → 5.79 MB | 542 → 624 MB |
| Mueller $12^3$，六个有符号轴向，求值加梯度 | 85.42 → 45.30 ms | 32.80 → 21.15 MB | 594 → 691 MB |
| Mueller $12^3$，分块，重启长度 24 改为 8，求值加梯度 | 本次成对运行 94.25 → 31.33 ms | 21.15 → 10.52 MB | 见各阶段归档 |
| 非 LTE CO $12^3$，8 个方向和 181 个通道，体积求解及相机 | 11.38 → 10.92 s | 6.64 → 2.45 MB | 529 → 549 MB |
| 标量恒星传播 $20\times18\times16$，三个光源，求值加梯度 | 5.60 → 19.47 ms | 8.71 → 0.407 MB | 276 → 290 MB |

两组轴向散射的 Stokes 最大差异相对于 I 峰值低于 $2.8\times10^{-16}$，投影梯度通过对照。CO 分谱块在相同采样下与整谱计算的谱峰相对误差低于 $1.3\times10^{-15}$。独立有限光深 CO 算例通过光谱、JVP 和 VJP 判据。斜向小网格和较小的点源几何用显式表复用更快。FP64 配置按路径表规模选择，也可以强制指定几何模式。 [照明内存控制](../docs/forward.zh-CN.md#illumination-memory-controls)

```sh
python benchmarks/solver_resources.py --fixture rayleigh-cartesian --geometry compare \
  --operation both --size 12 --cartesian-axes --report benchmarks/results/local/volume-rayleigh.json
python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry streamed \
  --operation gradient --size 12 --cartesian-axes --krylov-restart 8 \
  --report benchmarks/results/local/volume-mueller-restart8.json
```

在 NVIDIA 主机上加 `--platform cuda` 可运行同样算例并读取分配器峰值。Rayleigh 和 Mueller 的轴向与斜向正向、反向共 8 条 CUDA 目标导出已在 CPU 主机核验。 [资源归档](results/extreme_volume_report.json) · [CUDA 实机验证](../docs/cuda.zh-CN.md)

## 短递推散射、星源辐射矩和轴向 CO

以下每组对照在单个 AMD EPYC 9V74 CPU 核上运行，使用 JAX 0.12.1、FP64。散射云体使用六个有符号轴向、10×10 斜视相机，峰值相机光深为 2.83。配对比较固定几何、物理输入、精度和求解容差。

| 算例 | 热运行中位数 | 编译器临时缓冲估算 | 进程峰值 RSS |
| --- | --- | --- | --- |
| Mueller $16^3$，求值加梯度，GMRES 重启 24 改用 BiCGSTAB | 246.50 → 50.25 ms | 50.14 → 13.17 MB | 730 → 637 MB |
| Mueller $16^3$，求值加梯度，GMRES 重启 8 改用 BiCGSTAB | 82.06 → 50.25 ms | 24.97 → 13.17 MB | 719 → 637 MB |
| Rayleigh $16^3$，求值加梯度，GMRES 重启 24 改用 BiCGSTAB | 43.90 → 28.37 ms | 13.98 → 4.73 MB | 661 → 609 MB |
| 直接 Rayleigh 星源辐射矩及消光梯度，$20\times18\times16$，24 个星源 | 180.74 → 161.10 ms | 21.11 → 0.88 MB | 325 → 310 MB |
| CO $10^3$，六个有符号轴向和 181 个谱道，体积求解与相机 | 3.54 → 1.18 s | 1.43 → 1.45 MB | 508 → 534 MB |
| CO $4^3$，相同方向与谱道，对六个物理参数求值加梯度 | 1.199 → 0.308 s | 2.37 → 0.39 MB | 988 → 960 MB |

散射 Stokes 最大差异相对于 I 峰值为 $1.73\times10^{-11}$，投影梯度最大相对差异为 $3.45\times10^{-12}$。默认仍为 GMRES。独立逐体素交长和相干矩参考对星源、相机、JVP 和 VJP 的核对误差均低于 $4.7\times10^{-16}$。$10^3$ CO 算例的两种实现均在 34 次迭代后收敛，两条线的峰值光深为 6.65 和 17.64。另一个 $2\times2\times3$ CO 算例相对独立 SciPy 解的光谱、JVP 和 VJP 最大差异分别为 $3.58\times10^{-11}$、$2.66\times10^{-9}$ 和 $1.64\times10^{-9}$。

评估过斜向反向递推。两组散射算例的正向均加速，伴随耗时和峰值 RSS 均上升，因此保留现有算法。归档包括两项测量。新的笛卡尔短递推和轴向 CO 已核验 CUDA 目标导出。CUDA 执行和显存峰值需要在 NVIDIA 主机上测量。 [资源归档](results/extreme_throughput_report.json)

```sh
python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry streamed \
  --operation gradient --size 16 --cartesian-axes --linear-solver bicgstab \
  --report benchmarks/results/local/mueller-bicgstab.json
python -m benchmarks.nonlocal_cartesian --streamed --cartesian-axes \
  --co-catalog /path/to/molecule_co.inp --report benchmarks/results/local/co-signed-axes.json
```

对照 GMRES 时，将第一条命令换为 `--linear-solver gmres`，使用 `--krylov-restart 24` 或 `8`。第二条命令运行独立 $2\times2\times3$ 验证，计时算例设置见归档。

## 相机传播复用

Zeeman 与尘埃耦合相机在每个谱道和射线块内共享矩阵平方的步数，反向传播逐层重算矩阵响应。标量 CO 相机共用高斯光深，分别传播绝对强度和直接对比度。入射光偏振时，也分别传播透射率及其相对于入射的变化量。

| CPU FP64 算例 | 热运行中位数 | 编译器临时缓冲估算 |
| --- | --- | --- |
| CATS 耦合 Zeeman 与尘埃，33 个谱道，正向加梯度 | 6.28 → 2.01 s | 27.10 → 5.29 MB |
| CO 24³ 斜视，双 181 道窗口，偏振入射，正向加体素梯度 | 5.84 → 1.55 s | 88.95 → 34.99 MB |
| CO 32³ 轴向，双 181 道窗口，黑体入射，正向加体素梯度 | 2.17 → 1.31 s | 162.71 → 76.52 MB |

耦合相机的绝对与对比度 Stokes 数组逐元素一致。标量 CO 的 Stokes 和体素梯度差异相对于各自峰值分别不超过 4.67e-16 和 5.82e-15。CATS 的峰值光深为 7.43，独立有序传输对照的六项检查均通过，包含弱对比度与方向导数。标量解析对照覆盖规定的粒子数反转、真空体素的加性扰动和偏振入射。光深为 40 的标量 LTE 算例保留了极弱对比度导数，切线和伴随与 80 位参考解的相对误差均约 7e-15。两条新路径均通过 CUDA 目标正向与反向导出。NVIDIA 实机耗时与分配器峰值待测。 [资源归档](results/extreme_camera_report.json) · [GPU 接手指南](cuda_handoff.md)

对有 32 个斜向积分方向的 14³ 分块 Mueller 云，已有 BiCGSTAB 选项将编译器临时缓冲减半。试验中的 Mueller 伴随替代方案在不同网格大小上没有同时获得稳定的速度和内存收益。 [资源归档](results/extreme_camera_report.json)

## 弱场 CN 相机

反常 Zeeman 传输沿用原有弱场判据，即磁分裂与多普勒宽度之比的平方小于 `1e-5`。当一个传输块中的所有体素和谱线均满足判据时，JAX 条件分支跳过显式位移的 Voigt 分量。混合场块仍逐采样点选择表达式。该优化依赖 JAX 保留标量条件分支。对独立判据应用 `jax.vmap` 时，两个分支都可能执行。

CPU FP64 计时使用 16 条 CATS 射线，每条 16 个体素，覆盖两条重叠 CN 线的 258 个谱道。高密度 CN 算例将基础 CATS 密度乘以 100、磁场乘以 10，以保持阿尔芬速度。额外指定 `--cats-field-scale 0.1` 后，磁场回到基础值，整个块处于弱场范围。使用高密度算例的默认磁场时，80.1% 的体素与谱线组合满足判据。两组算例的密度、速度和频率网格相同。

| CPU 算例 | 热运行中位数 | 编译器临时缓冲估算 | 进程峰值 RSS |
| --- | --- | --- | --- |
| 全弱场，正向 | 0.351 → 0.096 s | 220.36 → 220.36 MB | 595 → 442 MB |
| 全弱场，求值加梯度 | 0.575 → 0.200 s | 283.57 → 279.30 MB | 843 → 750 MB |
| 混合场，正向 | 0.341 → 0.345 s | 220.36 → 220.36 MB | 607 → 612 MB |
| 混合场，求值加梯度 | 0.513 → 0.560 s | 283.57 → 279.30 MB | 887 → 905 MB |

对调测量顺序后，混合场求值加梯度为 0.473 → 0.452 s，峰值 RSS 为 883 → 898 MB。进程峰值 RSS 包含 JAX 与编译。两组磁场下，新旧 Stokes 数组逐元素一致，梯度误差处于舍入量级。峰值光深为 6.34 时，四个 Stokes 分量与独立 SciPy 传输的差异均低于各自参考对比度峰值的 `1.60e-10`。每组均通过八项 CN 检查，其中包括单独的零场导数验证。 [资源与科学验证归档](results/extreme_cn_report.json)

```sh
python benchmarks/anomalous_cn.py --gas /path/to/cn.dat --zeeman /path/to/cn_zeeman.dat \
  --cats-field-scale 0.1 --output-dir benchmarks/results/local/cn-all-weak --no-plot
```

用 `--cats-field-scale 1.0` 和独立的输出目录复现混合场验证。测量资源时，分别在优化前后用独立 CPU 进程编译结构化相机和 `1e16 * mean(I - 0.8*Q + 0.6*U - 0.4*V)` 的梯度，两种运行均返回完整谱线数组。输入哈希、编译时间、热运行样本和替代方案见归档。试验中的逐分量重算将混合场梯度的临时缓冲估算从 283.57 MB 降到 149.19 MB，耗时由 0.461 s 升到 0.798 s。 [资源与科学验证归档](results/extreme_cn_report.json)

## Voigt 内存与导数验证

相对 `ba79138`，线心与远翼多项式改用四组较短的 Horner 递推。近似阶数和切换判据相同。这组算例的纯正向耗时有所增加，本次取舍优先降低临时存储并加快混合场的梯度计算。[多项式和导数公式](../docs/references/README.zh-CN.md#线型及其导数) · [CN 物理与谱表](../docs/references/zeeman.zh-CN.md)

两轮测量对调版本执行顺序，每个版本和操作使用独立进程，取七次同步热运行的中位数。每对数值均按旧版 → 优化版排列。进程峰值 RSS 包含 Python 运行时和编译。编译器估算的临时缓冲在纯正向时从 220.36 降至 30.13 MB，求值加梯度时从 279.30 降至 160.94 MB。测量使用 CPU FP64 和 JAX 0.12.1。[原始计时、编译耗时及验证](results/extreme_voigt_report.json)

| CN 算例 | 首轮（ms） | 对调顺序复测（ms） | 峰值 RSS，首轮 / 复测（MB） |
| --- | ---: | ---: | --- |
| 全弱场，正向 | 108.1 → 127.5 | 95.8 → 136.5 | 441 → 408 / 444 → 408 |
| 全弱场，求值加梯度 | 210.5 → 212.5 | 198.3 → 211.5 | 768 → 776 / 769 → 763 |
| 混合场，正向 | 342.5 → 362.2 | 339.9 → 378.6 | 616 → 410 / 615 → 410 |
| 混合场，求值加梯度 | 448.1 → 358.9 | 455.5 → 345.3 | 909 → 793 / 913 → 793 |

比较版本时，固定基准脚本，分别加载两个版本的 `jaxpolrt` 包。资源测试返回完整光谱和 Stokes 分量的带符号线性组合。独立验证使用带频率权重的二次型，并以两次物理扰动后的 SciPy 积分计算方向导数。两者采用同一组八个物理参数。

```sh
python benchmarks/solver_resources.py --fixture cn-cats --operation both --repeats 7 \
  --cn-gas /path/to/cn.dat --cn-zeeman /path/to/cn_zeeman.dat \
  --cats-field-scale 1 --report benchmarks/results/local/cn-mixed-resources.json
python benchmarks/anomalous_cn.py --gas /path/to/cn.dat --zeeman /path/to/cn_zeeman.dat \
  --cats-field-scale 1 --no-plot --output-dir benchmarks/results/local/cn-mixed
```

磁场倍率 `0.1`（全弱场）与 `0`（零场）应使用各自的输出路径。密度固定为基础值的 100 倍，三种磁场依次是 CATS 基础磁场的 10、1 和 0 倍。各组峰值光深约 6.34，均通过九项检查。CATS 方向导数最大相对误差约 1.06e-9，零场时两种积分得到的 Stokes V 光谱均严格为零。严格科学压力测试还在 171 个复自变量上用圆周积分独立检验线型导数。[压力测试](scientific_stress.py) · [验证记录](results/extreme_voigt_report.json)

## CN 线型分组

下面两组比较以 `1461e7a` 为基线。每项操作使用独立进程，固定在 AMD EPYC 9V74 的一个 CPU 核心上，采用 JAX 0.12.1 和 FP64。表中列出负载较低时的最后一轮复测。归档保留所有轮次，包括早先受共享 CPU 配额影响的计时。耗时取同步热运行中位数。临时缓冲由编译器估算。实测进程峰值 RSS 包含编译器与运行时。加速器吞吐量及显存占用待实测。

[相机](../jaxpolrt/anomalous.py)按原弱场判据给体素与谱线组合分组。同一组内若样本都走同一条分支，就只计算该分支，反向传播时按块重算。[Voigt 递推与解析切线](../docs/references/README.zh-CN.md#线型及其导数)保留原近似阶数和分支阈值。沿用上文 16 条射线的高密度 CATS 算例。表中磁场倍率相对原始裁块。每组最后一行人为放大磁场，使全部样本进入显式分量分支。

| CN 算例，七次热运行 | 耗时（ms） | 编译器临时缓冲（MB） | 峰值 RSS（MB） |
| --- | ---: | ---: | ---: |
| 基础磁场，正向 | 127.0 → 73.8 | 30.13 → 17.45 | 409 → 443 |
| 10 倍磁场，正向 | 417.3 → 125.0 | 30.13 → 17.45 | 409 → 428 |
| 1,000 倍磁场，正向 | 385.7 → 254.0 | 30.13 → 17.45 | 411 → 428 |
| 基础磁场，求值加梯度 | 273.1 → 210.6 | 160.94 → 57.57 | 755 → 757 |
| 10 倍磁场，求值加梯度 | 430.8 → 231.1 | 160.94 → 57.57 | 794 → 761 |
| 1,000 倍磁场，求值加梯度 | 395.6 → 422.8 | 160.94 → 57.57 | 782 → 744 |

三轮中三个磁场强度的正向耗时均缩短，正向进程峰值 RSS 上升。全显式分量的梯度在最后一轮慢了 6.9%，前两轮较快，尚不能断言这一情形有稳定的速度收益。[计时、编译器缓冲、逐项检查和输入哈希](results/extreme_cn_blocks_report.json)

分别以 `--cats-field-scale 0.1`、`1` 和 `100` 运行上文两条 CN 命令，每次指定不同输出路径。另以倍率 `0` 运行 `anomalous_cn.py` 核对零场。各组峰值光深为 6.30–6.34，全部通过九项检查。按各自对比度峰值归一化，IQUV 的最大误差低于 `1.65e-10`。八个参数的联合方向导数与独立积分的相对差异，在 10 倍及以下磁场不超过 `1.07e-9`，在 1,000 倍时为 `1.99e-7`。两种方法的零场 V 光谱都严格为零。[解析本征模测试](../tests/test_pattern_transport.py)还对另一个 Stokes 目标函数逐一检查了 33 个体素的纵向磁场导数。

## 三维 CO 流式传输

[非局域求解器](../docs/nonlocal_cartesian.zh-CN.md)把到上游边界距离相近的目标放入同一批次，联合计算透射率及弦段平均透射率，反向扫描时重算局部衰减。保留全部路径、谱线采样和收敛条件。规模测试将[小型 CO 模型](nonlocal_cartesian.py)扩展到相同物理范围的等格数三维网格，物性公式在各坐标轴上包含两个端点。使用 [RADMC-3D 示例中固定版本的 CO 谱表](provenance.zh-CN.md)。两个算例均采用八个斜向、三个能级和两条跃迁。

| CO 算例 | 耗时（ms） | 编译器临时缓冲（MB） | 峰值 RSS（MB） |
| --- | ---: | ---: | ---: |
| 10³，41 谱道，正向，五次复测 | 1379 → 787 | 1.062 → 1.098 | 493 → 529 |
| 4³，81 谱道，求值加梯度，三次复测 | 733 → 383 | 0.983 → 0.470 | 957 → 1005 |

新旧版本在两组算例中分别都迭代了 32 和 21 次。两轮中正向提速 1.69–1.75 倍，梯度提速 1.63–1.91 倍。排序使正向临时缓冲估算增加 3.4%。梯度的临时缓冲缩小，进程峰值 RSS 仍有所增加。[原始对照与 Decimal 高精度衰减审计](results/extreme_co_transport_report.json)

```sh
co=/path/to/molecule_co.inp
out=benchmarks/results/local/extreme
mkdir -p "$out"
python -m benchmarks.nonlocal_cartesian_scaling --co-catalog "$co" --size 10 \
  --channels 41 --ray-batch-size 32 --repeats 5 --report "$out/co10.json" --arrays "$out/co10.npz"
python -m benchmarks.nonlocal_cartesian_scaling --co-catalog "$co" --size 4 --gradient \
  --channels 81 --ray-batch-size 17 --repeats 3 --report "$out/co4.json" --arrays "$out/co4.npz"
python -m benchmarks.nonlocal_cartesian --co-catalog "$co" --streamed --report "$out/oblique.json"
python -m benchmarks.nonlocal_cartesian --co-catalog "$co" --streamed --cartesian-axes --report "$out/axis.json"
python -m benchmarks.nonlocal_cartesian --co-catalog "$co" --report "$out/explicit.json"
```

成对比较时固定基准脚本，在独立进程中切换导入的 `jaxpolrt` 版本。可选 NPZ 保存布居、光子占据数、光谱及请求的梯度。规模测试的参考相机复用求解得到的布居。最后三条命令则在 2×2×3 云模型上用 SciPy 独立求解激发。光谱峰值归一化误差、切线误差和投影伴随误差分别低于 `4.82e-11`、`2.68e-9` 和 `1.63e-9`。六轴算例只在对应角度求积下核对轴向算法。科学应用仍需检验角度加密收敛。

开发时曾在轴向扫描中误将平均透射率作为平均占据数返回。修正后通过上述三组独立核验。[全盒热平衡回归](../tests/test_nonlocal_cartesian_workflow.py)还用轴向和斜向两组射线，逐格核对 Boltzmann 布居、Planck 光子占据数及两者的温度导数。

## 散射求解工作内存

以 `d35a163` 为基线。每个 GMRES 基向量存为一行，做两遍正交化，每轮重启时检查原方程残差。每组对照保持散射方程、采样、重启长度及 FP64 容差 $10^{-10}$ 一致。[算法与参考文献](../docs/scattering_scalability.zh-CN.md#如何设定散射求解的工作内存) · [测量与独立对照](results/extreme_krylov_report.json)

| 流式体积传输和斜视相机 | 预热后耗时中位数 | XLA 临时内存估计 | 进程峰值 RSS |
| --- | --- | --- | --- |
| Mueller $14^3$，32 个斜方向，仅正向 | 1.986 → 1.488 s | 169.02 → 95.97 MB | 724 → 602 MB |
| 同一算例，值和梯度 | 4.548 → 3.537 s | 175.31 → 102.25 MB | 835 → 725 MB |
| Mueller $16^3$，六个正负轴向，值和梯度 | 319 → 135 ms | 50.14 → 29.69 MB | 738 → 694 MB |
| 瑞利 $10^3$，八个斜方向，重启长度 4，值和梯度 | 371 → 335 ms | 1.97 → 1.62 MB | 595 → 575 MB |

每组使用 JAX 0.12.1，在共享的 AMD EPYC 9V74 主机上分别启动独立进程，绑定单个 CPU 核心。其他任务会影响计时。归档分别给出编译、执行和内存，尚无设备分配器峰值。相机的最大变化小于 I 峰值的 $1.48\times10^{-11}$，梯度最大变化小于梯度峰值的 $1.04\times10^{-11}$。计时算例的 V 为零。[独立 Mueller 算例](mueller_cartesian.py)产生非零 V，检验四个分量及其导数。[取向偶极对照](aligned_cartesian.py)和[76 位十进制散射审计](scattering_decimal_audit.py)也通过了检查。在光深 $10^5$、反照率 $1-10^{-10}$ 下，切线导数相对误差为 $2.94\times10^{-6}$。

```sh
out=benchmarks/results/local
python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry streamed \
  --size 14 --polar 4 --azimuth 8 --operation both --repeats 5 --report "$out/mueller-32.json"
python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry streamed \
  --size 16 --cartesian-axes --operation both --repeats 8 --report "$out/mueller-6.json"
python benchmarks/solver_resources.py --fixture rayleigh-cartesian --geometry streamed \
  --size 10 --polar 2 --azimuth 4 --krylov-restart 4 --operation gradient --repeats 6 \
  --report "$out/rayleigh-8.json"
```

## 谱道分块和多能级激发

[相机实测](results/extreme_channel_report.json)以 `d35a163` 为基线，在 $8^3$ 云上求两个各含 181 道的 CO 谱窗。谱窗复用编译代码，尾块和其他块共用同一宽度。轴向和斜视的梯度编译时间分别从 3.82 降至 1.71 秒、从 3.52 降至 2.40 秒。预热后用时分别从 12.71 增至 13.41 毫秒、从 61.52 增至 62.49 毫秒。斜视临时内存估计从 11.57 增至 11.90 MB。CATS 耦合算例梯度编译耗时波动较大，配对中位数从 6.46 增至 7.59 秒。[谱道分块](../docs/numerical_design.zh-CN.md#谱线相机如何分块)

[CO 激发测试](results/extreme_multiline_report.json)也使用同一基线。采用[局部速率矩阵预条件器](../docs/nonlocal_cartesian.zh-CN.md#隐式求解中的局部速率矩阵)后，$4^3$ 云上求值和梯度的用时在三能级算例中从 0.543 降至 0.203 秒，六能级从 1.368 降至 0.263 秒。六能级的编译器临时内存估计从 0.941 增至 0.947 MB。布居、光子占据数和光谱逐位一致。默认线性容差为 $2\times10^{-10}$ 时，两组梯度差都超过了此前只改传输顺序时使用的基线峰值 $10^{-11}$ 判据。三、六能级误差分别为 $2.41\times10^{-11}$ 和 $3.57\times10^{-10}$。双方都收紧到 $10^{-12}$ 后分别降至 $7.51\times10^{-14}$ 和 $1.77\times10^{-12}$。六能级最弱梯度分量相对自身的误差从 $1.50\times10^{-8}$ 降至 $7.37\times10^{-11}$。

计时脚本在相同布居下核对相机结果。另用 $2\times2\times3$ 云体做独立 SciPy 激发和传输求解，五条线的峰值光深覆盖 0.27 至 12.63。三、六能级检查全部通过，六能级逐条谱线的最大光谱误差为 $7.58\times10^{-11}$，最大 JVP 误差为 $3.44\times10^{-9}$。这些对照固定了空间和角度采样。

```sh
co=/path/to/molecule_co.inp
out=benchmarks/results/local
python benchmarks/solver_resources.py --fixture scalar-camera --size 8 --channel-batch-size 8 \
  --operation both --co-catalog "$co" --scalar-polarized-oblique --report "$out/camera.json"
python -m benchmarks.nonlocal_cartesian --co-catalog "$co" --streamed --levels 6 \
  --report "$out/co-six-independent.json"
python -m benchmarks.nonlocal_cartesian_scaling --co-catalog "$co" --size 4 --gradient \
  --levels 6 --channels 41 --ray-batch-size 32 --repeats 7 \
  --report "$out/co-six.json" --arrays "$out/co-six.npz"
```

使用[固定版本的 CO 数据](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp)。使用当前驱动脚本，在新进程中分别加载两个版本的库并分开保存输出。收紧容差时，给规模测试命令加上 `--linear-tolerance 1e-12`。三能级规模测试使用 `--levels 3 --channels 81 --ray-batch-size 17`。

## 源迭代

[FP64 配对测量和独立核验](results/extreme_source_iteration_report.json) · [求解方法与残差](../docs/scattering_scalability.zh-CN.md#源迭代)

每对实验使用相同的非均匀云体、流式几何、10×10 相机、JAX 0.12.1 和 $10^{-10}$ 残差容差。左侧为 `4d04013` 的 GMRES，右侧为本次新增的源迭代。每次在共享 AMD EPYC 9V74 的单个绑定核心上启动独立进程。表中耗时为预热后中位数，归档另外记录编译时间和每次同步执行时间。RSS 含编译，XLA 临时内存来自 CPU 可执行程序的估计。

| Mueller 网格和角度规则 | 计算 | 预热耗时 (ms) | XLA 临时内存 (MB) | 峰值 RSS (MB) |
| --- | --- | --- | --- | --- |
| 16³, 6 轴向 | 正向 | 47.5 → 25.6 | 26.98 → 4.19 | 486 → 462 |
| 16³, 6 轴向 | 正向和梯度 | 114.3 → 57.0 | 29.69 → 7.55 | 664 → 596 |
| 14³, 32 斜向 | 正向 | 2128 → 3710 | 95.97 → 14.56 | 595 → 482 |
| 14³, 32 斜向 | 正向和梯度 | 4867 → 9629 | 102.25 → 23.36 | 685 → 550 |

同一六方向梯度算例在本次修改后的 GMRES 和 BiCGSTAB 上分别耗时 100.1 和 57.7 ms，估算临时内存为 29.58 和 13.81 MB。源迭代在两个网格上都省内存，但斜方向耗时接近翻倍，因而保留为可选项。32 方向算例的单个 $4AN$ FP64 向量占 2.81 MB，重启长度为 24 时仅基向量就占 67.44 MB。

八组相机对照均通过原有判据，其中四组同时比较梯度。各非零 Stokes 分量按自身峰值归一化的最大差异不超过 $1.42\times10^{-9}$，梯度差异不超过其峰值的 $5.58\times10^{-11}$。计时算例的 V 为零。另有产生非零 V 的独立稠密参考解，两种求解器均通过全部五项核验，含隐式切线和投影伴随。

六方向复现时将角度、边长与重复次数参数换成 `--cartesian-axes --size 16 --repeats 5`。基线在 `4d04013` 使用 `--linear-solver gmres` 并另设输出路径。

```sh
python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry streamed \
  --size 14 --polar 4 --azimuth 8 --repeats 3 --operation both --ray-batch-size 64 \
  --linear-solver source_iteration --report /tmp/mueller-source.json
python -m benchmarks.mueller_cartesian --linear-solver source_iteration --report /tmp/mueller-dense.json
```

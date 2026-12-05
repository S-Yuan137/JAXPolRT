# Extreme 分支的基准范围

[English](extreme.md) · 简体中文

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

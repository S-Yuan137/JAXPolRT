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

# JAXPolRT 里程碑

[English](milestones.md) · 简体中文

独立科学审查说明了下列历史验收结果的适用条件，并记录了仍未通过的压力测试。与 POLARIS 的历史匹配比较采用了约定一致的塞曼不透明度。相同物理柱密度下的塞曼归一化需要单独核对。[科学审查](scientific_review.zh-CN.md) · [POLARIS 归一化](polaris_normalization.zh-CN.md)

原型用 CATS 数据演示有限光深连续谱 IQU、有限光深塞曼 IQUV 和受控的梯度拟合。连续谱使用官方 RADMC-3D 进行对照。拟合使用独立生成的连续谱和弱塞曼模拟数据。[CATS Cho-ENO](https://www.mhdturbulence.com/cho) · [RADMC-3D 修订版本](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5)

| 里程碑 | 验收检查 | 状态 |
| --- | --- | --- |
| M0 · 全 Stokes 传输 | 检查均匀及二向色平板的精确解、各层传输次序的非对易性、基底旋转与 JAX 导数。 | 在 JAX 0.12.1 上完成。 |
| M1 · CATS 导入和光学薄物理 | 校验原始 FITS 的哈希值，复现 16³ 裁剪。将尘埃计算与 RADMC-3D 对照，并比较弱塞曼近似和有限分裂结果。 | 完成。见[共用示例数据](../examples/data/README.zh-CN.md)和[裁剪脚本](fetch_cats.py)。 |
| M2 · 有限光深连续谱示例 | 在给定各体素温度和颗粒对齐的条件下，将 450 和 850 µm 的每个 IQU 像素与 RADMC-3D 对照。要求峰值归一化误差低于 0.03%，且 450 µm 的最大光深在 0.7 到 1.3 之间。 | 完成。最大光深分别为 0.996 和 0.338，IQU 最大差异为 0.0187%。 |
| M3 · 受控联合反演 | 拟合独立的尘埃与谱线模拟数据。密度和磁场强度比例的恢复误差须在 0.5% 以内，天球平面旋转角须在 0.2° 以内。加入塞曼 IV 后，局部残差的雅可比矩阵秩须从 2 增至 3。 | 完成。三个参数均满足误差要求。方向雅可比与中心差分的误差为 $4.21\times10^{-11}$。 |
| M4 · 文献传输算例 | 复现 Kratos-polrad 中至 $\tau=30$ 的二向色平板、附录 A 的全 IQUV 精确模态和弱耦合扭转平板。 | 完成。平板的偏振误差为 $4.29\times10^{-13}$，扭转平板在所选耦合强度下与一阶近似相差 $7.16\times10^{-5}$。 |
| M5 · 给定瑞利散射源 | 对 Kratos-polrad 式 (13) 的倾角趋势，要求偏振分数差值在 0.01 以内。检查给定总消光、散射源和热源的均匀平板。 | 完成。$Q/I$ 最大差异为 $8.33\times10^{-17}$。在所用强度单位下，平板解相差 $3.33\times10^{-16}$。 |
| M6 · 有限光深塞曼效应 | 在峰值标量光深 0.001、1 和 5 下，与独立积分比较 CATS IQUV。检查冷前景吸收凹陷和传输梯度，并与 POLARIS 对照匹配的纵向 LTE 平板。 | 完成。CATS 光线误差低于 $1.75\times10^{-12}$，与 POLARIS 的原始 Stokes V 差异为峰值的 $1.17\times10^{-5}$。 |
| 运行性能 · 解析 LTE 传输 | 运行完整的 CATS 连续谱和塞曼计算。将前向观测量和反向梯度与稠密矩阵求解器对照，分别报告编译耗时和预热后延迟。 | 完成。在 CPU 上，公开 LTE 路径的前向调用加速 87–93 倍，反向调用加速 50–70 倍。 |
| M7a · 自洽偏振散射 | 求解分层平板的热发射和多次瑞利散射。以独立解析离散纵标解检查出射角度谱和物理方向导数。 | 完成。在 128 个体素和 8 个角度纵标下，I 与 Q 的峰值归一化误差分别为 $3.91\times10^{-5}$ 和 $1.92\times10^{-4}$。另一个真空边界平板通过了 RADMC-3D 交叉检查。 |
| M7b · 散射与热发射图像 | 求解三维角分布场，并在不透明度、网格和边界匹配的条件下，与 RADMC-3D 比较有限高斯尘埃圆柱。独立核对平行平板极限及梯度。 | 有限真空边界圆柱已完成。I 的峰值归一化差异为 0.465%，亮像素的 Q/I 和 U/I 差异均低于 0.13 个百分点。 |
| M8 · 波束和谱道响应 | 将卷积后的完整 IQUV 数据立方体与独立 CATS 参考值比较。另用可空间解析的高斯源校验精确空间卷积和有限谱道积分。 | 完成。CATS 最大峰值归一化差异为 $2.49\times10^{-12}$。 |
| M9 · 干涉仪 Stokes 可见度 | 比较 CATS 接收谱道平均后的复数 IQUV 和零间距通量。用两个解析点源检查非共面相位和带宽展宽。 | 完成。CATS 和解析源的复数峰值归一化差异分别为 $1.14\times10^{-12}$ 和 $2.71\times10^{-14}$。 |
| M10 · 基于谱线目录的分子塞曼传输 | 使用实际 OH 1665 和 1667 MHz 数据。在有限光深下，用独立计算检查 CATS 发射及吸收的绝对 IQUV、双线比和方向导数。记录匹配 POLARIS 时采用的假设。 | 在给定 LTE 激发的条件下完成。 |
| M11 · 分子激发 | 接受外部提供的能级布居。用碰撞和辐射设置匹配的多能级非 LTE 参考解验证有限光深分子谱线，量化 LTE 对分子云谱线观测量的偏差。 | 已完成采用局部逃逸概率激发的标量传输。 |
| M12 · 分子云网格和观测几何 | 使用相同物理系数渲染可复现的 $64^3$ CATS 裁剪的至少三个视角，测量分辨率收敛、内存峰值以及同步后的前向与梯度耗时。 | 已完成轴对齐的 CO、尘埃和 OH 相机。 |
| M13 · 重叠且含色散的分子塞曼分量 | 使用子能级位移不等或存在混合分量的真实分子示踪物，基于匹配的外部模型或独立积分检验斜向磁场下的全 Stokes 传播。 | 已完成 LTE CN 混合线及抽样的 CATS 光线。 |

截至 M13，共有 16 项发布验收检查通过，其中包括运行性能检查。CATS 示例使用给定温度和选定的无量纲 MHD 单位换算。[原始科学目标](#evidence-still-needed-for-the-original-science-objective)

解析 LTE 传输和散射隐式求导分别减少了不同来源的内存开销。在相同光深和有序传播下，解析 LTE 将原始塞曼反向调用的编译器估算从 4.78 GB 降至 0.338 GB。散射求解的隐式求导省去了 Krylov 迭代历史。瑞利散射的 $12\times18\times12$ 参考圆柱在 128 个角度下使用 147 MB 的静态射线路径。该路径存储仍限制相应求解器用于更大的分子云。[LTE 性能报告](results/transport_performance_report.json) · [三维瑞利散射报告](results/gaussian_cylinder_report.json)

<a id="numerical-design"></a>

## 数值设计

库文档说明工作精度、稳定表达式与可微计算的验证方法。[数值设计](../docs/numerical_design.zh-CN.md)

<a id="thin-cats-dust-and-zeeman-reference"></a>

## 光学薄 CATS 尘埃与 Zeeman 对照

M1 算例设定 2 pc 的完整盒长、1,000 cm⁻³ 的 H₂ 参考数密度和 10 K 的气体温度。尘埃温度为 18 K，计算波长为 850 µm。谱线采用宽度为 550 Hz 的示例高斯线型。这些比例是无量纲 MHD 模拟的模型输入。[数据和引用](../examples/data/README.zh-CN.md) · [SI 单位换算](../examples/cats_data.py)

```sh
python benchmarks/cats.py --radmc3d /path/to/radmc3d \
  --workdir benchmarks/results/local/cats-thin
```

尘埃最大光深为 $2.70\times10^{-4}$。有限光深 I、Q、U 与固定版本 RADMC-3D 相机的峰值归一化差异分别为 $1.45\times10^{-4}$、$1.45\times10^{-4}$ 和 $1.42\times10^{-4}$。按各自的普朗克函数归一化后，最大差异为 $1.23\times10^{-5}$。RADMC-3D 输入采用相同的颗粒对齐规律、显式角度网格，以及吸收不透明度 $10^{-15}$ 倍的散射不透明度，以运行对齐颗粒相机。

最大分裂为线宽的 0.0344 倍时，弱场计算与独立 NumPy 有限分裂解的 I、V 峰值归一化差异分别为 $1.61\times10^{-4}$、$2.19\times10^{-4}$。视线磁场比例的导数与中心差分的归一化差异为 $1.56\times10^{-12}$。可选的裁剪复现脚本会校验七个原始 FITS 的校验和，约需 405 MiB 缓存。[裁剪复现脚本](fetch_cats.py)

<a id="cats-example-configuration"></a>

## CATS 示例配置

基准沿用 M1 的 $16^3$ 密度、速度和磁场数组。该算例对不透明度做了缩放，以使 450 µm 波段的光深接近 1。尘埃温度介于 13.7 和 25.9 K，较热的层位于远端。颗粒对齐随密度变化，每个像素在 $+z$ 视线方向取一条柱。弱磁场谱线使用示例高斯线型，最大分裂为线宽的 0.0275 倍。

模拟数据由 RADMC-3D IQU 图和独立 NumPy 有限分裂 IV 光谱组成。拟合参数是全局密度倍数、给定磁场在天球平面上的旋转，以及全局磁场强度倍数。各波段或谱线分量的残差用其峰值归一化，并按尘埃与谱线数据块的采样数加权。除这三个变换外，拟合固定温度、对齐、速度和磁场几何。使用无噪声观测量与已知不透明度。雅可比矩阵秩的结论适用于该配置的局部。

基本光学薄公式对 450 µm 强度的高估量达到参考峰值的 72.5%。翻转层顺序使该波段的强度变化 18.1%。该算例检验了空间非均匀介质中有显著光深的有序辐射传输。[数值报告](results/prototype_report.json) · [诊断图](results/prototype_diagnostics.png)

```sh
python -m pip install -e '.[test,prototype]'
python -m pytest
python benchmarks/prototype.py --radmc3d /path/to/radmc3d --output-dir /tmp/jaxpolrt-prototype
```

<a id="kratos-polrad-analytical-benchmarks"></a>

## Kratos-polrad 解析基准

`python benchmarks/kratos_reference.py` 用 Yang 与 Wang 的方程复现三项比较。在选用的强度单位下，附录 A 的精确 IQUV 解给出 $2.25\times10^{-15}$ 的最大绝对误差。等温平板在 $10^{-4}\leq\tau\leq30$ 范围内符合式 (16)。360° 扭转算例使用 512 个体素，光深为 1，耦合取 0.03。算例保留文献中的人工 U–V 耦合以检查传播与参考系约定。此处与弱耦合方程对照，CATS 连续谱示例另行运行外部 RADMC-3D 可执行程序。[论文](https://doi.org/10.1093/mnras/stag2002) · [开放预印本](https://arxiv.org/abs/2512.01283v2) · [Kratos-polrad 仓库](https://github.com/wll745881210/kratos_polrad)

<a id="prescribed-rayleigh-scattering"></a>

## 给定瑞利散射源

`python -m benchmarks.kratos_scattering` 积分 Kratos-polrad 式 (13) 中倾斜圆盘的非偏振环形入射方向。交线沿 $+x$ 时，JAXPolRT 天球基底下的散射 Stokes 分数为 $Q/I=-\sin^2 i/(2+\sin^2 i)$。倾角导数与解析值相差 $1.11\times10^{-16}$ rad⁻¹。另一均匀平板算例在标量总消光和非零边界下传播总源项。这些检查直接给定入射角分布强度。[Kratos-polrad §3.1](https://arxiv.org/abs/2512.01283v2)

<a id="finite-depth-zeeman"></a>

## 有限光深塞曼效应

`python benchmarks/zeeman_depth.py --output-dir /tmp/jaxpolrt-zeeman-depth` 使用沿光线累加的局部标量谱线不透明度，在全部 97 个谱道和整幅 CATS 图上为各组算例设定峰值 $\tau_I$。温暖远端与寒冷近端的温度范围为 7.04–31.94 K。三重分量模型取用 CATS 的速度和磁场图、给定的 LTE 温度及与密度成正比的高斯谱线积分消光。边界为 2.725 K 黑体。报告的谱线强度扣除了未衰减的入射强度。

以各算例的有限光深结果峰值为基准，一阶近似在 $\tau_I=0.001$、$\tau_I=1$ 和 $\tau_I=5$ 时的线强度差异分别为 0.049%、48.8% 和 287%。在 $\tau_I=5$ 时翻转体素次序，I 最多改变 73.7%。诊断图将这三个光深下的 CATS 光线结果与独立 SciPy DOP853 计算的 Stokes I 和 V 谱叠加。该光深下不透明度与磁场倍数的自动微分方向导数，同中心差分的相对差异为 $1.19\times10^{-10}$。[报告](results/zeeman_depth_report.json) · [诊断图](results/zeeman_depth_diagnostics.png)

静态双层平板在冷层位于前景时，线心凹陷为其峰值的 50.7%。翻转各层后，谱线峰重新位于线心。独立的圆偏振本征模在相应 Stokes 峰值的 $7.09\times10^{-15}$ 以内一致。

<a id="longitudinal-h-i-comparison-with-polaris"></a>

### 与 POLARIS 比较纵向 H I

官方 POLARIS 4.13.02 可执行程序采用随附的 H I 21 cm 气体与塞曼目录，渲染 80 K 的均匀 LTE 八叉树。高斯标准差由热速度给出。以多普勒线宽归一化后，塞曼位移为 1.09，单个圆偏振模的峰值光深为 3.59。纵向磁场与零振幅背景使 Q 和 U 为零，因而可用 SciPy Voigt 谱线独立检查圆偏振模。该配置的 Voigt 阻尼参数为 $1.49\times10^{-13}$。基准选择与 POLARIS Stokes V 约定一致的带符号系数，并分别计算两种磁场极性。

JAXPolRT 的 I 和 V 原始峰值归一化差异分别为 $6.15\times10^{-6}$ 和 $1.17\times10^{-5}$。POLARIS 使用线心源强度和目录能量。对照时匹配这些值，误差分别为 $1.93\times10^{-7}$ 和 $2.39\times10^{-7}$。反转磁场时 I 保持原值，V 反号。[原始光谱和残差](results/polaris_zeeman_diagnostics.png) · [数值报告](results/polaris_zeeman_report.json) · [已验证的 POLARIS 修订版本](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24)

<a id="transport-performance"></a>

## 传输性能

无色散的 LTE 尘埃和塞曼渲染使用非偏振普朗克源，在每个路径段传播解析的二向色本征模。磁场随空间变化时仍保持各段的传播顺序。在二向色性趋于零时用极限公式保留磁场响应。给定发射率和色散系数时，可使用通用的增广矩阵指数。

FP64 CPU 基准在完整的 $16^3$ CATS 立方体上测量公开有限光深路径，并与稠密 $5\times5$ 矩阵求解器比较。尘埃谱有两个波段，塞曼谱在峰值光深 5 下有 97 个谱道。反向调用评估一个标量 Stokes 目标，返回两个全局参数与全部 4,096 个体素不透明度的梯度。耗时为预热后三次同步调用的中位数，编译时间单独记录。

| CATS 工作负载 | 稠密前向 | 解析前向 | 稠密值与梯度 | 解析值与梯度 |
| --- | ---: | ---: | ---: | ---: |
| 尘埃连续谱 | 53.5 ms | 0.574 ms | 243 ms | 3.47 ms |
| 塞曼 IQUV | 2.38 s | 27.4 ms | 8.84 s | 177 ms |

最大 Stokes 峰值归一化差异为 $1.67\times10^{-15}$，最大梯度相对 L2 误差为 $3.25\times10^{-15}$。塞曼反向调用的编译器临时缓冲区估算从 4.78 GB 减至 0.338 GB。该估算描述的是可执行计算的缓冲区。使用解析路径，完整的 RADMC-3D 连续谱比较和 POLARIS 纵向 H I 比较也通过验收。[运行、编译和内存报告](results/transport_performance_report.json)

```sh
python benchmarks/transport_performance.py --output /tmp/jaxpolrt-transport.json
```

<a id="self-consistent-rayleigh-slab"></a>

## 自洽瑞利散射平板

轴对称平板求解器对每个方向余弦 $\mu$ 积分发射、消光和反复瑞利散射。深度体素中的平均散射源由方位平均偏振相干张量的两个分量决定。不显式组装矩阵的预条件线性求解通过角度扫描更新这些矩。切向量与伴随量隐式求解对应线性系统，内存开销独立于 Krylov 迭代次数。

参考问题包含两层材料，法向总光深为 1.477，各层散射反照率为 0.725 和 0.659，两端采用不对称的偏振照明。对于相同的 8 个角度纵标，参考解以独立方位求积构建瑞利相矩阵，并解析求解各层内的连续深度方程。深度体素从 16 增至 128 时表现出近二阶收敛。128 个体素时，出射 I 和 Q 的峰值归一化误差分别为 $3.91\times10^{-5}$ 和 $1.92\times10^{-4}$，穿过吸收、散射和热发射的方向导数误差分别为 $3.31\times10^{-5}$ 和 $2.09\times10^{-4}$。加权出射通量的 VJP 与精确参考导数的相对差异为 $1.20\times10^{-5}$。角度求积分辨率由独立的离散化设置控制。[角度谱与收敛](results/rayleigh_slab_diagnostics.png) · [数值报告](results/rayleigh_slab_report.json)

```sh
python benchmarks/rayleigh_slab.py --output-dir /tmp/jaxpolrt-rayleigh \
  --plot /tmp/jaxpolrt-rayleigh/diagnostics.png
```

外部交叉验证采用 RADMC-3D 原生平行平板网格和全偏振散射。18 K 等温真空边界平板在 450 µm 的法向光深为 1，反照率为 0.5。四个观测倾角中，以各代码的普朗克强度为单位，JAXPolRT 与 RADMC-3D 均值的最大差异在 I 中为 $2.83\times10^{-4}$，在 Q 中为 $4.09\times10^{-5}$。在对应倾角下，三次 200,000 光子包运行的标准差分别为 $3.03\times10^{-4}$ 和 $1.93\times10^{-4}$。报告记录了各倾角的均值与标准差。[跨代码报告](results/radmc_rayleigh_slab_report.json) · [RADMC-3D 平板文档](https://www.ita.uni-heidelberg.de/~dullemond/software/radmc-3d/manual_radmc3d/gridding.html#1-d-plane-parallel-models)

```sh
python -m benchmarks.radmc_rayleigh_slab --radmc3d /path/to/radmc3d \
  --output-dir /tmp/jaxpolrt-radmc-rayleigh
```

<a id="three-dimensional-gaussian-dust-cylinder"></a>

## 三维高斯尘埃圆柱

笛卡尔求解器精确追踪体素中心到边界间的几何线段，以标量消光积分每个均匀线段，并求解全局相干矩阵的角平均。对单位传播向量 $\hat{n}$，令 $P_{\hat{n}}=1-\hat{n}\hat{n}^{\mathsf T}$ 为横向平面投影，$M$ 为平均相干矩阵。方向源项为 $\tfrac12\chi_{\rm abs}B_\nu P_{\hat{n}}+\tfrac32\chi_{\rm sca}P_{\hat{n}}MP_{\hat{n}}$。不显式组装矩阵的隐式求解为每体素保存 $M$ 的六个分量，并在角度扫描间复用沿路径的衰减。预计算路径作为设备输入，介质求解和相机渲染采用 JAX 运算。

圆柱参照 Kratos-polrad §3.1 的高斯径向分布与 30 K、870 µm 配置。在有限的 $4r_0\times6r_0\times4r_0$ 盒中沿 y 轴放置圆柱，其中 $r_0=100$ au。使用匹配的真空边界、理想球形颗粒瑞利相矩阵和 0.5 反照率。沿 +z 相机的峰值光深为 1。每幅 RADMC-3D 图使用 $10^6$ 个光子包做全偏振散射，参考值取三个随机种子的均值。原论文使用周期边界与指定的天文硅酸盐不透明度。[Kratos-polrad 论文](https://doi.org/10.1093/mnras/stag2002) · [RADMC-3D 修订版本](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5)

在 $12\times18\times12$ 网格和 128 个角度纵标下，Stokes I 最大差异为参考峰值的 0.465%。对 I 大于该峰值 10% 的像素，$Q/I$ 和 $U/I$ 最大绝对差分别为 0.125 和 0.072 个百分点。角度纵标从 72 增至 128 时，I 改变峰值的 0.097%，$Q/I$ 最多改变 0.089 个百分点。数值报告也给出了不同 RADMC-3D 种子之间的波动。[图像和参考剖面](results/gaussian_cylinder_diagnostics.png) · [RADMC-3D 对照报告](results/gaussian_cylinder_report.json)

介质参数的联合伴随检验包含全局吸收、散射与温度缩放，以及全部 2,592 个体素的对数密度。检验用相机 Stokes 观测量的中心差分对照，方向导数的相对差异为 $1.61\times10^{-10}$。本次 FP64 CPU 运行预热后，前向渲染耗时中位数为 1.23 s，值与梯度耗时中位数为 2.17 s。128 个角度纵标的静态索引和长度缓冲区为 147 MB。[梯度和耗时报告](results/gaussian_cylinder_report.json)

解析检查将同一三维求解器用于双材料平板，在 x/y 轴设置周期边界，在 z 端面设置真空边界。法向光深为 1.454，沿 z 有 64 个体素，独立离散纵标积分与 I、Q 的峰值归一化误差分别为 $3.19\times10^{-4}$ 和 $1.50\times10^{-3}$。最后一次将深度分辨率加倍得到 1.99 和 1.99 的收敛阶。介质 JVP 与精确参考的有限差分在两个分量上的相对误差均不超过 $1.01\times10^{-3}$。[解析报告](results/cartesian_rayleigh_slab_report.json)

```sh
python benchmarks/cartesian_rayleigh_slab.py --output-dir /tmp/jaxpolrt-cartesian-slab
python -m benchmarks.gaussian_cylinder --radmc3d /path/to/radmc3d \
  --output-dir /tmp/jaxpolrt-cylinder
```

<a id="finite-depth-cats-observation"></a>

## 有限光深的 CATS 模拟观测

原生 Stokes 立方体使用有限光深 LTE 塞曼模型对 $16^3$ CATS 裁剪进行射线追踪。使用 97 个原生频率采样、峰值标量光深 5、非等温温度场和 2.725 K 边界。示例从出射亮度中扣除未衰减的边界。距离取 140 pc，对应像素间隔为 11.51 角秒。示例仪器使用 25 个接收谱道，其边缘与原生谱道边缘错开。成像高斯波束的标准差为 1.5 和 0.95 像素，并使用 129 条非共面基线及随频率变化的高斯主功率波束。

成像分支按谱道区间交叠的比例在接收波段内平均原生强度，再将各谱道和 Stokes 分量与归一化的离散波束卷积。参考用 SciPy DOP853 独立积分偏振传输，并进行直接空间卷积。另用空间可解析的高斯源、旋转椭圆波束和解析谱积分检查联合成像响应及其方向导数。[CATS 报告](results/observation_report.json) · [解析报告](results/analytic_observation_report.json)

Stokes 分量 $s$ 在各原生频率上的可见度为

$$
V_s(\nu,u,v,w)=\sum_p I_s(\nu,p)\,A(\nu,p)\,\Delta\Omega_p\,
  \exp[-2\pi i(ul_p+vm_p+w(n_p-1))],
\qquad n_p=\sqrt{1-l_p^2-m_p^2}.
$$

这里 $A$ 表示固定 Stokes 基底下各分量共用的标量主功率波束。调用者提供像素投影立体角 $\Delta\Omega_p$。示例使用 $\Delta l\Delta m/n_p$，先在原生频率上计算相位与主波束，再在各接收频段内平均复数可见度，由此在所选原生频率分辨率下包含带宽展宽。对更长的基线或更宽的谱道，须在原生网格上充分解析干涉条纹和天区光谱。直接求和按谱道和基线分块，反向传播时重新计算相位。[测量方程参考](https://doi.org/10.1051/0004-6361/201016082)

完整 CATS 输出与独立计算相比，接收谱道图像的最大 IQUV 峰值归一化误差为 $2.49\times10^{-12}$，复数可见度为 $1.14\times10^{-12}$。零间距恢复主波束加权通量，误差为峰值的 $1.68\times10^{-16}$。宽视场解析双源算例检查非共面相位、复数条纹的谱道平均值及其方向导数。CATS 的反向计算对图像与可见度联合观测量求导，参数包括不透明度、磁场、温度、成像波束宽度、谱道偏移、基线尺度和主波束宽度。其方向导数与中心差分的相对差异为 $6.30\times10^{-11}$。[参考光谱及可见度振幅](results/observation_diagnostics.png) · [数值报告](results/observation_report.json)

在 JAX 0.12.1 CPU FP64 环境中，预热后，计算原生 IQUV 及两种观测产物的耗时中位数为 86.2 ms，联合值与梯度为 213 ms。包含编译在内的首次调用分别耗时 0.97 s 和 2.59 s。JAX 观测内核遵循外层计算的设备放置。

<a id="molecular-oh-zeeman-transfer"></a>

## OH 分子塞曼传输

$16^3$ CATS 快照提供密度反差、气体速度和带符号的磁场向量。采用选定的物理尺度后，在 0.125 pc 范围内，$n(\mathrm{H}_2)$ 为 $1.61\times10^3$ 到 $7.24\times10^3$ cm$^{-3}$。LTE 示例的指定气体温度为 6.05–17.92 K，OH 相对于 H₂ 的丰度为 $3\times10^{-7}$，微湍流标准差为 70 m/s。磁场在固定阿尔芬速度下随密度单位换算。两条线均保留由这些输入产生的物理光深，并使用固定版本 POLARIS 目录的 OH 超精细能级、爱因斯坦系数和各跃迁的朗德因子。[OH 气体目录](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs.dat) · [OH 塞曼目录](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs_zeeman.dat)

1665.402 MHz 和 1667.359 MHz 的峰值标量光深分别为 0.609 和 1.10。全图积分线强 1667/1665 比值的中位数，在 2.725 K 背景下为 1.67，在 18 K 背景的吸收情况下为 1.69。一阶光学薄计算在两种情况下都给出 1.80，与相应有限光深 Stokes I 峰值的差异最高为 77%。这些比值适用于所选 LTE 激发和背景。独立参考对每个体素的稠密对称 Stokes 矩阵进行对角化，沿深度依次传播圆偏振和线偏振模式。对于两条线及两种背景，参考解与 JAXPolRT 在峰值的 $2.42\times10^{-10}$ 以内一致。[带符号的 I、V 光谱及光深图](results/oh_diagnostics.png) · [CATS 报告](results/oh_observation_report.json)

固定谱窗内的 I、V 联合目标对丰度、温度、磁场强度倍数、整体速度、微湍流和背景温度求导。方向导数与独立参考的中心差分相对一致到 $5.93\times10^{-8}$。在 JAX 0.12.1 CPU FP64 下，对两条线和两种背景，前向调用的预热后中位耗时为 215 ms，目标值和梯度为 706 ms。模型采用 LTE、各向同性磁子能级布居和零磁光色散。亚热、辐射泵浦或脉泽 OH 的能级布居需要相应激发模型。

<a id="matched-oh-comparison-with-polaris"></a>

### 与 POLARIS 的匹配 OH 对照

POLARIS 对照采用两条主线、磁场符号相反的两层介质及朝向观察者的 400 m/s 整体速度。每层分成四个相同体素，让 POLARIS 的速度样条有足够的采样，同时保持柱密度与层顺序不变。恒定速度与 JAX 分段恒定的约定匹配。纵向磁场和非偏振背景分离出两个圆偏振模。外部计算的峰值标量光深达 7.10 和 13.80，分别比较两种磁场极性。

在相同分子柱密度下，原始对照的差异可达参考 Stokes 峰值的 34.8%。在零磁场下，于固定版本的 POLARIS 可执行程序启用塞曼目录后，两条线的峰值光深均加倍。POLARIS 还使用静止频率处的源项和目录能级差。外部对照采用其 Stokes V 符号。基准同时记录原始光谱误差，以及匹配上述约定后的误差。匹配后的 I 与 V 在峰值的 $4.7\times10^{-7}$ 以内一致，独立的 Voigt 圆偏振模也复现了该结果。CATS 算例对给定 OH 柱密度使用标准标量爱因斯坦 A 归一化。[POLARIS 数值报告](results/polaris_oh_report.json) · [固定版本的 POLARIS 不透明度代码](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1018)

```sh
python -m pip install -e '.[benchmark,prototype]'
python benchmarks/polaris_oh_reference.py --polaris /path/to/polaris \
  --gas /path/to/POLARIS/input/gas/oh@hfs.dat \
  --zeeman /path/to/POLARIS/input/gas/oh@hfs_zeeman.dat --workdir /tmp/jaxpolrt-polaris-oh
```

<a id="non-lte-co-at-finite-optical-depth"></a>

## 有限光深的非 LTE CO

$16^3$ CATS 裁剪提供原有密度和已解析的速度场，$n(\mathrm{H}_2)$ 为 402–1,809 cm$^{-3}$。模型指定 9.34–19.66 K 气体温度、相对于 H₂ 的 CO 丰度 $10^{-4}$、邻氢分数 0.05、85 m/s 的高斯微湍流标准差，以及 2.725 K 的背景和激发辐射浴。八个转动能级使用目录爱因斯坦 A 系数及仲氢和邻氢碰撞率表。观察者沿 0.125 pc 解析完整的速度和深度结构。局部激发将速度相干柱长度设为 0.03125 pc。[RADMC-3D 固定版本中的 LAMDA 目录](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp)

向上的碰撞率遵循细致平衡。对分数为 $f_u,f_l$、统计权重为 $g_u,g_l$ 的上下能级，

$$
\tau_{0,ul}=\frac{A_{ul}c^3 n_{\rm CO} L_{\rm esc}}{8\pi\nu_{ul}^3\sqrt{2\pi}\sigma_v}
  \left[\frac{g_u}{g_l} f_l-f_u\right],
\qquad
\beta_{ul}=\frac{1-\exp(-\tau_{0,ul})}{\tau_{0,ul}} .
$$

有效向下辐射率为 $A_{ul}\beta_{ul}(1+n_\gamma)$，向上为 $A_{ul}\beta_{ul} (g_u/g_l)n_\gamma$，其中 $n_\gamma$ 为普朗克光子占据数。相机的形式传输采用实际能级布居，依次传播随速度平移的不透明度与发射率。相机的路径长度和光深与局部激发所用的量分别计算。该激发近似采用局部辐射，在各跃迁互不重叠且无脉泽反馈的条件下工作。当前 CO 结果为标量 Stokes I。

CO(1–0) 和 CO(2–1) 的相机峰值光深分别为 21.94 和 44.53。在局部非 LTE 激发下，积分瑞利–金斯亮度比 2–1/1–0 的中位数为 0.691，LTE 时为 0.942。假定的逃逸长度减半或加倍时，比值分别变为 0.590 或 0.780。将布居求解的能级数从 8 提高到 12，完整光谱立方体变化至多为峰值的 $2.67\times10^{-7}$。在该模型中，相干长度选择对观测量的影响远大于能级数。[CO 诊断图](results/co_nonlte_diagnostics.png) · [数值报告](results/co_nonlte_report.json)

独立的 SciPy 非线性平衡求解与 NumPy 有序传输在布居分数上的最大绝对差为 $5.63\times10^{-13}$，各完整立方体在峰值的 $5.04\times10^{-13}$ 以内一致。外部 RADMC-3D 局部模式使用相同密度和温度并设速度梯度为零，以单独检查有限柱逃逸。匹配高斯宽度后，布居分数的绝对差不超过 $5.77\times10^{-6}$。随后 RADMC-3D 相机使用给定布居渲染带速度结构的 CATS 立方体，原始峰值归一化差为 0.222% 和 0.317%。计及 RADMC-3D 的旧分子质量约定并匹配高斯宽度后，差约为 $2.11\times10^{-5}$。主要的 CATS 结果使用上述物理分子质量和微湍流。[数值报告](results/co_nonlte_report.json)

谱加权 CO 观测量的隐式导数包括 H₂ 密度、CO 丰度、气体温度、逃逸长度、微湍流和速度。完整方向导数与独立中心差分的相对误差为 $1.36\times10^{-7}$。

| 光谱计算策略 | 预热后前向 | 预热后值与梯度 | 前向临时内存 | 值与梯度临时内存 |
| --- | ---: | ---: | ---: | ---: |
| 同时处理 141 个谱道 | 112 ms | 217 ms | 31.4 MB | 237 MB |
| 每块 16 个谱道并重算中间量 | 138 ms | 219 ms | 8.45 MB | 91.2 MB |

以上为 JAX 0.12.1 CPU FP64 下，完成全部布居求解和两条线的同步耗时中位数。临时内存来自各可执行程序的编译器估算。分块与同时处理所有谱道的谱线结果在峰值的 $1.09\times10^{-10}$ 以内一致，梯度的相对 L2 范数差为 $8.30\times10^{-13}$。[性能测量](results/co_nonlte_report.json)

<a id="multiview-molecular-cloud"></a>

## 多视角分子云

CATS Cho-ENO 快照的中心裁剪在各轴使用原网格索引 `[96:160)`，沿用 16³ 示例的物理单位。边长为 0.5 pc，每个原生体素为 0.0078125 pc。现有 16³ 算例即较大裁剪的 `[24:40)` 中心区域，密度、速度和磁场数组完全相同。较大裁剪可从通过校验和核对的源文件重建。密度、速度和磁场数组按 C 顺序的小端 float32 字节计算的 SHA-256 为 `7e072e22bbb618dd691c70702c4ff34ab997839708e7dfe1fd6ab7a43b5f7f86`。[CATS 数据集](https://www.mhdturbulence.com/cho)

在模拟坐标系中，三组相机坐标轴分别为 $(y,z,x)$、$(z,x,y)$ 和 $(x,y,z)$。这些右手排列固定 +Q 参考与视线速度、磁场符号。三个相机使用同一组 CO 布居。CO 沿用 M11 的八能级局部逃逸模型、0.03125 pc 逃逸长度和两种 H₂ 碰撞体。OH 保留基于目录的 LTE 1667 MHz 谱线，边界为 2.725 K 且 OH/H₂ 丰度固定。尘埃使用给定温度、不透明度和对齐，并以有限光深偏振热传输内核计算。

在匹配线宽和给定布居后，六个完整 CO 立方体与 RADMC-3D 在峰值的 $2.09\times10^{-5}$ 以内一致。与独立有序传输比较，全部 CO 谱道和像素的误差为 $2.53\times10^{-15}$，全部尘埃 IQU 像素为 $5.31\times10^{-15}$，每个视角 64 条抽样光线的 OH IQUV 谱道为 $5.02\times10^{-13}$。各视角两条线的 CO 峰值光深范围为 109–217。各视角 850 μm 的线偏振分数中位数范围为 1.43%–4.98%。带符号 OH 圆偏振亮度的绝对峰值范围为 16.5–68.6 mK。[三个视角的诊断图与参考剖面](results/cats_multiview_diagnostics.png) · [数值报告](results/cats_multiview_report.json)

32³ 和 16³ 试验均覆盖完整的 0.5 pc。粗化守恒质量、质量加权温度以及速度各分量的一阶矩和二阶矩。粗化丢失的亚体素速度方差进入各相机的线宽，其三个轴的均值进入局部逃逸计算。粗网格磁场取带符号的体积平均。参考图像对每个粗像素所覆盖的细像素取带符号 Stokes 分量平均。在该比较中，均匀原生网格给出分辨率最高的物理解。

| 观测量 | 16³ 最大相对 L2 误差 | 32³ 最大相对 L2 误差 |
| --- | ---: | ---: |
| CO 积分亮度图 | 6.93% | 2.48% |
| CO 完整光谱立方体 | 14.9% | 4.96% |
| 尘埃 Q 或 U 图，按该分量归一化 | 9.28% | 2.48% |
| 带符号的 OH Stokes V 光谱立方体 | 10.6% | 2.79% |

在原生网格上，CO 速度网格从 113 增至 225 个采样时，积分图最多改变峰值的 $3.75\times10^{-7}$。该比较保持激发和介质网格不变。

JAX 0.12.1 CPU FP64 上，完整三视角计算的预热后耗时中位数为 14.5 s。联合值与梯度耗时 52.8 s，在同时施加十个物理扰动时，其方向导数与中心差分的相对差异为 $1.17\times10^{-9}$。编译器对前向和反向可执行程序临时内存的估算分别为 244 MB 和 2.99 GB。计算按平面分批只求解一次 CO 激发，反向传播时按视角和频率块重算相机中间量。[运行时间与梯度测量](results/cats_multiview_report.json)

<a id="evidence-still-needed-for-the-original-science-objective"></a>

### 原始科学目标尚需的证据

最初的模拟观测里程碑要求对同一个 64³ 云体从多个视角计算尘埃 IQU 和塞曼敏感谱线的 IV。工程验收表覆盖该前向计算及其导数。科学目标关注三维磁场的哪些方面在投影与辐射传输后仍可测量。为此需要开展整云尺度的响应分析，包括按密度或深度分箱的扰动、OH V 的带符号抵消、尘埃退偏振，以及与模拟的 $B$–$n$–$N$ 关系比较。各次扰动使用相同的原生像平面和频率采样，利用 JVP 或 VJP 量化弱约束的场模态。

激发与示踪物丰度影响对原生 Stokes 辐射的解释。以上模拟观测采用 CO 局部逃逸概率、偏振分子传输 LTE，以及给定的尘埃温度和对齐。三个模拟视角可用于受控投影试验。[非 LTE 偏振工作流](../docs/forward.zh-CN.md#non-lte-polarized-spectra)

<a id="anomalous-cn-zeeman-transfer"></a>

## CN 反常塞曼传输

计算使用固定版本 POLARIS 气体及分裂目录中 113.488142 和 113.490985 GHz 的 CN $N=1\to0$ 跃迁。上下能级的朗德因子不同。分量频移为 $(\mu_B/h)(g_u m_u-g_l m_l)|B|$。两组圆偏振分量的质心分隔为 2.1772 和 0.55985 Hz/μG，与已发表的 2.17 和 0.56 一致。较强谱线的无量纲反常二阶矩系数 $\bar Q$ 和 $\Delta Q$ 为 4.2667 和 −0.5333，与表中的 4.27 和 −0.53 一致。[气体目录](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/cn.dat) · [塞曼目录](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/cn_zeeman.dat) · [文献质心](https://doi.org/10.1051/0004-6361/201935459) · [文献二阶矩](https://doi.org/10.1051/0004-6361/202345840)

每个分量使用复数线型 $w((\nu-\nu_c-\Delta\nu+i\gamma)/(\sqrt{2}\sigma))/(\sqrt{2\pi}\sigma)$，其中 $\gamma$ 为洛伦兹半高半宽，选取的自然宽度约为 $9.49\times10^{-7}$ Hz。实部产生吸收，虚部产生反常色散。将分量组的角度因子投影到相机 Stokes 基底。正 $\rho_V$ 使 Q 朝 U 旋转。各体素传播前先合并磁分量和不同静止频率的跃迁。弱分裂时，解析矩使偶对称横向线型差和奇对称纵向线型差保持有限，且可对笛卡尔磁场分量求导。LTE 热源用普朗克强度，模型假定磁子能级布居各向同性。

受控算例将一个温暖远离层置于较冷接近层之后。沿原算例的光子传播轴，两层速度分别为 −3.755 km/s 和 +3.810 km/s。两条静止频率跃迁在观察者参考系中重叠。两层的磁场倾角和方位角不同，入射致密源连续谱的线偏振分数为 8%。两层均取 CN/H₂ 为 $10^{-8}$，给定密度为 $2\times10^4$ 和 $6\times10^4$ cm$^{-3}$，温度为 22 和 12 K。另一个 CATS 计算选取 $4\times4$ 条光线，每条有 16 个深度体素。它使用基准示例 100 倍的密度单位，在磁场换算时保持阿尔芬速度固定，并沿用相同的 CN/H₂ 比。这是包含自然展宽的致密气体 LTE 检验，磁子能级布居保持各向同性。

重叠计算的峰值标量光深达 1.61。若将两条跃迁独立计算出的出射对比度相加，在重叠谱上的差异最高为联合 Stokes I 对比度峰值的 93.3% 和联合 Stokes V 峰值的 119%。在这些磁场强度下，省去色散使带符号的 Q 和 U 亮温最多分别变化 185 和 211 μK 瑞利–金斯，V 则最多变化 0.38 μK。这些数值对应指定模型与连续谱。独立参考以 SciPy Voigt 线型构建偶极子的投影相干矩阵，并用 DOP853 积分耦合 Stokes 方程。完整光谱在峰值的 $9.70\times10^{-11}$ 以内一致，带符号的 QUV 色散差分在各自峰值的 $1.55\times10^{-10}$ 以内一致。CATS 光线的峰值标量光深达 6.34，完整 IQUV 光谱与独立参考在峰值的 $8.33\times10^{-11}$ 以内一致。[独立光谱及色散对照](results/anomalous_cn_diagnostics.png) · [数值报告](results/anomalous_cn_report.json)

完整光谱目标对 CN 丰度、温度、磁场幅值和方向、微湍流、整体速度、连续谱偏振角与加性磁场扰动求导。方向导数与独立中心差分的相对差异为 $1.08\times10^{-7}$。对严格为零的背景磁场施加加性扰动，得到的 QUV 谱响应与独立导数在峰值的 $8.30\times10^{-10}$ 以内一致。

LTE 中每个体素通过精确的复数 $2\times2$ Jones 算子传播。本征模近重合时的级数与有限吸收率公式保持小磁场和小不透明度下的稳定性。下表包含两条线、258 个谱道和 16 条 CATS 光线的线型计算和全部有序路径段。耗时为 JAX 0.12.1 CPU FP64 下同步、预热调用的中位数。临时内存为编译器估算。

| 传输实现 | 前向 | 值与梯度 | 反向临时内存 |
| --- | ---: | ---: | ---: |
| 通用增广 $5\times5$ 矩阵指数 | 571 ms | 1.84 s | 1,008 MB |
| 结构化 LTE Jones 传播 | 229 ms | 348 ms | 284 MB |

结构化路径的光谱与增广求解器在峰值的 $4.42\times10^{-15}$ 以内一致，目标梯度的相对 L2 差为 $3.28\times10^{-16}$。[运行和梯度记录](results/anomalous_cn_report.json)

<a id="unified-cloud-workflow"></a>

## 统一分子云工作流

M14 通过共享 Python 和 TOML/CLI 接口提供基于目录的命名模型、逐体素丰度与展宽、多个轴对齐视图，以及可选的波束和接收机响应。CATS 64³ 算例使用三个视角与每条谱线 113 个谱道。CLI 复现了匹配的 M12 实现中的六个 CO 立方体、六幅尘埃波段图及三个 OH IQUV 立方体。按分量峰值归一化的最大差异分别为 CO 的 $3.71\times10^{-15}$、尘埃 IQU 的 $3.02\times10^{-15}$ 和 OH IQUV 的 $4.54\times10^{-15}$。波束和接收机产物与独立 SciPy、NumPy 计算在峰值的 $1.28\times10^{-15}$ 以内一致。Python 中同时改变九个云体参数的方向导数与 M12 在 $1.33\times10^{-16}$ 相对误差内一致。[数值报告](results/forward_workflow_report.json) · [前向配置](../docs/forward.zh-CN.md#catalog-backed-models-and-receiver-products)

另一组检查将实际 POLARIS CN 目录用于同一个软件包中的命名谱线渲染器，对两个重叠层和 16 条 CATS 光线进行计算。相对独立 SciPy 参考解的全 Stokes 峰值归一化差异分别为 $4.26\times10^{-12}$ 和 $1.60\times10^{-10}$。CATS 光线的峰值标量光深达 6.34。结果使用 JAX 0.12.1 CPU FP64。[独立 CN 参考](anomalous_reference.py)

```sh
python benchmarks/forward_workflow.py --crop /tmp/cats64.npz \
  --co-catalog /path/to/radmc3d-2.0/examples/run_lines_lte_3d_1/molecule_co.inp \
  --oh-gas /path/to/POLARIS/input/gas/oh@hfs.dat \
  --oh-zeeman /path/to/POLARIS/input/gas/oh@hfs_zeeman.dat \
  --output-dir /tmp/jaxpolrt-forward-validation
```

<a id="oblique-camera-and-conservative-columns"></a>

## 斜视相机和守恒柱密度

斜视相机为等面积子像素中点射线预先计算笛卡尔路径段。尘埃和各谱线组沿每条射线从远端边界传播到观察者，再对像素内的出射 Stokes 取平均。可选柱密度产物使用体素与正交投影像素棱柱的精确相交体积。两种产物都可在固定几何下对介质场求导。[相机配置](../docs/forward.zh-CN.md#oblique-orthographic-camera)

对实际 CATS 的斜视 $6\times5\times7$ 裁剪，独立的体素求交和矩阵本征模计算与尘埃 IQU、OH IQUV 的差异分别为相应 Stokes 峰值的 $3.85\times10^{-15}$ 和 $1.43\times10^{-11}$。峰值光深分别为 3.45 和 5.62。方向导数与独立中心差分的相对差异分别为 $5.09\times10^{-10}$ 和 $1.16\times10^{-7}$。精确柱密度图与真实总质量的相对差为 $4.44\times10^{-16}$。与精确图相比，射线采样柱密度的最大像素差异从每像素一条射线时的峰值 5.93% 降至每个像素轴放八条射线时的 0.051%。[数值报告](results/oblique_forward_report.json)

CoreFinder 阈值掩膜中，非零密度包围盒跨越 $61\times110\times42$ 个体素。深度方向 $(1,1,1)$ 上精确柱密度的积分与三维质量在 $8.19\times10^{-16}$ 的相对误差内一致。质量对密度的导数恢复输入体素体积，相对误差不超过 $6.44\times10^{-15}$。中点射线柱密度图的相对 L1 误差从一条射线的 3.29% 降为 $4\times4$ 子像素网格的 0.155%。这些检查使用 JAX 0.12.1 CPU FP64。

```sh
python benchmarks/oblique_forward.py --report /tmp/jaxpolrt-oblique.json
```

<a id="coupled-line-and-dust-transport"></a>

## 谱线与尘埃耦合传输

M15 为热尘埃和选定谱线组的全部跃迁使用同一组有序路径段。在每个体素中先叠加传输矩阵和发射率，再传播 Stokes。当气体与尘埃温度不同时，联合传输使用通用仿射 Stokes 求解器。单独的 LTE 谱线和独立尘埃对比度在适用时采用结构化求解器。[配置和对比度约定](../docs/forward.zh-CN.md#line-and-dust-transfer-at-the-same-frequencies)

对实际 CATS 裁剪做斜视计算，并将测试不透明度缩放至有限光深后，峰值光深达 7.43。气体和尘埃温度沿射线不同，速度场移动谱线，相邻传播矩阵不对易。独立体素求交及 NumPy 本征模传输通过 SciPy 矩阵指数检查，所得联合 IQUV 光谱与各 Stokes 峰值的差异为 $2.79\times10^{-14}$。谱线或尘埃置零时分别恢复只含另一过程的解。方向导数与独立中心差分的相对差为 $2.92\times10^{-10}$。在该压力算例中，将分别传播的对比度相加，Stokes I 会改变联合对比度峰值的 90.0%。[数值报告](results/coupled_forward_report.json)

在尘埃光深 $10^{-18}$ 且温差为一个 ULP 的解析弱信号测试中，Stokes I 对比度为 $6.07\times10^{-54}$ W m⁻² Hz⁻¹ sr⁻¹。直接传输和接收机计算均保留该值，与 90 位有效数字参考值的相对差为 $4.44\times10^{-16}$。舍入后的两个绝对强度相减得到零。等温极限具有零对比度与正确的非零温度导数。验证使用 JAX 0.12.1 CPU FP64。

```sh
python benchmarks/coupled_forward.py --report /tmp/jaxpolrt-coupled.json
```

<a id="dust-radiative-equilibrium"></a>

## 尘埃辐射平衡

M16 在笛卡尔网格中通过确定性角度传输求解非灰尘埃能量平衡，并提供隐式温度导数。外部试验使用非均匀 $5\times6\times7$ 云体、72 个频率、72 个方向和各向同性非黑体照明，轴向峰值光深为 1.45。RADMC-3D 每次使用 150 万个光子包，共运行三次。温度范围为 26.45–28.50 K。与蒙特卡罗种子均值的最大差异为 0.127 K，均方根差为 0.0529 K，蒙特卡罗标准误差的均方根为 0.0274 K。三幅连续谱对比度图的差异分别为峰值的 1.23%、0.64% 和 0.46%。[数值报告](results/dust_equilibrium_report.json)

局部能量残差达 $4.31\times10^{-9}$。表面积分能量亏缺为 1.32%。把每个体素拆成八个，亏缺降为 0.322%，平均温度至多改变 0.085 K。在相同离散化下，独立的显式 Lambda 矩阵和非线性求解给出的温度相对误差为 $1.22\times10^{-9}$，方向导数相对误差为 $6.06\times10^{-9}$。[空间收敛](results/dust_equilibrium_spatial_report.json)

固定 RADMC-3D 温度后，原始相机对照误差为对比度峰值的 $3.66\times10^{-4}$，超过历史门槛 $10^{-5}$。单独匹配从该代码源码提取的普朗克常数后，误差为 $1.35\times10^{-5}$。再采用同样从源码提取的不透明度频率查找规则，误差变为 $1.61\times10^{-13}$。独立闭式积分逐像素预测带符号的残差，预测误差不超过对比度峰值的 $1.64\times10^{-13}$。原始 RADMC-3D 输入与输出均保留。加入 `--strict-raw-camera` 可复现历史门槛未通过的结果。[复现脚本](dust_equilibrium.py)

```sh
python benchmarks/dust_equilibrium.py --radmc3d /path/to/radmc3d \
  --output-dir /tmp/jaxpolrt-dust-equilibrium
```

<a id="non-local-co-excitation"></a>

## 非局域 CO 激发

M17 提供标量多能级平板求解器，并将局部逃逸近似与非局域解比较。0.225 pc 的分层云包含九层、五个 CO 能级，气体温度为 8.1–21.7 K，密度、丰度和速度随空间变化。CO(1–0) 和 CO(2–1) 的峰值光深分别为 6.02 和 11.31。独立 SciPy 非线性平衡和有序传输计算的布居绝对差在 $1.24\times10^{-11}$ 以内，两条谱线的差异分别在峰值的 $3.76\times10^{-11}$ 和 $5.41\times10^{-11}$ 以内。方向导数的相对差为 $7.33\times10^{-10}$。[数值报告](results/nonlocal_co_report.json)

即便取总深度 0.225 pc 为局部逃逸长度，两条线的积分亮度仍被低估 6.08% 和 9.15%。报告中的较短逃逸长度导致更大的近似偏差。将角度和频谱求积分辨率加倍，积分亮度改变不足 0.002%。把各材料层二分后，积分亮度分别改变 0.46% 和 1.56%。这些值对应不同的误差来源。

归档的 LOC 对照采用横向边界有限的云和无限平板参考。在 $33\times33\times9$ 网格、HEALPix NSIDE 4 和 241 个谱道时，两条 CO 线中心视线的积分亮度分别相差 0.0515% 和 0.3047%，归一到谱峰的最大差约为 1.07%。报告中布居分数的差值 0.00198 使用第 24 步的检查点。光谱使用第 27 步，平均和最大布居更新量分别为 $4.59\times10^{-5}$ 和 $2.18\times10^{-4}$。归档中标为「相同布居」的比较也把第 24 步布居与第 25 或 27 步的光谱配对。这些数据作为历史比较记录保留。[LOC 归档报告](results/loc_comparison_report.json) · [CO–LOC 核查](scientific_review.zh-CN.md#co-loc-reference-audit)

```sh
python benchmarks/nonlocal_co.py --co-catalog /path/to/molecule_co.inp \
  --report /tmp/jaxpolrt-nonlocal.json
python benchmarks/nonlocal_loc.py --loc /path/to/LOC_OT.py \
  --loc-python /path/to/python-with-opencl --catalog /path/to/molecule_co.inp \
  --workdir /tmp/jaxpolrt-loc
```

<a id="forward-roadmap"></a>

## 前向计算路线图

软件包可以用相同的给定介质场、系数、边界条件和约定复现选定计算。RADMC-3D 的 CO 相机对照使用相同的外部布居和匹配的线宽。POLARIS 的 OH 对照匹配塞曼不透明度归一化与 Stokes V 符号。[前向工作流](../docs/forward.zh-CN.md) · [CO 对照](#non-lte-co-at-finite-optical-depth) · [OH 对照](#matched-oh-comparison-with-polaris)

| 里程碑 | 前向产物和验收算例 | 状态 |
| --- | --- | --- |
| M18a · 定向照明和恒星照明 | 对随方向变化的外部强度进行采样。计算内嵌恒星、外部恒星和由给定成员组成的星团所产生的直接辐射。通过独立解析解检查平方反比稀释、有限光深衰减、散射 Stokes 与方向导数。 | 已在 Python 中实现。 |
| M18b · 光源表和观测工作流 | 通过共享配置与数组接口接收命名位置和表列光谱或模型光谱。将入射场扩展为随空间和方向变化的照明，并支持相机中恒星的直接通量。在孔径和分辨率匹配的条件下，用独立解检查内嵌光源和外部照明云体。 | 已完成可配置的瑞利连续谱及未分辨恒星点源。 |
| M19 · 非 LTE 偏振谱线 | 将非 LTE 布居引入 OH/CN 偏振系数，在局部统计平衡中使用相关跃迁处的照明辐射。独立检查自发发射和受激消光、LTE 极限与有限光深照明算例。第一阶段使用每个磁子能级组内的统计布居。 | 基于目录的偏振传输已支持给定布居和局部有限柱激发。 |
| M20 · 三维非局域分子激发 | 使用笛卡尔云体内交换的辐射求解共用的多能级布居。对比平板极限和有三维速度梯度的独立参考算例。在给定精度下检查平衡残差、JVP、VJP 和内存。 | 已完成开放笛卡尔云体的标量激发，并支持标量和塞曼相机。 |
| M21a · 用户光学表的偏振散射 | 通过 TOML 或原生数组加载表列吸收、散射和随角度变化的 Mueller 矩阵。以独立有限光深解检查 IQUV 和隐式导数，并单独检查守恒极限。 | 已实现标量消光下随机取向且镜面对称的颗粒系综。 |
| M21b · 随方向变化的尘埃传输与规模扩展 | 接受外部指定的对齐颗粒相矩阵与消光系数。检验偏振基底和线性化传输，并在更大云体上测量内存和角度收敛。 | 已实现互易电偶极张量，体积与恒星路径均按块生成。 |
| [M22 · 非局域 OH Zeeman 传输](#m22-oh) | 跟踪视线外密度变化经三维激发传至 Stokes V 的过程。核验 IQUV、磁场极性、前向切向响应与失败拒绝。 | 双能级合成云在匹配离散下通过独立对照。 |
| [M23 · CO 分辨率](#m23-co) | 固定孔径，比较三视角的两条谱线，分别加密能级、方向、频谱和空间网格。 | 独立对照已通过，空间加密仍未达标。 |

尘埃温度、成分、粒径分布或其演化，以及颗粒对齐由用户或选定外部模型提供。核心传输使用所得介质场和光学系数。可以选用现有的吸收与热发射平衡求解器。尘埃加热、颗粒演化、对齐和散射反馈之间的联合物理属于本传输路线图之外。[照明接口](../docs/forward.zh-CN.md#illumination-sources) · [散射存储](../docs/scattering_scalability.zh-CN.md)

M18a 解析回归采用两个波段的三成员星团，其中包括一个内嵌光源和两个外部光源。用独立体素求交检查直接辐射及其介质和光度导数。一个有限光深定向边界算例以闭式解检查可选的平衡求解器。斜向恒星和定向背景照亮一个笛卡尔散射体素，相机光深为 3.4。独立稠密相干矩阵求解检查该场景的 IQU 和投影导数。[直接辐射与边界检查](../tests/test_illumination.py) · [散射图像检查](../tests/test_scattering.py)

M18b 回归通过共享 CLI 运行双波段非均匀云体，读取外部尘埃光学表、随空间变化的边界面强度和外部恒星模型。它覆盖内嵌、前景、背景和孔径外光源。在 JAX 0.12.1 CPU FP64 上，独立衰减与像素测光给出低于峰值 $5\times10^{-16}$ 的相机误差，轴对齐和对齐的子像素视图均通过。同一算例检查相反视向中的定向辐束、光源与密度 JVP 及产物来源信息。另一个有限光深体素以六个角度纵标的闭式解验证散射 Stokes I、Q 及其对散射不透明度的响应。[TOML 和文件模式](../docs/forward.zh-CN.md#illumination-from-toml-and-model-files) · [工作流回归](../tests/test_illumination_workflow.py)

M19 使用同一个 TOML 和 CLI 接收外部能级数密度和局部逃逸概率解。局部速率平衡接受黑体占据数、各保留辐射跃迁的给定平均强度，或 M18 传播后的总标量连续谱。偏振相机采用每个磁子能级组内的统计布居，分别计算发射率与传播系数。M19 局部速率求解用有限的局部柱近似谱线俘获。[TOML 和输入约定](../docs/forward.zh-CN.md#non-lte-polarized-spectra)

CLI 回归使用固定版本的 OH 与 CN 光谱数据摘录，包含一个完全透明但自发发射非零的 OH 体素，以及速度混合的 CN 双线。独立参考投影偶极子，用 SciPy 仿射矩阵指数积分全 Stokes。第三个有限光深 CLI 算例使用独立连续谱射线和有界双能级求根，比较恒星照明、局部 OH 速率平衡、IQUV 和导数。[CLI 回归](../tests/test_nonlte_zeeman.py)

完整固定版本 OH 目录算例在双层云体中保留八个能级和 14 个跃迁。1667 MHz 的两个线心光深为 0.0427 和 0.1414，保留的远红外跃迁光深最高达 13.08。独立几何、SciPy 速率平衡和有序 Stokes 传输给出的平均强度相对差为 $1.12\times10^{-15}$，布居分数绝对差为 $5.55\times10^{-16}$，Stokes 差为各自峰值的 $2.94\times10^{-14}$。由光源光度到布居的 JVP 和投影 VJP 相对误差分别为 $8.59\times10^{-12}$ 和 $7.23\times10^{-13}$。[数值报告](results/nonlte_oh_illumination_report.json)

```sh
python benchmarks/nonlte_oh_illumination.py \
  --gas '/path/to/POLARIS/input/gas/oh@hfs.dat' \
  --zeeman '/path/to/POLARIS/input/gas/oh@hfs_zeeman.dat' \
  --report /tmp/jaxpolrt-oh-illumination.json
```

<a id="m20-validation-at-finite-optical-depth"></a>

### M20 有限光深验证

$2\times2\times3$ 的 CO 基准使用固定版本 RADMC-3D 气体目录的三个能级、16 个角度纵标和 81 个激发采样，世界坐标的三个轴均有速度梯度。CO(1–0) 和 CO(2–1) 的相机峰值光深分别为 6.06 和 14.80。与独立参考相比，布居最大绝对差为 $8.46\times10^{-12}$，平均占据数和绝对光谱的最大误差分别为峰值的 $2.80\times10^{-11}$ 和 $4.82\times10^{-11}$。速率最大相对残差为 $1.08\times10^{-11}$。[固定版本目录](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp) · [数值报告](results/nonlocal_cartesian_report.json)

独立参考逐体素与射线求交，并用 SciPy 求解耦合速率方程。布居、占据数和光谱中的最高 JVP 峰值归一化误差为 $2.68\times10^{-9}$，投影 VJP 的相对误差为 $1.19\times10^{-9}$。在一个体素中扰动丰度，另一个体素的布居分数导数为 $-5.74\times10^{-4}$，相对误差为 $2.54\times10^{-9}$。在匹配求积规则的宽盒极限下，与平板求解器比较，布居分数的最大绝对差为 $1.11\times10^{-16}$，光谱差在峰值的 $1.09\times10^{-15}$ 以内。[独立基准](nonlocal_cartesian.py)

报告单独记录编译和 CPU 预热后耗时。此基准的几何数组占 11,520 字节，编译器估算的临时缓冲区占 48,648 字节。辐射扫描按角度、谱线与射线批次分阶段执行。预计算几何仍为各个方向和目标保存填充路径，因此整云尺度的内存须单独测量。[求解器内存模型](../docs/nonlocal_cartesian.zh-CN.md#工作内存与规模扩展)

```sh
python benchmarks/nonlocal_cartesian.py \
  --co-catalog /path/to/molecule_co.inp --report /tmp/jaxpolrt-cartesian-co.json
```

教程使用与回归测试相同的仓库内生成器和 TOML，演示读取双视角归档、加密求积、与局部近似对照并对相机观测量求导。[可运行教程](../docs/tutorials/nonlocal-3d.zh-CN.md) · [求解器接口与方程](../docs/nonlocal_cartesian.zh-CN.md)

另一次计算对 M14 的 SI 场使用 $4^3$ CATS 裁剪 `36:40, 38:42, 24:28`，取原始体素间距 $2.41069\times10^{14}$ m、相对 H₂ 丰度 $10^{-4}$、三个 CO 能级、16 个角度纵标和 129 个激发采样。24 次迭代后收敛，最大相对平衡误差为 $2.40\times10^{-11}$。三个轴向相机的 CO(1–0) 峰值光深范围为 7.49–7.69，CO(2–1) 为 19.67–20.50。对应局部运行用四个体素作为逃逸长度，两条线的空间平均积分对比度分别增高 6.0%–7.5% 和 28.8%–30.4%。角度固定不变，激发采样增至 193 后，平均积分强度的相对变化不超过 $6.98\times10^{-11}$。在 193 个采样下，将角度纵标由 16 增至 48，两条线分别最多变化 0.21% 和 2.14%。这些比较使用相同的有限云体孔径和空间离散。[CATS 输入构建](#unified-cloud-workflow)

<a id="m21a-validation-for-tabulated-polarized-scattering"></a>

### M21a 表列偏振散射验证

有限光深基准使用一个非均匀的 $2^3$ 云体、8 个方向、一个方向偏离角度纵标的恒星和偏振边界光。相机峰值光深为 2.27。参考解将射线与体素面求交，在复数 Jones 相干矩阵形式下旋转并计算散射，用 SciPy 求解明确组装的离散方程。相机最大误差为各 Stokes 峰值的 $1.71\times10^{-10}$，包括线偏振转为圆偏振所产生的非零 V。分别扰动单体素吸收、散射、热源、恒星光度和物理相矩阵的混合。组合相机 JVP 的误差不超过各导数峰值的 $4.95\times10^{-10}$，五个投影 VJP 的最大相对误差为 $2.17\times10^{-10}$。[独立基准](mueller_cartesian.py) · [数值和资源报告](results/mueller_cartesian_report.json)

在匹配的采样下，相矩阵算子恢复紧凑笛卡尔瑞利结果，差异在各 Stokes 峰值的 $2.34\times10^{-10}$ 以内。各向同性照明的守恒瑞利算例保持单位强度，绝对误差在 $2.91\times10^{-11}$ 以内。非均匀云体基准的角积分偏差为 0.346%，方程残差为 $1.25\times10^{-11}$。单独的窄前向瓣回归会使过粗求积下的非物理解失效。这些检查分别量化物理可行性、守恒和离散方程精度。[求解器诊断](../docs/mueller_cartesian.zh-CN.md#angular-conservation-and-solver-residual) · [失败回归](../tests/test_mueller_workflow.py)

```sh
python -m pip install -e '.[prototype]'
python -m benchmarks.mueller_cartesian --report /tmp/jaxpolrt-mueller.json
```

报告分别记录追踪与编译、首次执行和 CPU 预热后的同步耗时。报告记录预计算路径数组占 3,216 字节、编译器估算的前向临时存储占 149,928 字节，以及整个基准的进程峰值 RSS。本试验在固定角度、空间和相表分辨率下与匹配的离散参考解对照。教程展示如何通过 TOML 或 CLI 加密角度求积。[可运行教程](../docs/tutorials/tabulated-mueller.zh-CN.md) · [工作内存模型](../docs/mueller_cartesian.zh-CN.md#working-memory-and-scaling)

将 M20 中相同的 $4^3$ CATS 裁剪通过表列散射 CLI 运行，使用 SI 密度、给定的尘埃温度、教程不透明度和背景点源。以体素宽度为单位，点源相对于裁剪网格的坐标为 $(1.27,2.4,5.3)$，设定谱光度为 $1.0\times10^{14}$ 和 $2.4\times10^{14}$ W Hz$^{-1}$。求积使用四个 Gauss–Legendre 极角节点和八个方位角。在 230 和 345 GHz，峰值光深分别为 $9.19\times10^{-4}$ 和 $1.64\times10^{-3}$，直接成像与解析柱衰减在 FP64 舍入误差内一致。该光学薄算例检查 MHD 输入与光源几何，有限光深由单独的参考算例覆盖。[CATS 输入构建](#unified-cloud-workflow) · [示例相矩阵表](../examples/mueller_scattering_scene.py)

<a id="m21b-validation-and-scaling"></a>

### M21b 验证和规模扩展

独立参考将各条射线与每个体素求交，并使用 SciPy 矩阵指数求解稠密全角度笛卡尔 Stokes 方程。$2^3$ 云体的相机峰值光深为 1.50，包含偏振边界照明和方向偏离角度纵标的恒星。相机最大误差为各 IQUV 峰值的 $1.65\times10^{-11}$。组合相机 JVP 误差不超过各导数峰值的 $5.53\times10^{-11}$，七个投影 VJP 的相对误差不超过 $2.80\times10^{-11}$。控制量包括颗粒基底和一个真空体素的加性密度扰动。守恒各向同性平衡的相机绝对误差在 $1.04\times10^{-11}$ 以内，解析二向色和双折射平板的误差在 $5.55\times10^{-16}$ 以内。双波段 CLI 还将直接恒星偏振与独立的有序 Jones 计算对照。[独立基准](aligned_cartesian.py) · [数值报告](results/aligned_cartesian_report.json) · [工作流回归](../tests/test_aligned_workflow.py)

基准强制一次线性求解失败，确认相机及其 JVP、VJP 均被标为无效。求解器通过缩放和倍增计算每个有限路径段的矩阵指数及其仿射源积分。无量纲路径段生成元的行和范数上限为 $2^{20}$。出现超过此上限的段积分时，无效状态会随传输传播。[求解器参考](../docs/aligned_dipole.zh-CN.md) · [失败报告](results/aligned_cartesian_report.json)

更大的有限光深云体使用平滑扭转的颗粒基底、恒星辐束、斜视相机和每块 32 个体素的路径处理。在 $12^3$ 个体素、16 个角度纵标下，峰值平均消光光深为 1.49，方程相对残差为 $1.07\times10^{-12}$。等效的漫射填充路径表占 6,635,520 字节，流式路径的单块占 13,056 字节。同一次前向计算的编译器临时内存估算为 10.82 MB，包含编译器和 JAX 运行时的进程峰值 RSS 为 493 MB。在 $8^3$ 网格和 8 个角度纵标下，值与梯度计算的临时内存估算为 3.64 MB，进程峰值 RSS 为 779 MB。[存储模型](../docs/scattering_scalability.zh-CN.md#取向颗粒求解器的流式路径) · [规模扩展报告](results/aligned_cloud_scaling_report.json)

固定 $8^3$ 空间分辨率，以 128 个角度纵标的结果为参考，相机各 IQUV 分量的最大峰值归一化差异从 8 方向的 15.38% 降至 32 方向的 0.91% 和 72 方向的 0.70%。四种求积规则的角积分能量偏差均低于 $1.2\times10^{-15}$。这些差异反映该光学模型和孔径下的角度加密效果。报告分别记录编译、首次执行、预热后耗时和进程 RSS。[规模扩展脚本](aligned_cloud_scaling.py) · [角度加密与内存结果](results/aligned_cloud_scaling_report.json)

```sh
python -m benchmarks.aligned_cartesian --report /tmp/aligned-reference.json
python -m benchmarks.aligned_cloud_scaling --size 12 --polar 2 --azimuth 8 --report /tmp/aligned-cloud-12.json
python -m benchmarks.aligned_cloud_scaling --size 8 --polar 8 --azimuth 16 --report /tmp/aligned-cloud-128.json
python -m benchmarks.aligned_cloud_scaling --size 8 --polar 2 --azimuth 4 --gradient --report /tmp/aligned-gradient.json
```

一个 $8^3$ CATS 裁剪 `34:42, 36:44, 22:30` 以原生场景数组给定光学参数，通过同一 CLI 运行。给定的颗粒对称轴沿 MHD 磁场。设定的 230 GHz 模型具有 $1.41\times10^{-3}$ 的峰值平均消光光深、$4.40\times10^{-16}$ 的相对残差，并给出有限的偏振 IQUV 图像。这项检查覆盖光学薄 MHD 工作流。合成云体提供有限光深对照。[CATS 输入构建](#unified-cloud-workflow) · [对齐颗粒教程](../docs/tutorials/aligned-dipole.zh-CN.md)

<a id="m22-oh"></a>
### M22 三维非局域激发和 OH Zeeman 光谱

[运行教程](../docs/tutorials/oh-nonlocal.zh-CN.md) · [独立参考实现](oh_nonlocal_reference.py) · [数值报告](results/oh_nonlocal_report.json) · [谱图](results/oh_nonlocal.png) · [角度加密](results/oh_nonlocal_angles.json)

**匹配离散的对照。** 两个求解器读取同一 2×2×3 合成云，使用 12 个方向、81 个激发采样和 51 个相机谱道。参考解逐体素求交，独立构造碰撞和辐射速率，用 SciPy 联立求解所有布居。相机从这些布居出发，以 `wofz` 计算吸收和色散，投影球基偶极子，在每个体素对含自发辐射源的 5×5 增广矩阵做指数传播。最后从绝对光谱扣除边界。未使用 JAXPolRT 的路径、布居或相机系数。[M20 参考方程](nonlocal_cartesian.py) · [偶极强度归一化](polaris_normalization.zh-CN.md) · [Lankhaar 与 Teague 2023，附录 A](https://doi.org/10.1051/0004-6361/202345840)

采用 [POLARIS 固定版本](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas) OH 超精细跃迁 3 的谱线常数。两母能级的 Landé 因子相同，每个磁分支内各分量的频移相同。参考解可直接按三个单位面积分支投影。该检查针对双能级、给定碰撞率、未分裂标量激发及统计磁子能级布居。没有运行 POLARIS 可执行程序，也未检验真实 OH 多能级泵浦。

JAX 0.12.1 CPU FP64 下，参考峰值光深为 2.54048。12 次迭代后，最大相对平衡残差为 1.78×10⁻¹⁴。全盒布居分数的最大绝对差为 1.07×10⁻¹⁴，光子占据数的峰值归一化误差为 8.10×10⁻¹³。四个像素和全部谱道按各 Stokes 分量自身的参考峰值归一化，I、Q、U、V 的最大误差分别为 3.78、3.09、2.80、3.85 × 10⁻¹²。另用纯纵向场检查反号时 I 不变、V 反号，并检查零场 Q、U、V 消失。

**视线外响应。** 相机像素 (0,0) 穿过世界列 (1,0,z)。将世界体素 (0,0,1) 的密度乘以 s，整盒重算。s 从 1 变为 1.01 时，V 差谱绝对峰值为 4.325×10⁻²⁷ W m⁻² Hz⁻¹ sr⁻¹，占基准 V 峰值的 0.01872%。差谱与独立解的最大差除以独立差谱峰值为 1.99×10⁻¹⁰。在 s = 1 处用前向 JVP 检查局部斜率，独立中心差分步长从 0.002 减到 0.001 时相对变化为 3.02×10⁻⁷，JVP 与细步长结果相差 1.01×10⁻⁷。局域逃逸长度取一个体素边长，基准 V 非零，有限变化与切向响应均为零。

[整体验收测试](../tests/test_oh_nonlocal.py)要求布居绝对误差不超过 10⁻⁸，各 Stokes 分量的峰值归一误差不超过 10⁻⁷，非零差谱和前向切向响应的误差分别不超过各自峰值的 10⁻⁵。另检查 CLI 绝对光谱、对比度和边界之间的关系，并将最大迭代数设为 1 验证未收敛时拒绝写入。

**角度分辨率。** 固定云、频率网格和相机，只增加标量激发的方向数。下表针对同一像素的原始 V、有限差谱 ΔV 和切向响应 dV/ds。每列取与 6144 方向谱的最大绝对差，除以该量在 6144 方向下的绝对峰值。最后一次从 3072 加密到 6144 时，ΔV 与 dV/ds 分别变化 0.089% 和 0.089%。最细网格用作本组对照，仍有离散误差。

| 方向数 | V 谱差异 | ΔV 谱差异 | dV/ds 谱差异 |
| ---: | ---: | ---: | ---: |
| 12 | 1.145% | 38.957% | 39.010% |
| 48 | 0.271% | 13.554% | 13.563% |
| 96 | 0.400% | 2.133% | 2.152% |
| 192 | 0.025% | 2.415% | 2.417% |
| 384 | 0.021% | 1.195% | 1.198% |
| 768 | 0.013% | 0.757% | 0.756% |
| 1536 | 0.013% | 0.414% | 0.414% |
| 3072 | 0.007% | 0.089% | 0.089% |

在 6144 个方向下，ΔV 峰值为原 V 峰值的 0.01857%。12 个方向可用于独立实现的回归对照，但会明显改变微弱差谱的形状。此实验没有检查空间或频率的连续极限。

在仓库根目录安装 `.[test,prototype]` 后运行。角度加密可单独运行，耗时较长。

```sh
python -m benchmarks.oh_nonlocal \
  --report benchmarks/results/local/oh_nonlocal_report.json \
  --arrays benchmarks/results/local/oh_nonlocal.npz
python -m benchmarks.plot_oh_nonlocal \
  --arrays benchmarks/results/local/oh_nonlocal.npz \
  --output benchmarks/results/local/oh_nonlocal.png
python -m benchmarks.oh_nonlocal_angles --report benchmarks/results/local/oh_nonlocal_angles.json
python -m pytest -q tests/test_oh_nonlocal.py
```

<a id="m23-co"></a>

### M23 固定孔径的 CO 分辨率检验

[三视角教程](../docs/tutorials/cats-co.zh-CN.md) · [独立解](results/cats_co_reference.json) · [加密报告](results/cats_co_report.json) · [能级图](results/cats_co_levels.png) · [空间图](results/cats_co_spatial_cats.png) · [局域逃逸图](results/cats_co_closure_cats.png) · [空间误差分解](cats_co_spatial.zh-CN.md) · [体素求积与表层细分](cats_co_p0.zh-CN.md) · [表层参考解与多层细分](cats_co_layers.zh-CN.md) · [深层与气体分辨率对照](cats_co_depth.zh-CN.md) · [规模、科学精度与硬件开销](cats_co_scale.zh-CN.md) · [速度结构与参考软件测试规模](cats_co_velocity.zh-CN.md) · [有序分组与有界速度压缩](cats_co_groups.zh-CN.md) · [角度与空间误差交互](cats_co_angular.zh-CN.md) · [任意斜向体积求积](cats_co_oblique.zh-CN.md) · [紧凑斜向路径](cats_co_oblique_compact.zh-CN.md)

**固定物理区域。** 采用[仓库附带的 CATS 裁剪块及其引用](../examples/data/README.zh-CN.md#cats-cho-eno-裁剪块)，来自 Cho-ENO `b1p.1/t_900` 快照，三轴均取 `120:136`。立方体边长为 0.125 pc，辐射边界开放。气温 10 K，CO/H₂ 为 10⁻⁴，给定微湍流标准差 85 m/s。M20 使用更小的物理孔径和不同的温度模型。两次裁剪的结果无法用于判断空间收敛。

**同离散的独立对照。** [SciPy 计算](cats_co_reference.py)共用 SI 输入和[固定版本气体谱表](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp)，逐体素求交，按 [M20 参考方程](nonlocal_cartesian.py)独立求出整盒布居，再沿世界坐标三个正方向逐层传播两条谱线。退行视线为 −x、−y 和 −z。此处使用 RADMC-3D 提供的谱表，未调用其可执行程序。4³ 对照采用三个能级、4×4 个方向、65 个激发采样和 129 个相机谱道。CO(1–0) 与 CO(2–1) 的峰值光深分别为 19.81–26.52 与 35.78–47.57。布居分数的最大绝对差为 1.74×10⁻¹¹。全部像素和谱道的对比度最大误差为对应谱线和视角峰值的 1.14×10⁻¹⁰。将 CO 丰度在基准值两侧分别改变 0.2% 和 0.1%，每次独立重算布居和光谱。两组中心差分相差至多 1.51×10⁻⁶，前向导数与细步长差分的最大相对差为 5.03×10⁻⁷。

**观测量与判据。** 将扣除背景的比强度沿退行速度（m/s）积分得到 W。给全云 CO 丰度乘以 s，在 s = 1 处用前向 JVP 求 dW/ds。[误差计算](cats_co_metrics.py)先按面积平均到对齐的 4×4 像素，再逐视角、逐谱线比较。相对变化以加密前的解为分母。每个序列用第一幅图的绝对峰值的 1% 固定亮区掩码。暗区另报绝对差，没有暗像素时记为 null。响应差异为两幅响应图最大绝对差除以加密前响应的绝对峰值。连续两次加密中，每个视角和每条线均需满足均值变化小于 1%、亮区相对差 P95 小于 3%、响应变化小于 3%。即使速率方程收敛，未达标项仍留在报告里。此处衡量本场景对离散的敏感性，不能推出连续极限的精确误差。

下表各列取两条谱线、三个视角中的最大值。

| 加密项 | 均值变化 | 亮区 P95 | 响应变化 |
| --- | ---: | ---: | ---: |
| 能级 3 → 6 | 12.455% | 12.982% | 9.059% |
| 能级 6 → 9 | 9.4e-05% | 0.00012% | 0.00018% |
| 能级 9 → 12 | 1.8e-11% | 2e-11% | 1.2e-11% |
| 方向 16 → 48 | 1.778% | 4.515% | 1.516% |
| 方向 48 → 96 | 2.399% | 3.627% | 2.116% |
| 方向 96 → 192 | 1.312% | 1.984% | 1.643% |
| 方向 192 → 384 | 0.373% | 0.807% | 0.580% |
| 方向 384 → 768 | 0.064% | 0.161% | 0.178% |
| 激发采样 49 → 97 | 0.00072% | 0.0042% | 0.026% |
| 激发采样 97 → 193 | 1.9e-07% | 1.6e-06% | 9.2e-06% |
| 相机谱道 65 → 129 | 0.00042% | 0.0065% | 0.047% |
| 相机谱道 129 → 257 | 1.5e-08% | 7.7e-08% | 1.3e-06% |
| CATS 4³ → 8³ | 9.878% | 17.310% | 23.011% |
| CATS 8³ → 16³ | 6.642% | 9.706% | 10.654% |
| 光滑云 4³ → 8³ | 5.254% | 7.213% | 6.811% |
| 光滑云 8³ → 16³ | 4.250% | 4.825% | 10.213% |

**如何解读。** 在 4³ 网格，能级从 3 增至 6 时，三个视角的 CO(2–1) 视场平均 W 提高 12.20%–12.45%，从 6 增至 9 时变化小于 0.0001%。只比较各组共同的两条线。方向数从 96 加密到 192 时，均值仍变化 1.31%。再加密到 384 和 768 后，连续两步达到上述目标。对本次 4³ 模型，作定量比较可从 6 能级、384 个方向、97 个激发采样和 129 个相机谱道起步，在自己的云体上重新检验。示例默认的 96 个方向用于快速演示。 独立对照用于核查算法，加密比较用于选择起始分辨率。速度积分收敛也不能保证线型细节已经解析。

**空间限制。** [场景生成器](../examples/cats_co_scene.py)保持质量、动量和质量加权的三个速度对角二阶矩。未分辨运动按高斯展宽处理，忽略交叉协方差与子格内部沿视线的顺序。光滑对照对同一个连续场求精确单元矩。取 rᵢ ∈ [−1,1]，ρ/ρ₀ = ∏ᵢ(1 + aᵢrᵢ)，a = (0.35, −0.25, 0.20)，vᵢ = gᵢrᵢ，g = (160, −100, 200) m/s。两种云的空间加密均固定 6 个能级、16 个方向和 65 个激发采样，检验较粗角度规则下的空间敏感性。两种云都未通过连续两步的空间判据。CATS 的 8³ → 16³ 比较仍有 6.64% 的最大均值变化，且 16³ 已是所用模拟的原生网格。这些结果只支持说明粗化影响，不能声称整云空间收敛。提高模拟分辨率需要同一物理体积上有更细的信息。对原始数组插值无法恢复缺失的细节。

**局域逃逸对照。** 逃逸长度固定为盒子边长。局域速率采用三个对角速度方差的均值，非局域射线和两种相机均使用沿方向投影的方差。与 4³、6 能级、96 方向非局域模型相比，局域解的 CO(2–1) 视场平均 W 高 28.66%–30.53%。在同一基准云上，改用 768 方向作对照时，局域解仍高 29.84%–31.68%。降低丰度到 10⁻⁵ 后差异为 52.70%–55.86%。另一组取 20 K、密度减半、已解析速度及子网格速度标准差均乘以 0.75，微湍流标准差保持 85 m/s，差异为 52.23%–58.29%。后一组同时改变了多个条件。这些数字只适用于所列近似、孔径和分辨率。

**复跑。** 按教程生成 `build/cats_co/cloud.npz` 并校验谱表，安装 `.[test,prototype]`。[离线热平衡测试](../tests/test_cats_co.py)使用教学用双能级谱表和等温黑体入射场。以下命令还会核验非均匀云体并运行加密研究。最后一条命令用时较长，可追加 `--series levels camera` 等参数选择子集。输出 NPZ 数组依次按视角、跃迁、相机 x 和 y 排列。键名后缀 `_w` 和 `_dw` 分别表示 W 及其丰度响应。

```sh
python -m pytest -q tests/test_cats_co.py
jaxpolrt forward --config examples/cats_co.toml \
  --set lines.co.levels=3 --set lines.co.nonlocal_excitation.channels=65 \
  --set lines.co.nonlocal_excitation.polar_order=4 \
  --set lines.co.nonlocal_excitation.azimuth_count=4 \
  --set 'run.output="../build/cats_co/anchor.npz"'
python -m benchmarks.cats_co_reference --co-catalog build/cats_co/molecule_co.inp \
  --products build/cats_co/anchor.npz --response \
  --report benchmarks/results/local/cats_co_reference.json
python -m benchmarks.cats_co --output-dir benchmarks/results/local/cats-co
```

在各里程碑中，以匹配的数值精度追踪空间、角度和频谱收敛以及工作内存与运行时间。按需对射线或谱道分块，并比较分块与未分块结果。在相同误差容限下单独测量 GPU 表现。支持的网格和散射模型应随项目所需观测量的变化而扩展。[RADMC-3D 能力](https://www.ita.uni-heidelberg.de/~dullemond/software/radmc-3d/manual_radmc3d/introduction.html) · [POLARIS 能力](https://github.com/polaris-MCRT/POLARIS#readme)

可以用前向模型研究磁场的可测性。在选定的密度、深度或速度范围中扰动磁场，测量原生带符号的 Stokes V 及尘埃 Q/U 变化。将得到的响应与模拟磁场对照，并比较不同视角的几何抵消。[原始科学目标](#evidence-still-needed-for-the-original-science-objective)

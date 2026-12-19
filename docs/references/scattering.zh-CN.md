# 偏振散射的方程与参考算例

[English](scattering.md) · 简体中文

文献中的矢量辐射传输方程分别描述消光、热发射与入射辐射的角度再分配。JAXPolRT 沿光子传播方向用距离积分，消光和散射系数的单位为每米，在各频率上用确定性求积计算角积分。 [Yang & Wang (2026)，§§2.1–2.2](https://doi.org/10.1093/mnras/stag2002) · [所用版本的式 (7)–(10)](https://arxiv.org/abs/2512.01283v2)

## 电偶极与角平均

电偶极近似下，散射场来自感应偶极在垂直于出射方向的平面上的投影。记 $E$ 的两列为沿 $\hat k$ 传播的光线在天球平面上的正交单位基，取 $e_y=\hat k\times e_x$。按代码的 Stokes 约定，天球平面相干矩阵 $C$ 及其在世界坐标下的角平均 $M$ 为

$$
C=\frac12\begin{pmatrix} I+Q & U-iV\\ U+iV & I-Q\end{pmatrix},
\qquad M=\frac{1}{4\pi}\int E C E^{\mathsf T}\,d\Omega.
$$

因此，角积分后谱通量为 $F$ 的无偏振光束对 $M$ 的贡献为 $F P_{\hat k}/(8\pi)$，其中 $P_{\hat k}=EE^{\mathsf T}=\mathbf 1-\hat k\hat k^{\mathsf T}$。这给出了 `rayleigh_point_source_moments` 的归一化。 [Bohren & Huffman，第 5 章](https://doi.org/10.1002/9783527618156.ch5) · [Hovenier、van der Mee 与 Domke (2004)，第 1 章](https://doi.org/10.1007/978-1-4020-2856-4_1) · [笛卡尔辐射矩](../../jaxpolrt/rayleigh_cartesian.py)

项目使用按质量归一化的 Jones 张量 $T_c$，各通道非相干叠加。由 $\int P_{\hat k}\,d\Omega=(8\pi/3)\mathbf 1$ 可推出归一化系数。沿各出射方向将世界坐标中的发射张量 $J$ 投影为 $E^{\mathsf T} J E$，其迹对全部出射方向的积分，恰好等于散射损耗张量 $D$ 从入射场移除的总强度。

$$
J=\frac{3\rho}{2}\sum_c T_c M T_c^\dagger,\qquad
D=\rho\sum_c T_c^\dagger T_c,\qquad
\int\mathrm{tr}(E^{\mathsf T} J E)\,d\Omega=4\pi\,\mathrm{tr}(DM).
$$

各向同性黑体辐射满足 $M=B_\nu\mathbf 1/3$。在此模型中，各方向均达到平衡要求 $\sum_c T_c T_c^\dagger=\sum_c T_c^\dagger T_c$。用户给出光学张量和颗粒坐标架。定向颗粒求解器以厄米矩阵 $M$ 的九个实自由度为未知量。 [随机介质的 Jones 混合，Kim、Mandel 与 Wolf (1987)](https://doi.org/10.1364/JOSAA.4.000433) · [scattering_coherency](../../jaxpolrt/aligned_optics.py) · [solve_aligned_cartesian](../../jaxpolrt/aligned_cartesian.py) · [光学假设](../aligned_dipole.zh-CN.md)

对单一各向同性通道 $T=\sqrt{\kappa_{\rm sca}}\,\mathbf 1$ 和无偏振入射，只需实对称矩阵的六个独立分量。将上述光束投影到 $+z$ 方向，每单位入射强度和入射立体角的 Stokes 散射源项为

$$
\frac{3\rho\kappa_{\rm sca}}{16\pi}
(1+k_z^2,\ k_y^2-k_x^2,\ -2k_xk_y,\ 0)^{\mathsf T}.
$$

给定入射场时，源项函数直接对上式求和。笛卡尔多次散射求解器在体素中心采样辐射场。轴对称平板取单元平均，采用 $Q=I_\theta-I_\phi$ 以及 $M=\mathrm{diag}(H,H,Z)$ 中的两个独立矩。这些离散方式由项目选择。 [平行平板传输，Hovenier 等，第 3 章](https://doi.org/10.1007/978-1-4020-2856-4_3) · [给定入射场](../../jaxpolrt/scattering.py) · [笛卡尔求解器](../../jaxpolrt/rayleigh_cartesian.py) · [平板求解器](../../jaxpolrt/rayleigh_slab.py)

## Mueller 表散射

对于随机取向、具有镜像对称性的粒子集合，表格以垂直散射平面的方向为正 $Q$。无量纲相矩阵 $P(\mu)$ 满足 $\tfrac12\int_{-1}^{1}P_{11}(\mu)\,d\mu=1$。从入射天球基到出射天球基的算子为 $R(-\psi_{\rm out})P R(\psi_{\rm in})$，被动旋转时 $Q+iU\mapsto e^{-2i\psi}(Q+iU)$。代码对 $\mu$ 的分段线性插值精确积分以检验归一化，在体积求解中另用离散角度求积。 [单次散射，Hovenier 等，第 2 章](https://doi.org/10.1007/978-1-4020-2856-4_2) · [基底旋转](../../jaxpolrt/mueller_phase.py) · [体积求解](../../jaxpolrt/mueller_cartesian.py)

各角度的相矩阵应能表示为 Jones 映射的非相干混合。相应的 $C$ 上的线性映射具有完全正性，当且仅当其 Choi 矩阵半正定。对含六个独立元素的表格，检验可化为分别检查两个分块的较小特征值。其解析表达式和端点约定来自项目所采用的基底。 [Choi (1975)](https://doi.org/10.1016/0024-3795(75)90075-0) · [分块公式](../mueller_cartesian.zh-CN.md#支持的矩阵类型) · [validate_mueller_table](../../jaxpolrt/illumination_input.py)

## 参考算例的来源

| 算例 | 对照依据 |
| --- | --- |
| 倾斜盘 | 当投影长轴沿 $+x$ 时，文献中的单次散射偏振率给出 $Q/I=-\sin^2 i/(2+\sin^2 i)$。代码还对倾角曲线求导。 [Yang 等 (2016)](https://doi.org/10.1093/mnras/stv2633) · [Yang & Wang，式 (13)](https://arxiv.org/abs/2512.01283v2) · [环积分](../../benchmarks/kratos_scattering.py) |
| 分层平板 | 项目设定分层和边界照明。独立方位角求积与矩阵指数在固定角度节点下求解连续深度问题。另用 76 位十进制计算检验近保守散射极限的微弱导数。 [平板](../../benchmarks/rayleigh_slab.py) · [笛卡尔平板](../../benchmarks/cartesian_rayleigh_slab.py) · [高精度参考](../../benchmarks/scattering_decimal_audit.py) |
| 真空边界平板与有限高斯圆柱 | 外部对照使用多组蒙特卡洛随机种子。圆柱沿用 Yang & Wang §3.1 的密度轮廓、30 K 和 870 µm，在这里采用有限真空边界、Rayleigh 颗粒和 0.5 的反照率。 [论文](https://doi.org/10.1093/mnras/stag2002) · [锁定版本的 RADMC-3D](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5) · [平板](../../benchmarks/radmc_rayleigh_slab.py) · [圆柱](../../benchmarks/gaussian_cylinder.py) |
| 表格模型和定向颗粒云 | 采用合成的光学模型、偏振照明和恒星。独立 SciPy 稠密系统在相同角度节点下检验 Stokes 场、切线和伴随投影。定向颗粒云另有角分辨率加密检验。 [Mueller](../../benchmarks/mueller_cartesian.py) · [定向颗粒](../../benchmarks/aligned_cartesian.py) · [加密](../../benchmarks/aligned_cloud_scaling.py) |

# 分子谱线与激发

[English](excitation.md) · 简体中文

## 从能级布居到光谱

设 $n_l,n_u$ 为能级数密度，$r=g_u/g_l$ 为统计权重比，$\nu_0$ 为跃迁频率。将归一化线型对频率积分，再用爱因斯坦关系消去 $B_{ul}$ 和 $B_{lu}$，可得未分裂谱线的消光与发射系数。

$$
\int\alpha_\nu\,d\nu=\frac{A_{ul}c^2}{8\pi\nu_0^2}(r n_l-n_u),
\qquad
\int j_\nu\,d\nu=\frac{h\nu_0 A_{ul}}{4\pi}n_u.
$$

`population_line_coefficients` 保留上述表达式的符号。在 LTE 下，`lte_line_integrated_extinction` 对输入的全部能级归一化玻尔兹曼权重，并用 $r n_l[-\operatorname{expm1}(-h\nu_0/k_BT)]$ 计算布居差。采用光谱目录中的跃迁频率，可减轻能级数值舍入对小能级差的影响。`gaussian_doppler_offsets` 使用的高斯标准差 $\sigma_\nu$ 等于论文中 $1/e$ 半宽除以 $\sqrt{2}$。 [van der Tak 等 2007，式 7–11](https://arxiv.org/pdf/0704.0155#page=3) · [谱线系数和线型](../../jaxpolrt/molecular.py) · [二能级与高斯线翼检验](../../tests/test_molecular.py)

## 跃迁速率与局域近似

含分子的体素满足稳态方程 $\sum_{j\ne i}(f_j P_{ji}-f_i P_{ij})=0$ 和归一化条件 $\sum_i f_i=1$。对碰撞伙伴 $p$，`downward_collision_rates` 按 $C_{ul}=\sum_p n_p k^{(p)}_{ul}(T)$ 计算下跃迁速率。代码在温度表内线性插值，超出范围时沿用端点值，实际应用应核查温度覆盖范围。上跃迁速率由目录能级和细致平衡给出，即 $C_{lu}=r C_{ul}\exp[-(E_u-E_l)/(k_BT)]$。 [van der Tak 等 2007，式 4、6、12–15](https://doi.org/10.1051/0004-6361:20066820) · [速率构造](../../jaxpolrt/excitation.py)

`solve_escape_probability` 使用给定的速度相干长度 $L$、柱密度 $N=n_{\rm mol}L$ 和速度标准差 $\sigma_v$。线心光深与逃逸概率为

$$
\tau_0=\frac{A_{ul} c^3 N}{8\pi\nu_0^3\sqrt{2\pi}\,\sigma_v}(r f_l-f_u),
\qquad
\beta=\frac{1-e^{-\tau_0}}{\tau_0}.
$$

本实现将式 18 的大速度梯度（LVG）逃逸因子与式 21 的有限柱密度结合，取 $\mathrm{FWHM}=\sqrt{8\ln 2}\,\sigma_v$。JAXPolRT 单独指定 $L$，它与观测射线的路径长度相互独立。对于入射光子占据数 $n_{\rm bg}$，下跃迁和上跃迁的有效辐射速率分别为 $\beta A_{ul}(1+n_{\rm bg})$ 和 $\beta r A_{ul}n_{\rm bg}$。此局域近似忽略体素间的谱线光子交换。 [van der Tak 等 2007，式 17–21](https://arxiv.org/pdf/0704.0155#page=4) · [CATS CO 与逃逸长度敏感性](../../benchmarks/co_nonlte.py) · [独立局域解](../../benchmarks/co_reference.py)

## 非局域输运与微分

`solve_nonlocal_slab` 和 `solve_nonlocal_cartesian` 对完全重分布的标量谱线采用对角加速 Lambda 迭代。每次更新解析处理本体素的发射贡献，并使用其他体素传播来的入射辐射。JAXPolRT 对平板射线或体素中心弦上的各常系数段积分。这里的 $(1-e^{-\tau})/\tau$ 是给定频率和方向下沿一段路径的精确平均透射率。三维中心弦方案在每个方向仅采样一个冲击参数。 [Rybicki 与 Hummer 1991，式 1.2 和多能级方法](https://articles.adsabs.harvard.edu/pdf/1991A%26A...245..171R) · [平板](../../jaxpolrt/nonlocal_excitation.py) · [笛卡尔求解器](../../jaxpolrt/nonlocal_cartesian.py) · [弦积分](../../jaxpolrt/nonlocal_transport.py) · [推导](../nonlocal_cartesian.zh-CN.md#辐射和统计平衡)

收敛后，对归一化速率方程的残差 $F$，切线满足 $F_f\dot f=-F_\theta\dot\theta$，伴随使用转置系统。非局域求解器使用无矩阵 GMRES，分别检查两套线性方程的残差。项目构造了九层 CO 平板和带速度梯度的 $2\times2\times3$ 云，以独立的 SciPy 求根检验耦合激发。 [Saad 与 Schultz 1986，GMRES](https://doi.org/10.1137/0907058) · [JAX 隐式求根微分](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_root.html) · [平板基准](../../benchmarks/nonlocal_co.py) · [笛卡尔基准](../../benchmarks/nonlocal_cartesian.py)

## 碰撞数据来源

LAMDA 读取器把速率系数从 cm³/s 换算为 m³/s。复现对照时，应同时核对文件哈希与碰撞伙伴比例。 [Schöier 等 2005，LAMDA](https://doi.org/10.1051/0004-6361:20041729) · [目录读取器](../../jaxpolrt/catalogs.py)

| 算例 | 速率来源与适用范围 |
| --- | --- |
| CO 局域、平板及笛卡尔基准 | RADMC-3D 文件标注仲氢和正氢的速率来自 Flower 和 Wernli 等，并含外推值。SHA-256 前缀为 `dff14afbae7e`。 [固定版本 CO 文件](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp#L95) · [Flower 2001](https://doi.org/10.1088/0953-4075/34/13/315) · [Wernli 等 2006](https://doi.org/10.1051/0004-6361:20053919) |
| LOC 的 CO 碰撞读取与热平衡核查 | 所用公开 LAMDA 文件的 SHA-256 前缀为 `04911ae0eda8`。两种氢分子的速率均来自 Yang 等。 [CO 数据](https://home.strw.leidenuniv.nl/~moldata/CO.html) · [Yang 等 2010](https://doi.org/10.1088/0004-637X/718/2/1062) · [完整哈希与检验](../../benchmarks/results/loc_reference_checks_report.json) |
| 给定连续谱泵浦的 OH | 八能级基准使用 POLARIS 超精细结构文件。文件头还注明部分数据来自 Offer 的私人通信，复现速率表需要该文件。 [固定版本 OH 文件](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs.dat#L133) · [Offer 等 1994](https://doi.org/10.1063/1.466950) · [照明下的 OH 基准](../../benchmarks/nonlte_oh_illumination.py) |

LOC 复算采用交给相机时捕获的布居。对齐整数谱道位移、线宽查表和线型截断，可在固定布居下检验相机。三维耦合激发由上文独立的笛卡尔求根另行检验。 [Juvela 2020，LOC](https://doi.org/10.1051/0004-6361/202039456) · [固定版本快照逻辑](https://github.com/mjuvela/LOC/blob/4fec8e76f0545ad14ec7760c4c1494e27e20d948/LOC_OT.py#L3653-L3669) · [CO–LOC 核查](../../benchmarks/scientific_review.zh-CN.md#co-loc-reference-audit)

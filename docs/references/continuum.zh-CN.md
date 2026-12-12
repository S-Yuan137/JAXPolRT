# 尘埃热辐射与照明

[English](continuum.md) · 简体中文

## 从不透明度到偏振发射

密度和不透明度应采用相同的质量基准。若表格按单位尘埃质量给出不透明度，而模型输入总质量密度，则需将表值乘以尘埃质量分数。单位换算为 $1\,\mathrm{cm^2\,g^{-1}}=0.1\,\mathrm{m^2\,kg^{-1}}$。记 $x=h\nu/(kT)$，`planck_nu` 以 SI 单位计算 $B_\nu=(2kT\nu^2/c^2)x/(\exp x-1)$。`planck_nu_difference` 对普朗克函数差做解析分解，以保留微小温差的辐射信号。 [Dullemond，《Radiative Transfer in Astrophysics》式 (2.35)](https://www.ita.uni-heidelberg.de/~dullemond/lectures/radtrans_2012/Chapter_2.pdf) · [尘埃模块](../../jaxpolrt/dust.py)

对非零磁场，$\gamma$ 是磁场与天球平面的夹角，$\chi$ 是投影磁场在相机基底中从 $+x$ 向 $+y$ 量取的位置角。电矢量与投影磁场垂直，由此得出下式中的负号。

$$
\eta_I=\rho\kappa_I,\qquad
\eta_Q+i\eta_U=-\rho f\kappa_P\cos^2\gamma\,e^{2i\chi}
=-\rho f\kappa_P\frac{(B_x+iB_y)^2}{|\mathbf B|^2}.
$$

这里的方向因子对应 Planck 合作组偏振发射公式转换到相机基底后的形式。原文式 (5) 还对总强度作倾角修正。JAXPolRT 采用指定的 $\kappa_I$ 和对齐效率 $f$，强度系数不自动加入此项修正。恰好零磁场时，代码约定偏振发射和对磁场的切线均为零。在正密度、正温度且 $f\kappa_P\ne0$ 固定时，沿不同方向趋于零场的极限不同。 [Planck intermediate results XX，第 3.2 节与附录 B 式 (B.8)–(B.10)](https://arxiv.org/abs/1405.0872v3) · [方向极限压力测试](../../benchmarks/scientific_stress.py)

`thermal_dust_coefficients` 用 $\mathbf j=\mathbf K(B_\nu,0,0,0)^{\mathsf T}$ 满足局域热力学平衡条件。两个线偏振本征模的光深为 $\rho(\kappa_I\pm f\kappa_P\cos^2\gamma)\Delta s$。取 $\kappa_I\geq |f\kappa_P|$ 可保证任意倾角下均无增益。`render_thermal_dust` 按深度顺序传播本征模。`_isothermal_slab` 将 $+Q$ 取在不透明度较大的模式方向，用 Kratos-polrad 式 (16) 检验零背景等温平板的 $Q/I$。 [基尔霍夫定律，式 (3.9)–(3.11)](https://www.ita.uni-heidelberg.de/~dullemond/lectures/radtrans_2012/Chapter_3.pdf) · [Yang 与 Wang，第 3.3 节](https://arxiv.org/abs/2512.01283v2) · [平板解析解](../../benchmarks/kratos_reference.py) · [尘埃回归测试](../../tests/test_dust.py)

## 可选的热平衡计算

每个体素采用单一温度时，按频率离散吸收与发射功率的平衡式。$H$ 为可选的单位质量外加热功率，单位 W/kg。

$$
4\pi\sum_b \Delta\nu_b\,\kappa_{\mathrm{abs},b}
\left[B_{\nu_b}(T)-J_{\nu_b}\right]=H,\qquad
J_\nu=\frac{1}{4\pi}\int I_\nu\,d\Omega .
$$

`solve_dust_equilibrium` 使用开放边界射线，求解吸收与热发射。入射强度可随频率和传播方向变化。散射工作流以给定的温度和对齐参数为输入。 [Steinacker、Baes 与 Gordon（2013）式 (11)–(13)](https://arxiv.org/abs/1303.4998v2) · [Bjorkman 与 Wood（2001）发射功率式 (3)–(4)](https://doi.org/10.1086/321336) · [Python 接口](../forward.zh-CN.md#equilibrium-temperatures-and-populations)

本项目在体素中心离散射线，局域源函数对每条射线强度的响应为 $1-\exp(-\tau_{\rm first})$，因此 $\log T$ 的对角修正使用 $\exp(-\tau_{\rm first})$ 的角平均值对普朗克函数的斜率加权。单体素、单频且 $H=0$ 时可得 $B_\nu=\sum_a w_a e^{-\tau_a} I_{\nu,a}^{\rm in}/\sum_a w_a e^{-\tau_a}$。测试对该恒等式求导，并检查透射率下溢时能否报告求解失败。 [局域算子的原理，式 (4.49)](https://www.ita.uni-heidelberg.de/~dullemond/lectures/radtrans_2012/Chapter_4.pdf) · [求解器](../../jaxpolrt/dust_equilibrium.py) · [定向入射](../../tests/test_illumination.py) · [光学厚体素](../../tests/test_dust_equilibrium_thick.py)

## 直射光源和弥漫边界

对未分辨的各向同性黑体，`blackbody_spectral_luminosity` 将表面通量 $\pi B_\nu$ 在 $4\pi R^2$ 上积分。输入光度表采用相同的 W/Hz 单位。`point_source_flux` 和 `point_source_mean_intensity` 将几何稀释与标量消光结合起来。

$$
F_{\nu,s}=\frac{L_{\nu,s}}{4\pi r_s^2}\exp\left[-\sum_j \rho_j\kappa_{\mathrm{ext},\nu,j}\Delta s_j\right],
\qquad J_{\nu,\mathrm{direct}}=\frac{1}{4\pi}\sum_s F_{\nu,s}.
$$

几何稀释采用光源到体素中心的完整距离，消光只计两者之间落在网格内的路径。消光包含散射移出直射光束的损失。角平均使用每束光在其自身传播方向上的法向通量。 [Dullemond，式 (4.7)–(4.8)](https://www.ita.uni-heidelberg.de/~dullemond/lectures/radtrans_2012/Chapter_4.pdf) · [Steinacker 等，式 (7)、(22)](https://arxiv.org/abs/1303.4998v2) · [恒星辐射场](../../jaxpolrt/illumination.py)

对远处的观测者，将通量除以像素立体角 $A_{\rm pix}/D^2$ 后，距离因子相消。`render_stellar_camera` 将 $L_\nu e^{-\tau_{\rm foreground}}/(4\pi A_{\rm pix})$ 累加到光源所在像素。弥漫入射射线在上游边界交点对面图做双线性插值。本项目用独立的逐体素交长计算检验三颗恒星组成的星团，另用文件输入检验含有内嵌和外部恒星的相机。 [相机](../../jaxpolrt/illumination_camera.py) · [边界采样](../../jaxpolrt/illumination_boundary.py) · [直射场导数](../../tests/test_illumination.py) · [相机回归测试](../../tests/test_illumination_workflow.py)

## 基准算例的输入

CATS 裁剪提供磁流体场，示例中的不透明度和对齐效率由项目指定。有限光深原型特意把不透明度提高到 $10(850\,\mu\mathrm m/\lambda)^{1.7}$ m²/kg。 [CATS 数据来源](../../examples/data/README.zh-CN.md) · [CATS 配置](../../examples/cats_forward.toml) · [原型](../../benchmarks/prototype.py)

热平衡对照另用 `_scene` 定义的合成云、不透明度曲线和入射光谱。归档同时保留固定温度相机的原始差异、匹配常数与查表方式后的对照，以及独立的空间加密结果。 [热平衡算例](../../benchmarks/dust_equilibrium.py) · [结果](../../benchmarks/milestones.zh-CN.md#dust-radiative-equilibrium) · [RADMC-3D，Dullemond 等](https://ascl.net/1202.015) · [参考版本](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5)

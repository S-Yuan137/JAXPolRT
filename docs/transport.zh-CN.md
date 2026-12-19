# 底层传输 API

[English](transport.md) · 简体中文

以下函数均可从 `jaxpolrt` 导入，接收固定射线几何下的连续模型数组。完整场景的模型、数组格式与配置参数见正向指南。[正向计算工作流](forward.zh-CN.md) · [公式与文献](references/README.zh-CN.md)

## 单位与数值设计

工作流接口使用 SI，默认采用 FP64。计算射电线型时，先在速度或原生频率偏移坐标下求多普勒频差，再除以线宽。绝对频率用于 Planck 强度，并保存在输出中。传播采用无量纲光深，通过 `expm1` 稳定计算光学薄单元的吸收率，并在偏振模态重合时采用解析极限。相机的轴顺序与正负号见正向约定。[正向计算约定](forward.zh-CN.md#observer-convention) · [散射数值设计](scattering_scalability.zh-CN.md)

## 全 Stokes 传播

`propagate_cell(K, j, ds, stokes_in)` 对段内为常数的系数求解 $d\mathbf{S}/ds=\mathbf{j}-\mathbf{K}\mathbf{S}$。它计算 $5\times 5$ 增广矩阵指数，适用于零矩阵或奇异的 $\mathbf{K}$。保持单位一致，$ds$ 为长度，$\mathbf{K}$ 为长度倒数，$\mathbf{j}$ 为单位长度对应的强度。`propagation_matrix(eta, rho)` 用消光和二向色分量 `eta = (eta_I, eta_Q, eta_U, eta_V)` 与色散分量 `rho = (rho_Q, rho_U, rho_V)` 构造 $\mathbf{K}$。

```python
import jax.numpy as jnp
from jaxpolrt import formal_solve

K = jnp.broadcast_to(0.4 * jnp.eye(4), (2, 4, 4))
j = jnp.array([[1.0, -0.1, 0.0, 0.0], [1.0, 0.0, 0.1, 0.0]])
ds = jnp.array([0.3, 0.7])
stokes_out = formal_solve(K, j, ds, jnp.zeros(4))
```

沿传播方向从背景到观测者排列各段。单条含 $n$ 段的射线输入形状为 `K[n, 4, 4]`、`j[n, 4]`、`ds[n]` 和 `stokes_in[4]`。可选的布尔 `valid_mask[n]` 使填充段在光学上完全透明。对射线或频率轴可以使用 `jax.vmap`。求解器支持 JAX JIT 和自动微分。

参考坐标轴从 $x$ 向 $y$ 被动旋转 `angle` 弧度时，`rotate_stokes` 将 $Q+iU$ 乘以 $e^{-2i\,\mathrm{angle}}$，并保持 $I$ 和 $V$。形式解采用输入系数的 Stokes $V$ 约定。与其他软件比较圆偏振系数时，明确圆偏振手性定义。

零色散的 LTE 尘埃和 Zeeman 传输采用单元内的解析二向色解。耦合模态 $I\pm P_\parallel$ 的光学深度为 $(\eta_I\pm|\boldsymbol\eta_P|)ds$，垂直偏振以 $\exp(-\eta_I ds)$ 衰减。含色散的 LTE Zeeman 传输采用均匀单元的 Jones 算子。`formal_solve` 则接收独立给定的发射、吸收和色散系数。[性能和梯度验证](../benchmarks/milestones.zh-CN.md#transport-performance) · [含色散的 CN 算例](../benchmarks/milestones.zh-CN.md#anomalous-cn-zeeman-transfer)

## 光学薄尘埃热辐射

`thermal_dust_emissivity(frequency_hz, temperature_k, density, kappa_i, kappa_p, magnetic_field, alignment=1.0)` 接收以 kg m⁻³ 表示的密度、以 m² kg⁻¹ 表示的质量不透明度和无量纲取向因子。磁场最后一轴为 `(Bx, By, Bz)`，三个分量使用同一单位。其余轴按数组广播规则对齐，输出最后一轴为 `(I, Q, U, V)`。`planck_nu` 返回 SI 比强度，单位为 W m⁻² Hz⁻¹ sr⁻¹，局域发射系数再乘上一项长度倒数。

采用右手坐标系 $(x,y,z)$，光沿 $+z$ 传播，正 $Q$ 沿 $x$ 方向。记 $\rho$ 为密度，$B_\nu(T)$ 为 Planck 函数，$f$ 为取向因子，其模型为

$$
j_I = \rho \kappa_I B_\nu(T), \qquad
j_Q + i j_U = -\rho \kappa_P B_\nu(T) f \frac{(B_x+iB_y)^2}{B_x^2+B_y^2+B_z^2}, \qquad
j_V = 0.
$$

当 $\kappa_P f>0$ 时，电矢量垂直于投影磁场。零磁场时，热辐射为非偏振辐射。保持取向因子固定时，对非零磁场做统一缩放或反向，发射系数保持相同。

`integrate_optically_thin(emissivity, ds, axis=-2)` 沿指定空间轴对发射系数乘以以米为单位的路径长度后求和。路径长度须可广播至 `emissivity.shape[:-1]`。对形状为 `(nx, ny, nz, 4)` 的发射系数，共用深度网格可传入形状为 `(nz,)` 的 `ds`，输出图的形状是 `(nx, ny, 4)`。JIT 编译时 `axis` 必须是静态参数。积分假设光学深度与散射均可忽略，且入射强度为零。

有限光学深度下，`thermal_dust_coefficients(...)` 返回 LTE Stokes 传播矩阵和发射系数。它独立于温度计算不透明度，因此低温前景也能吸收。`render_thermal_dust(frequency_hz, temperature_k, density, kappa_i, kappa_p, magnetic_field, ds, alignment=1.0, *, stokes_in=None)` 沿最后一个采样轴传播。按从远侧边界到观测者的顺序排列网格单元，用前置轴表示像素位置或频率。例如，将频率设成 `(n_freq, 1, 1, 1)`，将密度设成 `(nx, ny, nz)`，所得强度形状为 `(n_freq, nx, ny, 4)`。模型包括热发射和二向色吸收，散射与色散均设为零。

## Zeeman 谱线传输

如果尘埃和谱线在同一频段共同参与传输，请在正向配置中设置谱线窗口的质量不透明度。耦合模型传播全 Stokes，并直接计算相对于入射背景的对比度。[谱线和尘埃耦合配置](forward.zh-CN.md#line-and-dust-transfer-at-the-same-frequencies)

`zeeman_triplet_coefficients(frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field, zeeman_coefficient, temperature_k, *, detuning_hz=None)` 用未移动的 π 线型和频差为 $\nu-\nu_c\pm C_Z|\mathbf B|$ 的两条 σ 线型构建正常 Zeeman 三重线。按磁场取向组合三种线型得到四个消光系数。零磁场频率积分消光的单位为 Hz m⁻¹。LTE 发射系数为 $\mathbf j_\nu=B_\nu(T)\,\mathbf K_{\nu,:,I}$。各单元的温度和积分消光由外部给定。此模型采用含二向色性的高斯线型，磁光色散为零。

`render_zeeman_triplet(frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field, zeeman_coefficient, temperature_k, ds, *, stokes_in=None, detuning_hz=None)` 传播有限光学深度下的 IQUV。沿最后一个采样轴，从背景向观测者排列网格单元，输入以米为单位的路径长度，必要时将边界 Stokes 矢量广播到前置采样轴。频率形状为 `(n_freq, 1, 1, 1)`、密度类字段形状为 `(nx, ny, nz)` 时，输出形状为 `(n_freq, nx, ny, 4)`。对窄谱线，可设置 `center_hz=None`，并从原生频谱道和多普勒偏移计算 `detuning_hz`。LTE 源函数使用绝对 `frequency_hz`。数组和 CLI 正向工作流内部使用相对频率坐标，并默认采用 FP64。

底层三重线函数使用光子沿 $+z$ 朝观测者传播的局部坐标，公式使用局部 $B_z$。直接调用时，若 Zeeman 系数按远离观测者为正的 $B_\mathrm{LOS}$ 定义，需要将该系数取负。TOML 正向工作流会完成坐标与符号转换。[三重线函数说明](../jaxpolrt/zeeman.py#L71) · [观测方向约定](forward.zh-CN.md#observer-convention)

### 光学薄弱 Zeeman 极限

`weak_zeeman_emissivity(frequency_hz, center_hz, sigma_hz, line_emissivity, b_los, zeeman_coefficient, *, detuning_hz=None)` 计算高斯线型。线中心 $\nu_c$ 含速度偏移，标准差 $\sigma_\nu>0$，两者单位均为 Hz。谱线积分发射系数 $j_\mathrm{line}$ 的单位为 W m⁻³ sr⁻¹。所有参数均支持广播，末尾 Stokes 轴保存单位频率的发射系数。若直接输入频差，设置 `center_hz=None`，`frequency_hz` 也可设为 `None`。

$$
\phi(\nu) = \frac{\exp[-(\nu-\nu_c)^2/(2\sigma_\nu^2)]}{\sqrt{2\pi}\,\sigma_\nu}, \qquad
j_I = j_\mathrm{line}\,\phi(\nu), \qquad
j_V = C_Z B_\mathrm{LOS}\,\frac{\partial j_I}{\partial \nu}.
$$

这里 $j_Q=j_U=0$。正的 $B_\mathrm{LOS}$ 和正的 $v_\mathrm{receding}$ 都指向远离观测者的一侧。设置 `observation.los_axis="+z"` 时，深度沿世界坐标 $+z$ 增大，因此 $B_\mathrm{LOS}=B_z$ 且 $v_\mathrm{receding}=v_z$。按此约定输入带符号的 $C_Z$。在非相对论速度范围内，$\nu_c=\nu_0(1-v_\mathrm{receding}/c)$。[观测者与正负号约定](forward.zh-CN.md#observer-convention)

当 $|C_Z B_\mathrm{LOS}|\ll \sigma_\nu$ 时可用弱劈裂模型。虽然远翼的绝对强度受高斯衰减抑制，一阶比值 $j_V/j_I$ 仍会增大，因此应在线信号显著的范围内解释该近似。沿深度做相同的光学薄积分，可把 `(n_freq, nx, ny, nz, 4)` 的发射系数变为 `(n_freq, nx, ny, 4)` 的强度。

## 分子 OH Zeeman 传输

`lte_line_integrated_extinction(...)` 利用分子数密度、LTE 能级统计权重和能量、静止频率及 Einstein A 系数，计算单位为 Hz/m 的积分消光。`gaussian_doppler_offsets(...)` 给出线中心相对于静止频率的偏移以及高斯宽度，单位均为 Hz。此底层函数采用朝向观测者为正的速度参数，线宽包括热展宽和微湍流展宽。需要绝对线中心时使用 `gaussian_doppler_parameters(...)`。OH 的两条主线各自具有相等的上下能级 Landé 因子。在磁子能级布居各向同性的假设下，每条线的磁分量可归并为三个不同的频率线型。

## 重叠的 CN Zeeman 谱线与色散

`zeeman_pattern_coefficients(...)` 为线性 Zeeman 谱线模式生成 LTE 传播矩阵和发射系数，要求 π 分量组为偶对称，两组 σ 分量互为镜像。各组需要带符号的频移（Hz/T）及组内和为 1 的分量权重。线中心或外部给定的频差、高斯宽度、消光和 Lorentz 半宽共用最后一个谱线轴。`render_zeeman_pattern(...)` 在每个单元内相加重叠谱线的系数，再传播全 Stokes 光谱。`voigt_line_profile(...)` 的实部是归一化吸收线型，虚部是色散线型。

对非 LTE 偏振谱线，在有名称的 TOML 谱线组中选择 `zeeman_populations` 或 `zeeman_escape_probability`。后者可以用传播获得的连续辐射场计算局域跃迁率平衡。`zeeman_population_pattern_coefficients(...)` 向 JAX 调用者提供独立的自发发射系数和传播矩阵。[OH 和 CN 配置实例](forward.zh-CN.md#non-lte-polarized-spectra)

## 局域非 LTE 激发与标量谱线传输

`downward_collision_rates(...)` 对单种碰撞对象的退激发率表进行插值。`solve_escape_probability(...)` 求解局域多能级统计平衡，其碰撞和光子俘获对应外部给定的速度相干长度。它接收黑体辐射浴或按跃迁给定的光子占据数，返回单元内的能级布居分数和收敛标志，并对收敛的方程做隐式微分。

`population_line_coefficients(...)` 从求解或外部给定的能级数密度（m⁻³）计算标量积分吸收和自发发射系数。`render_gaussian_spectrum(...)` 结合多普勒频移和边界强度传播这些系数。给出频谱道和线中心相对于同一参考频率的 Hz 偏移，以保留窄线结构。计算按频率轴分块，在反向传播时重算各块。

## 外部给定照明的 Rayleigh 散射源

`rayleigh_scattering_emissivity(incident_direction, incident_intensity, solid_angle_weights, scattering_coefficient)` 对各方向的非偏振入射强度做角积分，得到朝向 $+z$ 的局域 IQUV 散射源。输入光子传播方向单位矢量，最后的形状为 `(n_directions, 3)`。立体角权重单位为 sr，散射系数单位为 m⁻¹。将求得的散射源与其他局域发射系数相加，并给出出射射线的总消光。此正向计算采用给定的入射辐射场。[Rayleigh 解析基准](../benchmarks/milestones.zh-CN.md#prescribed-rayleigh-scattering)

## 平板中的自洽 Rayleigh 散射

`solve_rayleigh_slab(mu, weights, ds, absorption, scattering, thermal_intensity, ...)` 求解平行平板中的角分辨辐射场及出射偏振辐射。吸收和散射系数单位为 m⁻¹，`ds` 单位为米。输入非零角度采样点和对应权重，对 $[-1,1]$ 内的 $\mu$ 积分，例如采用偶数阶 Gauss–Legendre 求积。模型包括热发射和重复 Rayleigh 散射，按角度采样顺序返回出射 Stokes $I,Q$ 和求解残差。正 $Q$ 沿射线的子午面。辐射场与边界具有轴对称性，故 $U=V=0$。线性求解支持隐式 JVP 和 VJP。[解析与 RADMC-3D 平板基准](../benchmarks/milestones.zh-CN.md#self-consistent-rayleigh-slab)

## 直角网格上的 Rayleigh 散射

用 `cell_center_ray_paths(shape, cell_size, directions)` 准备角度传输的路径。`trace_cartesian_rays(shape, cell_size, origins, directions)` 准备同一网格上的观测射线。路径存储按 C 顺序展平的 XYZ 网格索引，以及从近到远的段长，单位为米。两个函数均可指定部分轴为周期边界，其余轴追踪至开放边界。可以预先构建静态几何并将其传给 JAX 求解器。

`solve_rayleigh_cartesian(absorption, scattering, thermal_intensity, directions, weights, paths)` 每个体素求解六个世界坐标系相干矩。物质场为可广播的 XYZ 数组，角度采样采用单位矢量，立体角权重单位为 sr。模型包括相干 Rayleigh 散射、各向同性热发射和标量消光。它支持真空边界、随方向变化的边界和恒星直接照明。`render_rayleigh_cartesian(absorption, scattering, thermal_intensity, moments, direction, paths)` 返回相机射线的 IQUV，正 $Q$ 沿投影后的 $+x$。几何固定时，求解与成像均支持对物质场和照明场的 JVP 和 VJP。[照明源](forward.zh-CN.md#illumination-sources)

## 可选数组后处理

对形状为 `(n_freq, nx, ny, 4)` 的 Stokes 立方体，`gaussian_beam_kernel(...)` 在图像网格上生成和为 1 的椭圆波束，角度从相机 +x 向 +y 测量。`convolve_stokes_beam(stokes, kernel)` 分别卷积各 Stokes 图，边界外的强度取零。`spectral_channel_weights(model_edges_hz, channel_edges_hz)` 对分段常数的原生光谱在各接收机通道的全宽上积分。`apply_spectral_channels(spectra, weights)` 沿前置频率轴做平均，支持实数强度和复数可见度。

`baselines_in_wavelengths(baselines_m, frequency_hz)` 返回随频率变化的 `(u, v, w)` 坐标。`sample_stokes_visibilities(stokes, l, m, uvw_wavelengths, solid_angle_sr, primary_beam=...)` 使用标量主波束功率响应、像素立体角和完整的非共面相位对天空积分。对 SI 输入强度，输出为 `(n_freq, n_baselines, 4)` 的复数 Stokes 流量密度，单位为 W m⁻² Hz⁻¹。将光谱通道响应直接应用于复数原生可见度，以计入带宽涂抹。图像域高斯卷积是另一种观测量。

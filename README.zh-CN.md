# JAXPolRT

[English](README.md) · 简体中文

[独立科学审查](docs/scientific_review.zh-CN.md) · [导数审计](docs/audit_derivatives.zh-CN.md) · [POLARIS 不透明度归一化](docs/polaris_normalization.zh-CN.md)

JAXPolRT 是面向天体物理的可微偏振辐射转移原型。它支持有限光学深度下的尘埃热辐射和 Zeeman 谱线传输，包括重叠的反常 Zeeman 分量和磁光色散。标量和 Zeeman 谱线成像可以采用外部给定、局域求解或三维非局域求解得到的分子能级布居。连续谱模块支持 Rayleigh 散射、表格化 Mueller 散射和定向电偶极多次散射。对于外部给定的传输系数，也可使用全 Stokes 形式解。观测算子可从 Stokes 光谱立方体生成波束卷积图像和复干涉可见度。

[分模块教程](docs/tutorials/README.zh-CN.md) · [正向计算工作流](docs/forward.zh-CN.md) · [数值设计](docs/milestones.zh-CN.md#numerical-design) · [正向计算路线图](docs/milestones.zh-CN.md#forward-roadmap) · [里程碑](docs/milestones.zh-CN.md)

[三视角 CATS 算例](#分子云的三个视角) · [反常 CN 算例](#重叠的-cn-zeeman-谱线与色散) · [分子 OH 算例](#分子-oh-zeeman-传输) · [非 LTE CO 算例](#非-lte-co-激发和成像) · [高斯尘埃柱](#直角网格上的-rayleigh-散射) · [模拟观测算例](#stokes-图像与干涉可见度) · [传输性能](docs/milestones.zh-CN.md#transport-performance)

平衡求解器可计算直角网格上的非灰尘埃温度，以及平板或直角网格中的非局域分子能级布居。多个相机视角可以复用收敛的布居，并通过激发方程进行隐式微分。[三维非局域教程](docs/tutorials/nonlocal-3d.zh-CN.md) · [求解器参考](docs/nonlocal_cartesian.zh-CN.md)

## 安装与运行

0.1.0 是首个科研原型版本。使用 Python 3.12 或更新版本和 JAX 0.12.1。正向工作流默认使用 FP64，数组和文件接口均使用 SI 单位。CATS 和 CoreFinder 教程从仓库检出目录运行。[软件包元数据](pyproject.toml) · [示例数据](examples/data/README.zh-CN.md) · [Release 与 PyPI 设置](docs/releasing.zh-CN.md)

```sh
python -m pip install -e '.[test]'
JAX_ENABLE_X64=1 python examples/molecular_cloud.py
JAX_ENABLE_X64=1 python -m pytest
```

入门算例从同一网格合成光学薄连续谱 Stokes 图和 Zeeman 谱线立方体，计算连续谱 Stokes $I$ 对密度比例因子的导数，以及谱线 Stokes $V$ 对视线磁场比例因子的导数。

正向工作流接收使用 SI 单位的 NumPy/JAX 数组、NPZ 文件，以及 CoreFinder CoreCube pickle。Python 和 CLI 共用一套配置，可选择尘埃热辐射、基于谱线目录的标量传输、正常 Zeeman 三重线和重叠 Zeeman 谱线。成像支持多轴向视角或单个斜向正交相机，可选精确柱密度、波束和光谱响应。JAX 数组是主要输出，CLI 归档还记录命名坐标轴、单位、相机基底和解析后的配置。视线速度和磁场的正方向均指向远离观测者的一侧。[正向计算文档](docs/forward.zh-CN.md) · [多谱线配置示例](examples/multiline_forward.toml)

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

如果尘埃和谱线在同一频段共同参与传输，请在正向配置中设置谱线窗口的质量不透明度。耦合模型传播全 Stokes，并直接计算相对于入射背景的对比度。[谱线和尘埃耦合配置](docs/forward.zh-CN.md#line-and-dust-transfer-at-the-same-frequencies)

`zeeman_triplet_coefficients(frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field, zeeman_coefficient, temperature_k)` 用未移动的 π 线型和频差为 $\nu-\nu_c\pm C_Z|\mathbf B|$ 的两条 σ 线型构建正常 Zeeman 三重线。按磁场取向组合三种线型得到四个消光系数。零磁场频率积分消光的单位为 Hz m⁻¹。LTE 发射系数为 $\mathbf j_\nu=B_\nu(T)\,\mathbf K_{\nu,:,I}$。各单元的温度和积分消光由外部给定。此模型采用含二向色性的高斯线型，磁光色散为零。

`render_zeeman_triplet(frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field, zeeman_coefficient, temperature_k, ds, *, stokes_in=None, detuning_hz=None)` 传播有限光学深度下的 IQUV。沿最后一个采样轴，从背景向观测者排列网格单元，输入以米为单位的路径长度，必要时将边界 Stokes 矢量广播到前置采样轴。频率形状为 `(n_freq, 1, 1, 1)`、密度类字段形状为 `(nx, ny, nz)` 时，输出形状为 `(n_freq, nx, ny, 4)`。对窄谱线，可设置 `center_hz=None`，并从原生频谱道和多普勒偏移计算 `detuning_hz`。LTE 源函数使用绝对 `frequency_hz`。数组和 CLI 正向工作流内部使用相对频率坐标，并默认采用 FP64。

### 光学薄弱 Zeeman 极限

`weak_zeeman_emissivity(frequency_hz, center_hz, sigma_hz, line_emissivity, b_los, zeeman_coefficient)` 计算高斯线型。线中心 $\nu_c$ 含速度偏移，标准差 $\sigma_\nu>0$，两者单位均为 Hz。谱线积分发射系数 $j_\mathrm{line}$ 的单位为 W m⁻³ sr⁻¹。所有参数均支持广播，末尾 Stokes 轴保存单位频率的发射系数。

$$
\phi(\nu) = \frac{\exp[-(\nu-\nu_c)^2/(2\sigma_\nu^2)]}{\sqrt{2\pi}\,\sigma_\nu}, \qquad
j_I = j_\mathrm{line}\,\phi(\nu), \qquad
j_V = C_Z B_\mathrm{LOS}\,\frac{\partial j_I}{\partial \nu}.
$$

这里 $j_Q=j_U=0$。正的 $B_\mathrm{LOS}$ 和正的 $v_\mathrm{receding}$ 都指向远离观测者的一侧。设置 `observation.los_axis="+z"` 时，深度沿世界坐标 $+z$ 增大，因此 $B_\mathrm{LOS}=B_z$ 且 $v_\mathrm{receding}=v_z$。按此约定输入带符号的 $C_Z$。在非相对论速度范围内，$\nu_c=\nu_0(1-v_\mathrm{receding}/c)$。[观测者与正负号约定](docs/forward.zh-CN.md#observer-convention)

当 $|C_Z B_\mathrm{LOS}|\ll \sigma_\nu$ 时可用弱劈裂模型。虽然远翼的绝对强度受高斯衰减抑制，一阶比值 $j_V/j_I$ 仍会增大，因此应在线信号显著的范围内解释该近似。沿深度做相同的光学薄积分，可把 `(n_freq, nx, ny, nz, 4)` 的发射系数变为 `(n_freq, nx, ny, 4)` 的强度。

## 分子 OH Zeeman 传输

`lte_line_integrated_extinction(...)` 利用分子数密度、LTE 能级统计权重和能量、静止频率及 Einstein A 系数，计算单位为 Hz/m 的积分消光。`gaussian_doppler_offsets(...)` 给出线中心相对于静止频率的偏移以及高斯宽度，单位均为 Hz。此底层函数采用朝向观测者为正的速度参数，线宽包括热展宽和微湍流展宽。需要绝对线中心时使用 `gaussian_doppler_parameters(...)`。OH 的两条主线各自具有相等的上下能级 Landé 因子。在磁子能级布居各向同性的假设下，每条线的磁分量可归并为三个不同的频率线型。

```sh
python -m pip install -e '.[prototype]'
python benchmarks/oh_zeeman.py --gas /path/to/POLARIS/input/gas/oh@hfs.dat \
  --zeeman /path/to/POLARIS/input/gas/oh@hfs_zeeman.dat --output-dir /tmp/jaxpolrt-oh
```

有限光学深度算例固定 OH 丰度，在原始 CATS 几何网格上指定气体温度并计算发射和吸收。算例与独立的稠密 Stokes 求解相符，并报告线强度比、完整立方体差异和物理导数。公开 OH 基准使用 LTE 激发、标量多普勒宽度和零磁光色散。[OH 诊断图](docs/oh_diagnostics.png) · [物理范围与 POLARIS 比较](docs/milestones.zh-CN.md#molecular-oh-zeeman-transfer)

## 重叠的 CN Zeeman 谱线与色散

`zeeman_pattern_coefficients(...)` 为线性 Zeeman 谱线模式生成 LTE 传播矩阵和发射系数，要求 π 分量组为偶对称，两组 σ 分量互为镜像。各组需要带符号的频移（Hz/T）及组内和为 1 的分量权重。线中心或外部给定的频差、高斯宽度、消光和 Lorentz 半宽共用最后一个谱线轴。`render_zeeman_pattern(...)` 在每个单元内相加重叠谱线的系数，再传播全 Stokes 光谱。`voigt_line_profile(...)` 的实部是归一化吸收线型，虚部是色散线型。

```sh
python -m pip install -e '.[prototype]'
python benchmarks/anomalous_cn.py --gas /path/to/POLARIS/input/gas/cn.dat \
  --zeeman /path/to/POLARIS/input/gas/cn_zeeman.dat --output-dir /tmp/jaxpolrt-cn
```

CN 算例采用谱线目录中 113.488142 和 113.490985 GHz 的两条跃迁。它验证斜磁场中有限光学深度下的双速度分量混合，并对 CATS 样本中的 16 条射线进行独立积分。算例采用磁子能级布居各向同性和 LTE 假设。[光谱及比较图](docs/anomalous_cn_diagnostics.png) · [数值报告与范围](docs/milestones.zh-CN.md#anomalous-cn-zeeman-transfer)

对非 LTE 偏振谱线，在有名称的 TOML 谱线组中选择 `zeeman_populations` 或 `zeeman_escape_probability`。后者可以用传播获得的连续辐射场计算局域跃迁率平衡。`zeeman_population_pattern_coefficients(...)` 向 JAX 调用者提供独立的自发发射系数和传播矩阵。[OH 和 CN 配置实例](docs/forward.zh-CN.md#non-lte-polarized-spectra)

## 非 LTE CO 激发和成像

`downward_collision_rates(...)` 对单种碰撞对象的退激发率表进行插值。`solve_escape_probability(...)` 求解局域多能级统计平衡，其碰撞和光子俘获对应外部给定的速度相干长度。它接收黑体辐射浴或按跃迁给定的光子占据数，返回单元内的能级布居分数和收敛标志，并对收敛的方程做隐式微分。

`population_line_coefficients(...)` 从求解或外部给定的能级数密度（m⁻³）计算标量积分吸收和自发发射系数。`render_gaussian_spectrum(...)` 结合多普勒频移和边界强度传播这些系数。给出频谱道和线中心相对于同一参考频率的 Hz 偏移，以保留窄线结构。计算按频率轴分块，在反向传播时重算各块。

```sh
python -m pip install -e '.[prototype]'
python benchmarks/co_nonlte.py \
  --catalog /path/to/radmc3d-2.0/examples/run_lines_lte_3d_1/molecule_co.inp \
  --radmc3d /path/to/radmc3d --output-dir /tmp/jaxpolrt-co
```

`--radmc3d` 可增加针对局域布居和谱线立方体的交叉验证。CATS 算例用独立 SciPy 解验证 CO(1–0) 和 CO(2–1) 观测量，并记录其对给定逃逸长度的敏感性。[诊断图](docs/co_nonlte_diagnostics.png) · [交叉比较与适用范围](docs/milestones.zh-CN.md#non-lte-co-at-finite-optical-depth)

## 分子云的三个视角

同一个原生 $64^3$ CATS 区域沿 +x、+y 和 +z 三个方向观测。每个视角生成两条非 LTE CO 谱线、450 和 850 μm 尘埃 IQU，以及带符号的 OH 1667 MHz Stokes 光谱。基准报告比较整幅图的辐射转移结果、联合目标对物理扰动的响应，以及保持质量和速度矩的气体网格降分辨率所引入的误差。

```sh
python -m pip install -e '.[benchmark,prototype]'
python benchmarks/fetch_cats.py --size 64 --cache-dir /path/to/cats-source --output /tmp/cats64.npz
python benchmarks/cats_multiview.py --crop /tmp/cats64.npz \
  --co-catalog /path/to/radmc3d-2.0/examples/run_lines_lte_3d_1/molecule_co.inp \
  --oh-gas /path/to/POLARIS/input/gas/oh@hfs.dat \
  --oh-zeeman /path/to/POLARIS/input/gas/oh@hfs_zeeman.dat \
  --radmc3d /path/to/radmc3d --output-dir /tmp/jaxpolrt-cats64
```

可选的 RADMC-3D 运行使用同一组外部给定布居核对全部六个 CO 光谱立方体。尘埃和 OH 对照采用独立的矩阵传播。[三视角诊断图](docs/cats_multiview_diagnostics.png) · [数值报告与范围](docs/milestones.zh-CN.md#multiview-molecular-cloud)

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

零色散的 LTE 尘埃和 Zeeman 传输采用单元内的解析二向色解。耦合模态 $I\pm P_\parallel$ 的光学深度为 $(\eta_I\pm|\boldsymbol\eta_P|)ds$，垂直偏振以 $\exp(-\eta_I ds)$ 衰减。含色散的 LTE Zeeman 传输采用均匀单元的 Jones 算子。`formal_solve` 则接收独立给定的发射、吸收和色散系数。[性能和梯度验证](docs/milestones.zh-CN.md#transport-performance) · [含色散的 CN 算例](docs/milestones.zh-CN.md#anomalous-cn-zeeman-transfer)

## 外部给定照明的 Rayleigh 散射源

`rayleigh_scattering_emissivity(incident_direction, incident_intensity, solid_angle_weights, scattering_coefficient)` 对各方向的非偏振入射强度做角积分，得到朝向 $+z$ 的局域 IQUV 散射源。输入光子传播方向单位矢量，最后的形状为 `(n_directions, 3)`。立体角权重单位为 sr，散射系数单位为 m⁻¹。将求得的散射源与其他局域发射系数相加，并给出出射射线的总消光。此正向计算采用给定的入射辐射场。[Rayleigh 解析基准](docs/milestones.zh-CN.md#prescribed-rayleigh-scattering)

## 平板中的自洽 Rayleigh 散射

`solve_rayleigh_slab(mu, weights, ds, absorption, scattering, thermal_intensity, ...)` 求解平行平板中的角分辨辐射场及出射偏振辐射。吸收和散射系数单位为 m⁻¹，`ds` 单位为米。输入非零角度采样点和对应权重，对 $[-1,1]$ 内的 $\mu$ 积分，例如采用偶数阶 Gauss–Legendre 求积。模型包括热发射和重复 Rayleigh 散射，按角度采样顺序返回出射 Stokes $I,Q$ 和求解残差。正 $Q$ 沿射线的子午面。辐射场与边界具有轴对称性，故 $U=V=0$。线性求解支持隐式 JVP 和 VJP。[解析与 RADMC-3D 平板基准](docs/milestones.zh-CN.md#self-consistent-rayleigh-slab)

## 直角网格上的 Rayleigh 散射

用 `cell_center_ray_paths(shape, cell_size, directions)` 准备角度传输的路径。`trace_cartesian_rays(shape, cell_size, origins, directions)` 准备同一网格上的观测射线。路径存储按 C 顺序展平的 XYZ 网格索引，以及从近到远的段长，单位为米。两个函数均可指定部分轴为周期边界，其余轴追踪至开放边界。可以预先构建静态几何并将其传给 JAX 求解器。

`solve_rayleigh_cartesian(absorption, scattering, thermal_intensity, directions, weights, paths)` 每个体素求解六个世界坐标系相干矩。物质场为可广播的 XYZ 数组，角度采样采用单位矢量，立体角权重单位为 sr。模型包括相干 Rayleigh 散射、各向同性热发射和标量消光。它支持真空边界、随方向变化的边界和恒星直接照明。`render_rayleigh_cartesian(absorption, scattering, thermal_intensity, moments, direction, paths)` 返回相机射线的 IQUV，正 $Q$ 沿投影后的 $+x$。几何固定时，求解与成像均支持对物质场和照明场的 JVP 和 VJP。[照明源](docs/forward.zh-CN.md#illumination-sources)

有限高斯尘埃柱算例在 JAXPolRT 与 RADMC-3D 中使用同样的密度网格、真空边界面和散射矩阵。它采用 30 K、870 µm 和峰值光学深度 1。基准保存 Stokes 图像、RADMC 随机种子样本，以及对每个密度体素的梯度。[尘埃柱诊断图](docs/gaussian_cylinder_diagnostics.png) · [验证与性能](docs/milestones.zh-CN.md#three-dimensional-gaussian-dust-cylinder)

```sh
python -m pip install -e '.[prototype]'
python -m benchmarks.gaussian_cylinder --radmc3d /path/to/radmc3d \
  --output-dir /tmp/jaxpolrt-cylinder
```

## 表格化尘埃偏振散射

设置 `illumination.phase_function = "mueller"`，并用 `illumination.optical_model` 指向含质量不透明度和归一化角依赖 Mueller 相矩阵的 NPZ。求解器在空间变化的外部照明和未分辨恒星照明下传播多次散射的全 Stokes 辐射。适用对象是随机取向、镜像对称的颗粒系综及标量消光。尘埃温度和光学性质由外部提供。CLI 输出逐频段角积分守恒诊断，便于根据相矩阵选择角度采样。[双频段恒星照明算例](docs/tutorials/tabulated-mueller.zh-CN.md) · [相矩阵约定与求解器参考](docs/mueller_cartesian.zh-CN.md)

## 定向颗粒的散射与二向色性

设置 `illumination.phase_function = "aligned_dipole"` 以使用互易电偶极光学张量。输入质量吸收、复散射振幅、可选相位延迟和可逐体素变化的颗粒坐标系。连续辐射求解器利用这些量计算偏振热发射、取向依赖消光和多次散射。未分辨的恒星光穿过前景后可产生线偏振和圆偏振。体积路径按块生成，求解器每体素存储九个实数相干分量。[定向颗粒教程](docs/tutorials/aligned-dipole.zh-CN.md) · [光学与传输参考](docs/aligned_dipole.zh-CN.md)

## Stokes 图像与干涉可见度

对形状为 `(n_freq, nx, ny, 4)` 的 Stokes 立方体，`gaussian_beam_kernel(...)` 在图像网格上生成和为 1 的椭圆波束，角度从相机 +x 向 +y 测量。`convolve_stokes_beam(stokes, kernel)` 分别卷积各 Stokes 图，边界外的强度取零。`spectral_channel_weights(model_edges_hz, channel_edges_hz)` 对分段常数的原生光谱在各接收机通道的全宽上积分。`apply_spectral_channels(spectra, weights)` 沿前置频率轴做平均，支持实数强度和复数可见度。

`baselines_in_wavelengths(baselines_m, frequency_hz)` 返回随频率变化的 `(u, v, w)` 坐标。`sample_stokes_visibilities(stokes, l, m, uvw_wavelengths, solid_angle_sr, primary_beam=...)` 使用标量主波束功率响应、像素立体角和完整的非共面相位对天空积分。对 SI 输入强度，输出为 `(n_freq, n_baselines, 4)` 的复数 Stokes 流量密度，单位为 W m⁻² Hz⁻¹。将光谱通道响应直接应用于复数原生可见度，以计入带宽涂抹。图像域高斯卷积是另一种观测量。

```sh
python -m pip install -e '.[prototype]'
python benchmarks/observe_cats.py --output-dir /tmp/jaxpolrt-observation
python benchmarks/analytic_observation.py --output /tmp/jaxpolrt-analytic-observation.json
```

CATS 算例在原始 $16^3$ MHD 裁剪中传播 LTE Zeeman 谱线，峰值标量光学深度为 5。它用独立 SciPy 和 NumPy 计算核对 25 个波束卷积后的接收机通道和 129 条复数可见度基线。输出 NPZ 保存 IQUV 立方体、单位为 Jy 的复数可见度及对应参考结果。[诊断图](docs/observation_diagnostics.png) · [精度和运行时间](docs/milestones.zh-CN.md#finite-depth-cats-observation)

## CATS 跨软件基准

原型将 CATS 对照扩展到非等温的 450 和 850 µm 图像与一个三参数尘埃–Zeeman 联合拟合。[运行原型](#运行有限光学深度原型) · [里程碑与验收结果](docs/milestones.zh-CN.md) · [诊断图](docs/prototype_diagnostics.png)

仓库附带的 NumPy 输入使用 CATS Cho-ENO `256/b1p.1/t_900` MHD 快照沿各轴的中央 `[120:136]` 单元，保存模拟的无量纲密度、速度和磁场。空间数组顺序为 `(x, y, z)`，末尾轴储存矢量分量。[CATS 教程](docs/tutorials/cats-cloud.zh-CN.md) · [裁剪数据 NPZ](examples/data/cats_cho_b1p.1_t900_16.npz) · [数据来源与引用](examples/data/README.zh-CN.md#cats-cho-eno-裁剪块) · [CATS Cho-ENO 目录](https://www.mhdturbulence.com/cho) · [原始 FITS 文件](https://users.flatironinstitute.org/~bburkhart/data/CATS/MHD/256/b1p.1/t_900/)

物理定标采用 2 pc 盒长、$10^3\,\mathrm{cm}^{-3}$ 的参考 H₂ 数密度和 10 K 的气体温度。代码速度单位用代码声速 $\sqrt{0.1}$ 标定，磁场单位为 $v_0\sqrt{\mu_0\rho_0}$。尘埃模型使用 18 K、850 µm，Zeeman 计算采用宽 550 Hz 的示意性高斯线型。上述物理尺度和发射参数是对无尺度模拟的外部假定。

将 RADMC-3D 可执行文件放在 `PATH` 中，或设置 `--radmc3d` 指向该文件。命令使用仓库附带数据，并将外部软件的模型和图像保存在指定工作目录。[已验证的 RADMC-3D 修订版本](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5)

```sh
python -m pip install -e '.[test]'
python benchmarks/cats.py --workdir /tmp/jaxpolrt-cats
```

16³ 裁剪中，最大尘埃标量光学深度为 $2.70\times10^{-4}$。对相同模型的有限光学深度尘埃 I、Q、U 成像，各分量相对 RADMC-3D 参考峰值的最大绝对差分别为 $1.45\times10^{-4}$、$1.45\times10^{-4}$ 和 $1.42\times10^{-4}$。分别以各求解器的 Planck 函数归一化后，尘埃最大差异降为 $1.23\times10^{-5}$。RADMC-3D 输入使用相同的取向规律、显式角度网格，并在其取向颗粒相机模式下将散射不透明度设为吸收不透明度的 $10^{-15}$ 倍。

独立 NumPy 参考用两个有限劈裂的高斯分量验证弱场 Zeeman 发射。在最大 Zeeman 频移为 0.0344 个线宽时，I 和 V 的峰值归一误差分别为 $1.61\times10^{-4}$ 和 $2.19\times10^{-4}$。对视线磁场比例因子的梯度与中心差分在归一单位下相符，误差为 $1.56\times10^{-12}$。

可选的下载脚本可重建裁剪并验证原始七个 FITS 文件的校验和。缓存约占 405 MiB。

```sh
python -m pip install -e '.[benchmark]'
python benchmarks/fetch_cats.py --output build/cats-crop.npz
python benchmarks/cats.py build/cats-crop.npz --workdir build/jaxpolrt-cats
```

使用这些数据时请引用 CATS 发布资料和 Cho-ENO 套件所列文献。[Burkhart et al. (2020)](https://doi.org/10.3847/1538-4357/abc484) · [Cho & Lazarian (2003)](https://doi.org/10.1046/j.1365-8711.2003.06941.x) · [Burkhart et al. (2009)](https://doi.org/10.1088/0004-637X/693/1/250) · [Portillo et al. (2018)](https://doi.org/10.3847/1538-4357/aacb80) · [Bialy & Burkhart (2020)](https://arxiv.org/abs/2001.06023)

### 运行有限光学深度原型

```sh
python -m pip install -e '.[test,prototype]'
python benchmarks/prototype.py --radmc3d /path/to/radmc3d --output-dir /tmp/jaxpolrt-prototype
```

算例写出 Stokes 数组、验证指标、诊断图和两个 RADMC-3D 模型目录。450 µm 最大光学深度为 0.996，IQU 相对各自参考峰值的最大差异为 0.0187%。采用光学薄近似，450 µm 强度变化可达参考峰值的 72.5%。反转单元层序，变化达 18.1%。[逐频段和逐分量误差](docs/prototype_report.json)

联合拟合将无噪声的 RADMC-3D 尘埃图和独立 NumPy 有限劈裂光谱作为模拟数据。注入的密度比例、天球面磁场旋转角、磁场强度比例分别为 1.25、16° 和 0.8，恢复值分别为 1.25024、16.00028° 和 0.79981。仅用尘埃数据时 Jacobian 的秩为 2，联合模型的秩为 3。这是固定云几何与三个选定参数下的局域可辨识性结果。

### 运行有限光学深度 Zeeman 基准

```sh
python -m pip install -e '.[test,prototype]'
python benchmarks/zeeman_depth.py --output-dir /tmp/jaxpolrt-zeeman-depth
```

CATS 算例在给定的 LTE 温度和 2.725 K 入射背景下计算标量峰值光学深度为 0.001、1 和 5 的谱线。在最厚的算例中，一阶光学薄强度与有限光学深度结果的差值达到后者峰值的 287%。图中同一射线的 Stokes I 和 V 均叠加了独立 SciPy DOP853 参考光谱。双层平板图也叠加了圆偏振本征模解析解。四条典型射线与独立 SciPy 积分的差异均在对应 Stokes 分量峰值的 $1.75\times10^{-12}$ 以内。输出 NPZ 包含参考光谱及其射线坐标。[Zeeman 诊断图](docs/zeeman_depth_diagnostics.png) · [数值结果](docs/zeeman_depth_report.json)

单独的 H I 21 cm 对照需要官方 POLARIS 可执行文件及其气体谱线目录。沿磁场纵向观测的平板具有 3.59 的峰值圆偏振本征模光学深度，并分别验证两种磁场方向。可选图像叠加原始 POLARIS I 与 V 光谱并显示残差。[POLARIS 光谱图](docs/polaris_zeeman_diagnostics.png) · [比较及约定](docs/milestones.zh-CN.md#longitudinal-h-i-comparison-with-polaris)

```sh
python -m pip install -e '.[benchmark,prototype]'
python benchmarks/polaris_zeeman.py \
  --polaris /path/to/polaris \
  --gas /path/to/POLARIS/input/gas/h1.dat \
  --zeeman /path/to/POLARIS/input/gas/h1_zeeman.dat \
  --workdir /tmp/jaxpolrt-polaris \
  --plot /tmp/jaxpolrt-polaris/diagnostics.png
```

### 运行 Kratos-polrad 解析算例

```sh
python benchmarks/kratos_reference.py
```

脚本验证论文附录 A 的精确模态、式 (16) 的等温二向色平板，以及式 (14)–(15) 的弱耦合扭转磁场平板。[数值结果](docs/milestones.zh-CN.md#kratos-polrad-analytical-benchmarks) · [Yang 和 Wang (2026)](https://doi.org/10.1093/mnras/stag2002)

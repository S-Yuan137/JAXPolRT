# 正向计算工作流

[English](forward.md) · 简体中文

从源码安装 JAXPolRT 需要 Python 3.12 或更新版本。安装后的 `jaxpolrt forward` 命令与 Python API 使用同一套经过验证的 TOML 配置。可以在规则笛卡尔网格上计算有限光深的热尘埃辐射、标量分子谱线、普通 Zeeman 三重线及相互重叠的 Zeeman 分量。

原生输出是辐射离开模型边界时的 Stokes 量。理想相机负责选定视线方向和在像平面采样。物理照明和背景辐射进入传输方程。科学验证使用原生 Stokes 和直接求得的背景对比度。可选的波束和接收机产物属于后处理。

```sh
python -m pip install -e .
jaxpolrt forward --help
```

<a id="run-the-corefinder-example"></a>

## 运行 CoreFinder 示例

示例计算 450 和 850 μm 的热尘埃辐射以及 1667.359 MHz 的 OH 主线。使用 CoreFinder 提交 `e28ef77c03b624b548e5e9427e202e055755042a` 中的快照。测试数据为 $135\times189\times90$ 网格，网格间距为 0.005 pc，密度单位为太阳质量每立方秒差距，笛卡尔速度单位为 pc/Myr。读取器将这些量转为 SI。示例气体温度取模拟值 10 K，磁场标定为 5.044982 代码单位对应 14.4 μG，即每个代码单位为 $2.854321383108998\times10^{-10}$ T。这个模拟没有尘埃物理，示例采用估算的均匀尘埃温度 12 K。尘埃不透明度、取向和 OH 丰度在配置文件中设定。[TOML 示例](../examples/corefinder_forward.toml) · [CoreFinder 测试数据](https://github.com/S-Yuan137/CoreFinder/blob/e28ef77c03b624b548e5e9427e202e055755042a/tests/core_snap042id001.pickle) · [OH 谱线目录](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs.dat) · [Zeeman 谱线目录](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs_zeeman.dat)

将固定版本的快照下载到示例数据目录，并校验文件哈希。请在仓库根目录运行以下命令。配置的输出路径为 `build/corefinder/products.npz`。

```sh
curl -fL --create-dirs -o examples/data/core_snap042id001.pickle \
  https://raw.githubusercontent.com/S-Yuan137/CoreFinder/e28ef77c03b624b548e5e9427e202e055755042a/tests/core_snap042id001.pickle
echo 'cdf19d42f962c032ca03e00bc0194311f5e5835f1907d1003a34e1aea642e1ef  examples/data/core_snap042id001.pickle' | sha256sum -c -

jaxpolrt forward --config examples/corefinder_forward.toml
```

相对路径以 TOML 文件所在目录为准。可以重复传入 `--set section.key=value` 来覆盖设置，值使用 TOML 字面量。例如，`--set 'observation.los_axis="-x"'` 将视线设为网格的负 x 方向，`--set 'observation.line_channels=33'` 更改频谱采样点数。仅使用命令行设置时，路径相对于当前目录。添加 `--print-config` 可在计算前查看解析后的配置。

默认计算文件中的整个长方体。设置 `input.core_mask_only=true` 后，使用已保存的阈值掩膜，将所选区域之外的密度置零。如果文件包含多个掩膜，可用 `input.core_mask_threshold` 选择。示例数据只有一个阈值为 `-2` 的掩膜。CoreFinder 读取器通过受限解码器读取已保存的 CoreCube 状态与 NumPy 数值数据。[CoreFinder 读取器](../jaxpolrt/corefinder.py)

<a id="configure-a-scene"></a>

## 配置场景

| 配置节 | 设置 |
| --- | --- |
| `[input]` | Python 中选择 `arrays`，文件输入选择 `npz` 或 `corefinder` 并提供路径。数据未包含网格间距或需要覆盖几何时，指定 `cell_size_m`。单位换算系数和掩膜设置适用于 CoreFinder 输入。 |
| `[dust]` | 设置 `temperature_k`、标量或逐频段的 `kappa_i_m2_kg` 和 `kappa_p_m2_kg`、`alignment`、入射黑体的 `background_temperature_k`。尘埃不透明度采用输入密度对应的单位质量作为基准。 |
| `[zeeman]` | 设置 `temperature_k`、`rest_frequency_hz`、带符号的 `coefficient_hz_per_t` 和入射黑体温度。可以直接给出高斯总速度宽度 `sigma_velocity_m_s`，也可以用 `micro_sigma_m_s` 与 `molecular_mass_kg` 计算热和微湍流展宽。指定不透明度时使用 `integrated_extinction_hz_m2_kg`。计算 LTE 不透明度时提供 `abundance_per_h2`、`einstein_a_s`、`level_energies_k`、`level_weights`、从零计数的 `upper_level` 和 `lower_level`。丰度换算取每个 H₂ 分子对应 2.8 个氢原子质量的气体。 |
| `[lines.<name>]` | 选择谱线目录、跃迁 ID 与激发或 Zeeman 模式。各模型可覆盖共用速度网格。 |
| `[observation]` | 使用 `los_axis` 选取带符号的世界坐标轴，使用 `los_axes` 选取有序列表，或使用 `[observation.oblique]` 配置正交相机。视线方向从观测者指向云内部。尘埃计算需要 `dust_frequencies_hz`。原生速度网格包含 `line_velocity_min_m_s` 和 `line_velocity_max_m_s` 两端，共有 `line_channels` 个点。可配置波束或接收通道以生成观测产物。 |
| `[run]` | 设置 `precision`、`channel_batch_size`、CLI 的 NPZ `output` 路径，以及是否用 `overwrite` 覆盖已有产物。默认精度为 `float64`。 |

省略物理配置节或将其顶级键设为 false，即可关闭相应模块。例如，用 CoreFinder 示例配置运行 `--set 'zeeman=false'` 时只计算尘埃。也可在 CLI 上通过 `--set` 提供完整配置。下面的命令从原生 SI 数据文件计算尘埃辐射，并在命令行上给定标量网格间距。

```sh
jaxpolrt forward \
  --set 'input.format="npz"' \
  --set 'input.path="my_core.npz"' \
  --set 'input.cell_size_m=1e14' \
  --set 'dust.temperature_k=15.0' \
  --set 'dust.kappa_i_m2_kg=0.01' \
  --set 'observation.los_axis="+z"' \
  --set 'observation.dust_frequencies_hz=[3.526970094e11]' \
  --set 'run.output="my_dust.npz"'
```

<a id="catalog-backed-models-and-receiver-products"></a>

### 使用谱线目录的模型与接收机产物

每个具名模型需提供 `catalog` 文件路径，以及与输出顺序一致的 `transitions` 列表。跃迁 ID 从 1 开始。在 LTE 和局域逃逸概率模型中，`abundance_per_h2` 表示分子数之比，JAXPolRT 取每个 H₂ 分子对应 2.8 个氢原子质量的气体。`micro_sigma_m_s` 为一维高斯标准差。使用 `mode` 选择激发与传输模型。

| 模式 | 谱线目录与物理模型 |
| --- | --- |
| `lte` | 使用 LAMDA 气体数据和 LTE 能级布居。提供分子丰度。 |
| `populations` | 使用 LAMDA 气体数据和外部给定的各能级数密度。在网格数组中提供 `<name>_populations_m3`，末轴为谱线目录的能级轴。 |
| `escape_probability` | 使用 LAMDA 气体数据和有限柱长的局域激发。提供丰度、`escape_length_m` 与 `collider_fractions`，后者将 LAMDA 碰撞伙伴 ID 映射到相对于 H₂ 的数目丰度。以 CO 示例目录为例，`{ "2" = 0.95, "3" = 0.05 }` 选取仲氢和正氢。每个网格单元都有独立的布居收敛标志。 |
| `nonlocal` | 通过交换笛卡尔云内的谱线辐射求稳态标量分子激发。提供丰度、`collider_fractions`，并在 `nonlocal_excitation` 中配置独立求积。每条观测跃迁都有独立的相机窗口。 |
| `triplet` | 使用 POLARIS 气体和 `zeeman_catalog` 分裂数据，适用于上下能级 Landé 因子相等的普通高斯三重线，例如 OH 主线。每条跃迁使用各自的频谱窗口。 |
| `zeeman` | 使用 POLARIS 气体和 `zeeman_catalog` 分裂数据。选中的 LTE 跃迁合用一个窗口，第一条跃迁的静止频率为窗口原点。默认包含磁光色散和自然 Lorentz 阻尼。用 `dispersion = false` 或 `damping = "none"` 控制这些项。 |
| `zeeman_populations` | 将外部给定的能级数密度用于 `zeeman` 的重叠谱线偏振传输，同时需要气体与 Zeeman 目录。 |
| `zeeman_escape_probability` | 使用气体目录中的碰撞速率计算有限柱长的局域激发，再把得到的布居用于重叠谱线偏振传输。激发设置与 `escape_probability` 相同，另需提供 Zeeman 目录。 |
| `zeeman_nonlocal` | 使用与 `nonlocal` 相同的三维标量激发，将所得各能级数密度传给重叠谱线 Zeeman 相机。提供对应的 Zeeman 目录和磁场。 |

标量 LAMDA 模型和 `zeeman_escape_probability` 可用 `levels` 保留目录最前面若干能级，省略时使用全部能级。所有模型都需要在场景中提供气体温度，或用模型的 `temperature_k` 设置。各谱线组独立计算传输，可在谱线频率加入热尘埃。反常 Zeeman 组内重叠的跃迁共用一个传输矩阵。[多谱线示例](../examples/multiline_forward.toml)

下面的命令查看仅开启 OH 的示例配置。具名模型的 `--set` 覆盖项也使用 TOML 字面量。将输入和谱线目录路径换成自己的文件后，省略 `--print-config` 即可计算。

```sh
jaxpolrt forward --config examples/multiline_forward.toml \
  --set 'input.path="/data/cloud_si.npz"' \
  --set 'lines.co=false' --set 'lines.cn=false' \
  --set 'lines.oh.catalog="/data/oh@hfs.dat"' \
  --set 'lines.oh.zeeman_catalog="/data/oh@hfs_zeeman.dat"' \
  --set 'run.output="/tmp/oh_views.npz"' --print-config
```

将 `beam_fwhm_arcsec` 设置为标量或长短轴数值对，将 `distance_m` 设置为观测者距离。可选的 `beam_position_angle_deg` 从相机 +x 向 +y 量取。波束核在天空像素中向每侧延伸 `beam_half_width` 个像素。将 `receiver_velocity_edges_m_s` 设置为严格递增、远离为正的通道边缘。接收机对原生频谱通道进行加权平均，如果配置了波束，则先做卷积。波束和接收机产物都扣除了边界背景，图像或原生频谱网格外取零对比度。

<a id="non-lte-polarized-spectra"></a>

### 非 LTE 偏振光谱

使用 `zeeman_populations` 计算外部给定能级数密度的偏振光谱。下面的 `cn_nonlte.toml` 使用固定版本 POLARIS 谱线目录，在一个窗口内计算两条 CN 跃迁。在 `cloud_cn.npz` 中提供 `density`、`velocity`、`magnetic_field` 与 `cn_populations_m3`。布居形状为 `(..., nlevel)`，前置轴可以广播到云的 XYZ 网格。末轴按完整气体目录的能级行排序，包括零布居的能级。数组值为绝对数密度，单位 m⁻³。线宽由动温和微湍流标准差决定。

```toml
[input]
format = "npz"
path = "cloud_cn.npz"
cell_size_m = 1e14

[lines.cn]
mode = "zeeman_populations"
catalog = "catalogs/cn.dat"
zeeman_catalog = "catalogs/cn_zeeman.dat"
transitions = [14, 15]
temperature_k = 10.0
micro_sigma_m_s = 180.0
line_velocity_min_m_s = -10000.0
line_velocity_max_m_s = 10000.0
line_channels = 257

[observation]
los_axis = "+z"
output_contrast = true

[run]
output = "products/cn_nonlte.npz"
```

使用 `jaxpolrt forward --config cn_nonlte.toml` 运行。

下面的 `oh_nonlte.toml` 计算受照明的 OH 局域激发，从包含碰撞数据的 `oh@hfs.dat` 气体目录中保留四个基态能级，并观测第 3 条跃迁。在 `cloud_oh.npz` 中提供 `density`、`velocity` 和 `magnetic_field`。示例使用目录中的 ID 2 和 3 选取仲氢与正氢。为局域速度相干气体选择逃逸长度，以米为单位。示例边界文件在配置频段提供射电连续谱。也可使用点源模型或其他照明输入提供连续谱。[照明文件格式](#illumination-from-toml-and-model-files)

```toml
[input]
format = "npz"
path = "cloud_oh.npz"
cell_size_m = 1e14

[lines.oh]
mode = "zeeman_escape_probability"
catalog = "catalogs/oh@hfs.dat"
zeeman_catalog = "catalogs/oh@hfs_zeeman.dat"
transitions = [3]
levels = 4
abundance_per_h2 = 1e-7
temperature_k = 10.0
micro_sigma_m_s = 80.0
escape_length_m = 1e14
collider_fractions = { "2" = 0.75, "3" = 0.25 }
excitation_radiation = "illumination"
background_temperature_k = 2.725
line_velocity_min_m_s = -500.0
line_velocity_max_m_s = 500.0
line_channels = 257

[illumination]
frequencies_hz = [1.612231e9, 1.665402e9, 1.667359e9, 1.720530e9]
boundary = "models/radio_continuum.npz"

[observation]
los_axis = "+z"
output_contrast = true

[run]
output = "products/oh_nonlte.npz"
```

气体目录按保留能级的顺序提供统计权重、上下能级、Einstein A 系数，以及局域激发所需的碰撞数据表。请让气体目录的能级和跃迁 ID 与 Zeeman 目录一致。固定版本的 OH 文件含有碰撞数据。固定版本的 CN 文件只含光谱学数据，适用于上面的指定布居示例。

| `excitation_radiation` | 局域速率平衡中的连续辐射场 |
| --- | --- |
| `blackbody` | 默认值。使用 `background_temperature_k` 在每条保留辐射跃迁处的 Planck 光子占据数。 |
| `prescribed` | 从场景 NPZ 或 Python 数组读取 `<name>_excitation_mean_intensity`。单位为 W m⁻² Hz⁻¹ sr⁻¹，形状为 `(..., ntransition)`。条目按气体目录中所有保留的辐射跃迁排列。标量或长度为 1 的末轴让这些频率使用相同强度。 |
| `illumination` | 使用总标量 `illumination_mean_intensity`，包括直接辐射、散射、热辐射与边界贡献。在所有保留辐射跃迁的静止频率处插值。应配置覆盖这些频率的频段，并使采样足以解析连续谱的变化。四能级 OH 示例的频段覆盖四条基态跃迁。保留更高的 OH 能级时，可能还需配置远红外频段。 |

三种选择都为带有有限柱长逃逸因子的局域标量布居平衡提供入射场。速率模型按统计权重分布每个能级内部的磁子能级。给定能级数密度之后，相机分别计算自发发射、含受激发射的净消光和色散，沿有序网格逐个积分仿射 Stokes 方程。净消光为零时，发射系数仍可以有限。此激发近似描述局域柱体。若布居由三维标量谱线辐射交换决定，使用 `zeeman_nonlocal`。[非局域速率方程与设置](#three-dimensional-non-local-molecular-excitation)

相机边界可独立设置，与速率平衡辐射场的选择无关。使用 `background_temperature_k` 设置相机的黑体背景，或在场景 NPZ 中通过 `<name>_boundary_iquv` 给定入射偏振。这些数组使用相机偏振基。重叠组接受一个 IQUV 向量或 `(nchannel, 4)` 数组。局域激发产物包含逐单元布居分数、收敛标志与平衡残差。偏振局域模型以及定制照明的局域模型用 `line_<name>_excitation_transition_ids` 和 `line_<name>_excitation_rest_frequency_hz` 给出保留速率的目录顺序。如果激发失败，CLI 会报告谱线组及受影响的单元数，随后中止产物写入。

```sh
jaxpolrt forward --config oh_nonlte.toml --print-config
jaxpolrt forward --config oh_nonlte.toml \
  --set 'lines.oh.excitation_radiation="prescribed"' \
  --set 'illumination=false' \
  --set 'input.path="cloud_oh_with_mean_intensity.npz"' \
  --set 'run.output="products/oh_nonlte_prescribed.npz"'
```

第一个命令去掉 `--print-config` 后，即可用配置中的照明计算。第二个命令要求替换的 NPZ 含有 `oh_excitation_mean_intensity`。谱线目录、照明、输入及输出文件路径均相对于 TOML 文件。相同的数组与配置也适用于 Python 中的 `run_forward`。

<a id="line-and-dust-transfer-at-the-same-frequencies"></a>

### 同一频率窗口中的谱线与尘埃传输

在 `[zeeman]` 或具名 `[lines.<name>]` 中设置 `dust_kappa_i_m2_kg` 以及可选的带符号 `dust_kappa_p_m2_kg`，即可在该窗口加入同一空间中的热尘埃。气体沿用其配置的激发与温度。尘埃使用 `[dust]` 和对应数组的温度与取向。每个单元先将两者的传输矩阵与发射系数相加，再推进同一个 Stokes 向量。这样会计算出射谱线与热连续谱的相互吸收，并保留二向色性和磁光项的传播顺序。

窗口不透明度单位为 m²/kg，质量基准与独立尘埃模型相同。在一个组内，所有选定的跃迁和通道使用同样的不透明度。频率相隔很远的窗口若需要不同不透明度，应使用不同具名组。谱线组的入射边界照亮整个耦合路径。`[dust]` 中的 `background_temperature_k` 适用于独立尘埃频段。只输出含耦合尘埃的谱线频率时，提供尘埃温度和取向，省略 `observation.dust_frequencies_hz` 及 `dust.kappa_i_m2_kg`。

设置 `[observation]` 的 `output_contrast = true`，为启用的产物写出直接计算的原生对比度。耦合组始终写出直接对比度。求解器用物理发射系数和入射边界推进绝对 Stokes 量。同时，以零为初值，使用局域源项 $\mathbf j-\mathbf K\mathbf S_\mathrm{bg}$ 推进 $\Delta\mathbf S=\mathbf S-\mathbf S_\mathrm{bg}$。这样可以保留强背景穿过光学厚冷层后微弱的出射强度。对于黑体边界，LTE 源项直接计算 Planck 函数之差，包括温度接近的情况。在相同频率和边界条件下，也可计算仅含连续谱的出射谱，再将其从耦合谱中扣除。

<a id="equilibrium-temperatures-and-populations"></a>

### 平衡温度与布居

尘埃处于稳态辐射平衡时，`solve_dust_equilibrium` 接受 SI 吸收谱、以 Hz 为单位的频率求积权重以及 SI 比强度入射谱。不透明度与密度采用相同质量基准。各向同性开放边界可输入标量或 `(frequency,)` 数组，有方向依赖的入射场使用 `(frequency, angle)` 数组。可以用 W/kg 给定额外沉积热。求解器用笛卡尔网格中心射线路径求 $J_\nu$，再令 $4\pi\int\kappa_\nu[B_\nu(T_d)-J_\nu]d\nu$ 等于给定的单位质量沉积热。结果含有单元温度、辐射场和局域能量残差。请分别加密空间、角度和频率求积。加热计算包含吸收与热发射。

```python
from jaxpolrt import cell_center_ray_paths, render_forward, solve_dust_equilibrium

paths = cell_center_ray_paths(fields["density"].shape, cell_size_m, directions)
equilibrium = solve_dust_equilibrium(
    heating_frequency_hz, integration_weights_hz, absorption_m2_kg,
    fields["density"], solid_angle_weights, paths, incident_spectrum,
)
images = render_forward(config, {**fields, "dust_temperature_k": equilibrium.temperature_k})
```

对重复求解进行 JAX 跟踪前，请准备几何和具名谱线目录。用于正向计算的平衡解应满足 `equilibrium.converged`。隐式微分期间保持几何固定。

对于分层云，`solve_nonlocal_slab` 在平面平行的深度网格上求解多能级布居。求解器在层间交换双向谱线辐射，并在各谱线内部采用完全再分布。所有谱线共享布居，使用各自的传输窗口。提供向下碰撞速率（s⁻¹）、分子数密度（m⁻³）、层厚、气体温度与以 m/s 表示的一维 Doppler 标准差。激发步骤使用黑体边界下的谱线辐射。所得能级布居可以传给包含同频率热尘埃的独立正向相机。

平板按世界 z 递增排序，正视光谱朝 +z 射出。`velocity_m_s` 为气体沿 +z 的笛卡尔速度。递增的 `channel_velocity_m_s` 通过 $\Delta\nu=\nu_0 v/c$ 对应递增的频率。取负值得到观测者的远离为正通道速度。提供正的方向余弦和半区间角度权重。请同时检查 `converged`、`relative_balance_error` 和 `minimum_profile_coverage`，并增加层数、角度数或通道数检查收敛。

单柱计算可将布居分数传给采用 `populations` 模式的具名谱线组。使用相同谱线目录能级，并将分数转为各能级的绝对数密度。这个示例使用 `(1, 1, ndepth)` 网格上的数组。

```python
from jaxpolrt import prepare_line_catalogs, render_forward, solve_nonlocal_slab

levels = solve_nonlocal_slab(
    energies_k, statistical_weights, upper_levels, lower_levels, rest_frequency_hz, einstein_a_s,
    collision_down_s, molecule_number_m3, layer_thickness_m, sigma_velocity_m_s, gas_temperature_k,
    velocity_m_s=gas_velocity_z_m_s, channel_velocity_m_s=channel_velocity_toward_m_s,
    mu=outward_direction_cosines, angle_weights=half_range_weights,
)
populations = (molecule_number_m3[:, None] * levels.fractions)[None, None, :, :]
catalogs = prepare_line_catalogs(config)
images = render_forward(config, {**fields, "co_populations_m3": populations}, line_catalogs=catalogs)
```

<a id="three-dimensional-non-local-molecular-excitation"></a>

### 三维非局域分子激发

选择 `mode = "nonlocal"` 生成标量谱线立方体，或选择 `mode = "zeeman_nonlocal"` 使用相同的标量激发计算偏振相机。具名组从带有碰撞数据的 LAMDA 文件中保留最前面的 `levels` 行，省略时使用全部能级。求解时包含每条保留的辐射跃迁，`transitions` 用于选择相机输出。独立的 `[lines.<name>.nonlocal_excitation]` 表定义速率方程的速度采样、角度求积、射线批量大小与求解容差。速度采样用频差速度单位积分随局域速度移动的高斯线型。`line_velocity_*` 独立控制以远离观测者为正的相机通道。

`run_forward` 和 `jaxpolrt forward` 自动准备非局域几何。重复调用 JAX 时，在 JIT 外准备谱线目录，并调用 `prepare_nonlocal_geometry(config, fields)`。将两者分别作为 `line_catalogs=` 和 `nonlocal_geometry=` 传给 `render_forward`。物质状态和速率方程的导数在相机视图之间共享。若另外配置了斜视相机，按常规方式准备该相机。

除世界网格的布居分数之外，非局域计算还保存 `line_<name>_excitation_mean_photon_occupation`、所保留的跃迁顺序、世界网格上的平衡残差，以及线型积分的两个标量极值。由于辐射耦合整个云，`line_<name>_excitation_iterations` 和 `line_<name>_excitation_converged` 都是标量。教程从生成小型 SI 云体开始，演示 CLI、读取归档、比较局域近似，并跟踪物理丰度的导数。[可运行教程](tutorials/nonlocal-3d.zh-CN.md) · [API、方程与适用范围](nonlocal_cartesian.zh-CN.md)

<a id="illumination-sources"></a>

## 照明源

辐射场可以接收弥散外部照明与离散恒星两类输入。`solve_dust_equilibrium` 接受形状为 `(frequency, angle)` 的外部方向比强度。各角度索引与传给 `cell_center_ray_paths` 的光子传播方向一致。射线从体素向上游边界反向追踪。一个角度的强度在所有边界入射位置相同。权重单位为球面度，角度求积需解析入射束的角宽。在单一频率上，笛卡尔 Rayleigh 求解器的 `incident_intensity` 可用形状为 `(angle,)` 的数组输入同类方向强度。

`prepare_point_source_paths` 接受世界 XYZ 坐标下以米为单位的源位置。用 `grid_origin_m` 给出平移后网格最小坐标的角点。点源可以在盒内，也可以在盒外。对于每组点源和网格单元中心，模块使用完整的几何距离 $r$，并仅在两点间落入网格的路径上累积光学深度。给定单位为 W/Hz 的光谱光度 $L_\nu$ 以及单位为 m$^{-1}$ 的消光系数，单颗恒星的直达通量为下式。

$$
F_\nu=\frac{L_\nu}{4\pi r^2}\,e^{-\tau_\nu},\qquad
J_{\nu,\mathrm{direct}}=\frac{1}{4\pi}\sum_{s}F_{\nu,s}.
$$

恒星自发辐射为稳态、各向同性且无偏振。不同恒星从各自的方向照亮体素。星团的每颗成员可设置独立位置，并使用黑体光度或在相同频率网格上采样的外部光谱表。点源近似要求从目标看去无法分辨恒星光球。`point_source_flux` 保留源轴以供散射计算使用。`point_source_mean_intensity` 返回直达辐射的角度平均。输入的消光系数应计入直达束的全部损失。辐射量计算使用 FP64，射线路径在 JIT 外准备。在固定几何下，光度和消光是可微的。点源恰好位于体素中心会产生奇点，应以有空间分辨率的光源处理。

```python
import jax
from jaxpolrt import (
    blackbody_spectral_luminosity, cell_center_ray_paths, point_source_flux,
    prepare_point_source_paths, rayleigh_point_source_moments, solve_rayleigh_cartesian,
)

jax.config.update("jax_enable_x64", True)
geometry = prepare_point_source_paths(density.shape, cell_size_m, stellar_positions_m)
luminosity = blackbody_spectral_luminosity(frequency_hz, stellar_temperature_k, stellar_radius_m)
direct_flux = point_source_flux(luminosity, absorption_m_inv + scattering_m_inv, geometry)
stellar_moments = rayleigh_point_source_moments(direct_flux, geometry.directions)
paths = cell_center_ray_paths(density.shape, cell_size_m, propagation_directions)
solution = solve_rayleigh_cartesian(
    absorption_m_inv[band], scattering_m_inv[band], thermal_intensity[band],
    propagation_directions, solid_angle_weights, paths,
    incident_intensity=diffuse_intensity[band], direct_moments=stellar_moments[band],
)
```

这里的 `absorption_m_inv` 和 `scattering_m_inv` 轴顺序为 `(frequency, x, y, z)`。Rayleigh 求解包含恒星场及弥散场的多次散射，并采用给定的尘埃热辐射强度。`render_rayleigh_cartesian` 可以沿相机方向传输指定的弥散背景。预备路径保存从每个源到各目标单元的线段。辐射计算分块读取频谱和各个源。尘埃性质作为显式输入。[里程碑](milestones.zh-CN.md#forward-roadmap)

<a id="illumination-from-toml-and-model-files"></a>

### 从 TOML 与模型文件配置照明

在场景中加入 `[illumination]`，也可将它用作唯一的连续谱模型。它沿配置中的观测方向计算，可以与任何具名谱线或偏振热尘埃计算一起输出。此节的频率与物质不透明度定义照明连续谱。默认相函数为 `"rayleigh"`。`"mueller"` 使用只依赖散射角的相矩阵表和标量消光，`"aligned_dipole"` 使用张量散射与消光。可选热源的温度按 `illumination_temperature_k`、`dust_temperature_k`、`temperature_k`、`[illumination].temperature_k` 的顺序取值。配置默认温度为零。

```toml
[input]
format = "npz"
path = "data/cloud.npz"
cell_size_m = 1e14

[illumination]
frequencies_hz = [3.52697e11, 6.66205e11]
optical_model = "models/dust_optics.npz"
source_model = "models/stars.toml"
boundary = "models/cloud_boundary.npz"
temperature_k = 12.0

[observation]
los_axis = "+z"
output_contrast = true

[run]
output = "products/illumination.npz"
```

外部源文件包含具名 `[sources.<name>]` 表。也可以在主 TOML 内联定义 `[illumination.sources.<name>]`。内联键会覆盖同名源的相应字段。模型路径均相对于声明路径的文件。比如下方的 `spectra/member_2.npz` 相对于 `models/stars.toml`。

```toml
[sources.member_1]
position_m = [1.2e14, 1.6e14, 2.1e14]
temperature_k = 5700.0
radius_m = 7e8

[sources.member_2]
position_m = [-8e14, 5e14, 9e14]
spectrum = "spectra/member_2.npz"
```

源的光谱可用 `temperature_k` 和 `radius_m`、NPZ `spectrum`，或按配置频段的顺序采样的 `spectral_luminosity_w_hz` 输入。位置单位为米，采用世界 XYZ 坐标。用 `grid_origin_m` 指定平移后网格最小坐标的角点。

| 文件 | 所需数组 |
| --- | --- |
| `optical_model` | 标量消光模式的文件包含一维 `frequency_hz`、`kappa_abs_m2_kg`、`kappa_sca_m2_kg`。不透明度使用与密度相同的质量基准。也可将 `kappa_abs_m2_kg` 与 `kappa_sca_m2_kg` 作为标量或逐频段值写在 TOML 中。 |
| 恒星 `spectrum` | 一维 `frequency_hz` 及 `spectral_luminosity_w_hz`。 |
| `boundary` | 一维 `frequency_hz`，以及单位为 W m$^{-2}$ Hz$^{-1}$ sr$^{-1}$、形状为 `(frequency, 6, nu, nv)` 的 `specific_intensity`。 |

文件的频率必须严格递增，并覆盖所有请求频段。读取器采用线性插值。六个边界面按 `-x,+x,-y,+y,-z,+z` 排列。对每个面，$u,v$ 为按 XYZ 排序的其余两个世界轴。各面的采样节点在 0 到 1 间均匀分布，采用双线性插值，长度为 1 的轴保持常数。对有方向的辐射束，把 `boundary_direction` 设为世界 XYZ 中光子传播方向的单位向量，把 `boundary_half_angle_deg` 设为锥体半角。求解器只在锥内的离散方向对束进行采样。默认六个离散方向为笛卡尔轴的正反方向。对窄束或强各向异性散射，提供 `directions` 和 `weights_sr` 并使权重和为 $4\pi$，再加密求积检查角度收敛。边界辐射场覆盖云的各个表面。未穿过盒体的相机子射线收到的该辐射场为零。

```sh
jaxpolrt forward --config forward.toml \
  --set illumination.sources.member_1.temperature_k=5900.0 \
  --set 'run.output="products/illumination_5900k.npz"'
```

重复执行 JAX 计算时，在 JIT 外调用 `prepare_forward_illumination(config, fields, camera=camera)`，再将所得结果用 `illumination=` 传给 `render_forward`。共用的 `run_forward` 会自动准备这些数据。用于覆盖的数组或场景 NPZ 字段为 `illumination_kappa_abs_m2_kg`、`illumination_kappa_sca_m2_kg`、`illumination_temperature_k`、`illumination_source_positions_m`、`illumination_source_luminosity_w_hz` 和 `illumination_boundary_intensity`。不透明度也可在 XYZ 上变化。光度轴为 `(frequency, source)`，遵循配置中的源顺序。微分时保持位置、网格、求积和插值布局固定。在 JIT 下可改变光度、物质场和已准备的边界强度。`forward_parameters` 也包含配置中内联给出的不透明度及温度。

相机输出 `illumination_iquv`，即 `illumination_diffuse_iquv` 与 `illumination_direct_iquv` 之和，另输出未衰减的边界面图像 `illumination_boundary_iquv`。在直达图里，将每颗恒星衰减后的光度除以 $4\pi$ 和物理像素面积，并加到该星所属像素一次。前景消光只计算恒星与观测者之间的物质。弥散图是子像素的平均，包含散射光、热发射及透射的边界光。可以用常规观测设置获取对比度和波束产物。场景数组包含轴为 `(frequency, world_x, world_y, world_z)` 的 `illumination_direct_mean_intensity`、`illumination_frequency_hz`，以及逐频段的散射残差和收敛标志。若局域激发采用照明，则同轴写出包含弥散贡献的 `illumination_mean_intensity`。输出元数据记录文件路径和 SHA-256 指纹。[里程碑](milestones.zh-CN.md#forward-roadmap)

<a id="tabulated-polarized-scattering"></a>

### 查表偏振散射

在 `[illumination]` 中设置 `phase_function = "mueller"`，使 `optical_model` 指向含不透明度的 NPZ，并在同一文件中加入下列数组。

| 键 | 形状与约定 |
| --- | --- |
| `scattering_cosine` | `(n_mu,)`，其中 $\mu=\hat{k}_{\rm in}\cdot\hat{k}_{\rm out}$ 从 `-1` 到 `+1` 严格递增，包含两端。 |
| `mueller_matrix` | `(frequency, n_mu, 4, 4)`，无量纲，Stokes 顺序为 IQUV，+Q 垂直于散射平面。 |

读取器检查随机取向、镜像对称颗粒集合的物理可行性，并要求在对角度变量作线性插值时，各输入频率满足 $\frac12\int_{-1}^{1} P_{11}(\mu)\,d\mu=1$。文件值使用提供的归一化。若通过场景或 Python 数组输入，同时使用 `illumination_scattering_cosine` 与 `illumination_mueller_matrix`，且表的首轴应已按配置频段采样。完整的 CLI 与 JAX 示例见教程。[查表散射教程](tutorials/tabulated-mueller.zh-CN.md)

`illumination_angular_conservation_error` 为每个频段的出射强度角度求积最大绝对误差，最大值在所有入射离散方向与四个入射 Stokes 分量上取。加密 `directions` 和 `weights_sr` 并比较图像，尤其是相函数有窄峰时。散射残差度量离散传输求解的收敛性，角度诊断单独衡量求积。温度、不透明度和相矩阵表均由用户提供。[详细表格格式、约定转换与数值范围](mueller_cartesian.zh-CN.md)

<a id="oriented-electric-dipole-optical-tables"></a>

### 有取向的电偶极光学表

在 `[illumination]` 中设置 `phase_function = "aligned_dipole"` 和 `optical_model` 路径。NPZ 提供 `frequency_hz`、`absorption_tensor_m2_kg`、`scattering_jones_real_sqrt_m2_kg`，以及可选的 `scattering_jones_imag_sqrt_m2_kg` 与 `retardance_tensor_rad_m2_kg`。也可以在场景 NPZ 或 Python 数组中以加前缀 `illumination_` 的系数名输入。用 `illumination_grain_frame` 给出颗粒坐标基，其各列为世界 XYZ 中的正交归一局域轴，可以全场共享，也可以逐体素指定。默认使用单位矩阵。

求解器在一次连续谱计算中包含偏振热发射、方向相关的消光和相位延迟，以及多次散射。直达恒星产物可以带有 Q、U 和 V。总连续谱平均强度可以在现有局域分子激发工作流中使用 `excitation_radiation = "illumination"`。此相函数模式要求角度求积正确积分方向的二阶矩。默认六轴满足此条件，也可使用自定义乘积求积验证角度收敛。`illumination.ray_batch_size` 控制流式体积射线块。完整示例说明输入形状、单位、张量无源性及兼容 GPU 的 JAX 跟踪接口。[取向颗粒教程](tutorials/aligned-dipole.zh-CN.md) · [光学与数值参考](aligned_dipole.zh-CN.md)

<a id="native-array-inputs"></a>

## 原生数组输入

<a id="continuous-forward-parameters"></a>

### 连续正向参数

使用经过验证的配置选择固定的物理模型、谱线目录、数组形状和相机几何。`forward_parameters(config)` 给出由连续物理量与受支持的仪器参数默认值组成的 PyTree。可以将该映射的全部或一部分用 `parameters=` 传给 `render_forward` 或 `run_forward`。诸如 `dust_temperature_k` 的数组字段优先于对应的模型温度，也优先于参数树中的对应项。

PyTree 含偏振尘埃不透明度时，需要 `magnetic_field`。即使不透明度从零开始，求导也需要磁场确定尘埃取向在像平面上的投影。CoreFinder 快照未记录磁场单位时，用 `input.magnetic_field_unit_t` 提供换算系数。纯无偏振模型可从参数子集中省略偏振不透明度。

```python
from jaxpolrt import forward_parameters, prepare_line_catalogs, render_forward

parameters = forward_parameters(config)
catalogs = prepare_line_catalogs(config)

def predict(params, data):
    return render_forward(config, data, line_catalogs=catalogs, parameters=params)

image = jax.jit(predict)(parameters, fields)
```

参数树包括已启用的不透明度、丰度、取向、热背景温度、局域逃逸长度和碰撞伙伴比例。如果已配置，则也包含波束宽度、位置角、距离、接收通道边缘以及受支持的频率或速度网格。微分时固定树结构、叶节点形状、像素几何和波束核的支撑范围。若使用斜视相机，在 JIT 外准备并传给 `render_forward`。保持参数在物理定义域内，接收通道边缘须有序。定义域边界及重叠拓扑发生变化时，导数可能仅有单侧值或无定义。[独立梯度与残差审计](scientific_review.zh-CN.md)

文件读入后使用与 Python 直接输入相同的物理字段名。原生 NPZ 采用下列数组名和 SI 单位。CoreFinder 文件在读入时转换单位。

| 键 | 形状 | 单位与含义 |
| --- | --- | --- |
| `density` | `(nx, ny, nz)` | kg m⁻³。非负质量密度。 |
| `magnetic_field` | 可广播到 `(nx, ny, nz, 3)` | T。世界坐标中的笛卡尔分量 `(Bx, By, Bz)`。Zeeman 传输和带偏振不透明度的尘埃模型均需要。 |
| `velocity` | 可广播到 `(nx, ny, nz, 3)` | m s⁻¹。谱线传输所需的世界坐标笛卡尔分量 `(vx, vy, vz)`。 |
| `cell_size_m` | 标量或 `(3,)` | m。按世界 XYZ 排列的网格间距。也可由配置给出。 |
| `temperature_k`、`dust_temperature_k`、`gas_temperature_k` | 标量或可广播到密度形状 | K。模型专用字段优先，其次为共享温度字段，最后使用模型配置中的标量默认值。 |
| `dust_alignment` | 标量或可广播到密度形状 | 可选颗粒取向程度，范围 $[0,1]$。 |

对 `[lines.co]` 等具名模型，数组 `co_temperature_k`、`co_abundance_per_h2`、`co_micro_sigma_m_s` 和 `co_escape_length_m` 可覆盖对应的模型值。模型专用温度数组优先于 `gas_temperature_k` 和 `temperature_k`。`populations` 或 `zeeman_populations` 模式需要形状为 `(..., nlevel)` 的 `<name>_populations_m3`，其前置维度可广播到网格。可选的 `velocity_variance_m2_s2` 最后一个轴为世界 XYZ 分量，表示速度协方差矩阵的对角元素。具名谱线的线型会加入视线方向方差，按各分量对应的方向余弦平方加权。局域激发使用这三个分量的平均值。可选的 `<name>_boundary_iquv` 给出相机偏振基下的入射 Stokes，可广播到模型的频谱轴。速率平衡采用 `excitation_radiation` 选择的辐射场。[非 LTE 配置](#non-lte-polarized-spectra)

用 `load_config` 读取配置文件。调用 `run_forward(config)` 会读入配置中指定的场景文件并返回 JAX 数组。也可用 `run_forward(config, fields=fields)` 直接传入数组映射。文件读入和配置应放在 JIT 外。只处理数组的 `render_forward` 可在 JIT 下执行，并对数组输入求导。此处在 Python 中显式启用 JAX FP64。CLI 从配置选择精度。

```python
import jax
import jax.numpy as jnp
from jaxpolrt import config_from_mapping, render_forward

jax.config.update("jax_enable_x64", True)
config = config_from_mapping({
    "dust": {"temperature_k": 15.0, "kappa_i_m2_kg": 0.01, "kappa_p_m2_kg": 0.001},
    "observation": {"los_axis": "+z", "dust_frequencies_hz": [3.526970094e11]},
})
fields = {
    "density": jnp.full((2, 3, 4), 1e-16),
    "magnetic_field": jnp.broadcast_to(jnp.array([1e-9, 0.0, 0.0]), (2, 3, 4, 3)),
    "cell_size_m": jnp.asarray(1e14),
}
images = jax.jit(lambda data: render_forward(config, data))(fields)
print(images["dust_iquv"].shape)
```

计算使用谱线目录时，`run_forward(config, fields=fields)` 和 `run_forward(config)` 都会自动准备目录。重复 JIT 求值时，请在被跟踪函数之外只准备一次。

```python
from jaxpolrt import load_config, prepare_line_catalogs, render_forward

config = load_config("examples/multiline_forward.toml")
catalogs = prepare_line_catalogs(config)
predict = jax.jit(lambda data: render_forward(config, data, line_catalogs=catalogs))
```

<a id="observer-convention"></a>

## 观测方向约定

视线方向 $\hat{\mathbf n}$ 从观测者指向云内部。可把地球想成深度零点，从近侧表面到远侧表面深度递增。平行射线计算只需给定这个方向。CoreFinder 网格仍使用自身的空间原点，光子从远侧沿 $-\hat{\mathbf n}$ 传播到观测者。

视线投影 $v_\mathrm{los}=\mathbf v\cdot\hat{\mathbf n}$ 与 $B_\mathrm{los}=\mathbf B\cdot\hat{\mathbf n}$ 均以**远离观测者为正**、朝向观测者为负。以 CoreFinder 示例的 `observation.los_axis="+z"` 为例，模拟坐标中的 $v_\mathrm{los}=v_z$、$B_\mathrm{los}=B_z$。射电速度约定为 $\nu=\nu_0(1-v_\mathrm{los}/c)$，因此正速度对应红移。磁场极性采用 Crutcher 等人（2010，第 1 节）的投影磁场约定。配置的 Zeeman 系数 $C_Z$ 也取决于所用的 Stokes V 约定。在光学薄、弱分裂极限，$V \simeq C_Z B_\mathrm{los}\,\mathrm{d}I/\mathrm{d}\nu$。[Crutcher 等人（2010）](https://doi.org/10.1088/0004-637X/725/1/466)

相机采用右手光子坐标基，z 轴指向观测者。对于 `los_axis="+z"`，相机各轴在模拟坐标中为 $(-x,+y,-z)$。正 Q 沿第一天空轴，正 U 从第一天空轴向第二天空轴旋转 +45°。输出的 `camera_axes_in_world` 记录完整坐标基。

旧配置键 `observation.view` 指定观测者位于网格的哪一侧。例如旧写法 `view="-z"` 等价于 `los_axis="+z"`。新配置请用 `los_axis`。两个键都省略时，默认采用旧约定的 `+z` 观测者一侧。

<a id="oblique-orthographic-camera"></a>

### 斜视正交相机

用斜视配置表代替轴向选择。`los_direction` 向量指向远离观测者的方向。可选的 `sky_up` 投影到图像平面，定义相机 +y。相机 +z 指向观测者，+x 补齐右手坐标基。视线恰好与坐标轴平行时，默认天空向上方向复用旧配置的相应坐标基。用 `pixel_size_m` 和 `image_shape` 指定像素间距与各相机轴上的像素数。两者均省略时，使用输入网格最小间距作为正方形像素边长，并使图像覆盖盒体的整个投影。

```toml
[observation.oblique]
los_direction = [1, 1, 1]
subpixels = 2
ray_batch_size = 64
column_density = true
```

每个像素使用 `subpixels` 的平方条等面积中点射线。静态笛卡尔网格遍历给出每条射线穿过各单元的精确长度。辐射传输从远到近使用这些长度，再对像素内的出射 IQUV 取平均。未命中的射线贡献入射背景。增加 `subpixels` 以检查像素面积积分的收敛性，尤其是云的陡峭边缘。调整 `ray_batch_size` 可控制工作内存。与采用端点射线的投影方法比对时，应先匹配采样位置、像素间距和视场，再逐像素比较。

设置 `column_density = true` 后，柱密度图对分段常数网格做精确的有限像素积分。

$$
\Sigma_p = \frac{1}{A_p} \sum_i \rho_i\,\operatorname{Vol}(V_i \cap P_p).
$$

其中 $V_i$ 为体素，$P_p$ 为由像素投影轮廓定义的柱体。把各像素的 $A_p\Sigma_p$ 相加得到视场内的质量。图像覆盖整个云体时，这个总和等于云的总质量。该算子也可用 `project_column` 投影其他标量体权重。有限光深 Stokes 使用上面的有序子射线计算。

对物质场求导时，在 JIT 外构造并复用相机。视角、网格形状或间距变化时重新构造。调用 `run_forward` 或 CLI 时会自动完成这一步。

```python
from jaxpolrt import prepare_forward_camera, prepare_line_catalogs, render_forward

camera = prepare_forward_camera(config, fields)
catalogs = prepare_line_catalogs(config)
predict = jax.jit(lambda data: render_forward(config, data, camera=camera, line_catalogs=catalogs))
```

要用 CLI 将已有轴向 TOML 改成斜视配置，可同时提供 `--set observation.los_axis=false` 与 `--set 'observation.oblique={los_direction=[1,1,1], subpixels=2}'`。

<a id="read-the-outputs"></a>

## 读取输出

Python 返回 JAX 数组映射。CLI 的 NPZ 文件保存同样的数组，另有一个标量字符串 `metadata_json`。元数据包含可查到的软件包版本 `jaxpolrt_version`，以及 Python 源代码的 `jaxpolrt_source_sha256`。源代码指纹由包内 `.py` 文件的相对路径和内容哈希计算，因此同一份源代码从工作区或 wheel 安装运行时会得到相同的指纹。即使版本号相同，源代码的改动也会使指纹变化。启用相应产品时会出现以下键。

| 输出 | 形状 | 含义 |
| --- | --- | --- |
| `dust_iquv`、`zeeman_iquv` | `(nfreq, nx_camera, ny_camera, 4)` | 绝对出射比强度，单位 W m⁻² Hz⁻¹ sr⁻¹，分量顺序 I、Q、U、V。 |
| `dust_contrast_iquv`、`zeeman_contrast_iquv` | `(nfreq, nx_camera, ny_camera, 4)` | 直接计算的相对入射边界 Stokes 对比度，单位相同。 |
| `dust_frequency_hz`、`line_frequency_hz` | `(nfreq,)` | 各自产品的频率，单位 Hz。 |
| `line_frequency_offset_hz` | `(nfreq,)` | 原生通道相对于 `zeeman.rest_frequency_hz` 的频差，单位 Hz。可用于频谱求导，以及使用同一参考频率定义通道边缘时的通道平均。 |
| `dust_boundary_iquv`、`zeeman_boundary_iquv` | `(nfreq, 4)` | 入射 Stokes 比强度，单位相同。从对应立方体中减去 `boundary[:, None, None, :]` 得到对比度。 |
| `line_velocity_receding_m_s` | `(nfreq,)` | 射电速度，单位 m s⁻¹。速度递增对应频率递减。 |
| `pixel_size_m` | `(2,)` | 按天空轴顺序排列、以米为单位的像素间距。 |
| `pixel_x_edges_m`、`pixel_y_edges_m` | `(nx_camera + 1,)`、`(ny_camera + 1,)` | 斜视相机像素边缘，相对于网格投影中心。 |
| `column_density_kg_m2` | `(nx_camera, ny_camera)` | 斜视相机请求时计算的精确像素平均质量柱密度。 |

```python
import json
import numpy as np

with np.load("build/corefinder/products.npz", allow_pickle=False) as product:
    metadata = json.loads(product["metadata_json"].item())
    velocity = product["line_velocity_receding_m_s"]
    frequency_offset = product["line_frequency_offset_hz"]
    stokes = product["zeeman_iquv"]
    contrast = stokes - product["zeeman_boundary_iquv"][:, None, None, :]
    print(metadata["los_axis"], metadata["observer_side"], contrast.shape)
```

元数据记录格式版本、数组轴和单位、解析后的配置，以及输入文件的校验和。对于轴向相机，`los_axis` 指向云内部，`observer_side` 指向观测者一侧。对于斜视相机，`los_direction` 为归一化的世界坐标向量，`camera_axes_in_world` 各行是光子坐标基的数值表示。`positive_los` 记录速度和 $B_\mathrm{los}$ 共用的符号约定。

具名组写出 `line_<name>_iquv`、`line_<name>_boundary_iquv`、`line_<name>_frequency_hz`、`line_<name>_frequency_offset_hz`、`line_<name>_velocity_receding_m_s` 与 `line_<name>_rest_frequency_hz`。直接对比度输出为 `line_<name>_contrast_iquv`。独立窗口的立方体、对比度、边界及两种频率网格都多一个前置跃迁轴。重叠组的这些数组只有一个通道轴。局域逃逸概率的产物包括世界网格上的 `line_<name>_population_fraction`、`line_<name>_excitation_converged`、`line_<name>_excitation_iterations` 与 `line_<name>_excitation_relative_balance_error`。已收敛的真空单元中，分数、迭代次数与平衡误差均为零。解释该模型的光谱前，请检查收敛掩膜。

多视图输出中，例如 `view_pz__line_oh_iquv` 表示 `+z` 深度方向，`view_mx__line_oh_iquv` 表示 `-x`。单一视图使用无前缀的键。世界网格上的激发结果在视图之间共享，其键始终无前缀。元数据中的 `views` 与 `catalogs` 记录相机坐标基、模型文件路径及谱线目录校验和。启用的观测产物以 `_beam_iquv` 或 `_receiver_iquv` 结尾。接收机速度边缘记录为 `receiver_velocity_edges_receding_m_s`，使用与对应立方体相同的视图前缀。

<a id="corefinder-validation"></a>

## CoreFinder 验证

完整数据生成的尘埃 IQUV 形状为 `(2, 135, 189, 4)`，OH IQUV 的形状为 `(49, 135, 189, 4)`。选取 16 条射线，穿过全部 90 个深度单元独立积分后，尘埃和 OH 的最大差值分别为 $4.20\times10^{-13}$ 和 $7.02\times10^{-14}$，相对于每个非零 Stokes 分量的峰值归一化。另有双层解析测试从两个相反视角验证传播顺序、速度符号以及圆偏振分量的正负。

<a id="dust-polarization-and-zeeman-maps"></a>

## 尘埃偏振与 Zeeman 图

导数拟合需要比概览光谱更密的频率采样。以下命令在原生 0.005 pc 像素尺度上，用完整长方体重现 385 通道的图。示例使用上面标定好的 CoreFinder TOML 及其中的输入路径。绘图脚本从正向输出的元数据中读取原始 pickle 路径。如果归档来自另一个工作区，可以添加 `--core examples/data/core_snap042id001.pickle`，使用当前工作区下载的同一份数据。

```sh
python -m pip install -e '.[prototype]'
jaxpolrt forward --config examples/corefinder_forward.toml \
  --set 'observation.line_channels=385' \
  --set 'run.output="../build/corefinder/products_fine.npz"'
python examples/corefinder_maps.py build/corefinder/products_fine.npz --output-dir build/corefinder/maps
```

尘埃图使用相对于无偏振入射背景的连续谱对比度。分母大于零处，线偏振分数为 $\sqrt{Q^2+U^2}/(I-I_\mathrm{bg})$。短线表示相机偏振基下的电场方向，角度为 $\tfrac12\operatorname{atan2}(U,Q)$，具有 $180^\circ$ 简并。此视角天空平面为 $(-x,+y)$。[尘埃偏振图](corefinder_dust_polarization.png)

OH 图用扣除背景的谱线拟合 $V=C_Z B_\mathrm{los}\,\mathrm{d}I/\mathrm{d}\nu+aI$，其中 $a$ 是额外拟合的干扰系数。随退行速度递增，拟合采用的 `line_frequency_offset_hz` 递减。给频率加常数偏移会保持 $\mathrm{d}I/\mathrm{d}\nu$ 不变。对照图显示沿同一批射线由质量加权的模拟磁场。图中包含两种磁场、带符号的差值和 Stokes V 相对残差。此无噪声计算中，两种磁场的绝对差中位数为 0.64 μG，V 相对残差中位数为 10.3%。拟合结果表示每条有限光深谱线的单磁场有效值。保持同一视场，将 385 通道减至 193 时，拟合磁场绝对变化的中位数为 0.12 μG，减至 49 时为 2.33 μG。[Zeeman 图](corefinder_zeeman.png) · [图统计](corefinder_maps_report.json)

<a id="unit-conversion-and-precision"></a>

### 单位转换与精度

快照的 `phyinfo` 以 $M_\odot\,\mathrm{pc}^{-3}$ 记录质量密度，长度和时间单位分别为 pc 和 Myr。该快照的 CoreFinder 速度单位为 pc/Myr。JAXPolRT 在读入时将这些天文单位转换为 SI，并使用给定的磁场标定。采用 g–cm–s CGS 沿 16 条采样射线独立积分尘埃传输，并将出射强度换成 SI 后，最大差异为峰值的 $2.35\times10^{-13}$。

谱线相机直接使用远离为正的速度计算频差 $\Delta\nu=(\nu_0/c)(v_\mathrm{los}-v_\mathrm{channel})$。Zeeman 频移和除以 Doppler 线宽的操作都在该相对坐标中完成。Planck 函数和输出文件仍使用绝对频率。提供外部频率网格时，请基于原生速度构造准确的频差，或在转换浮点精度之前用全精度的坐标求频差。

在 OH 1667 MHz 附近，FP32 相邻绝对频率间隔为 128 Hz，而 14.4 μG 对应的单侧 Zeeman 位移约为 14.1 Hz。在相同的 CoreFinder 49 通道频率网格上，原先用 FP32 绝对频率的结果与 FP64 的差异达到 Stokes V 峰值的 19.4%。改用原生频差后，FP32 差异为 FP64 峰值的 $3.58\times10^{-6}$，两种 FP64 实现的差异小于 V 峰值的 $2.75\times10^{-10}$。精度审计固定使用 49 通道，以保持采样不变。示例和默认计算仍采用 FP64。间隔 69.5 Hz 的 385 通道计算为全部 25,515 条视线提供有效拟合。两种 FP64 实现之间，拟合 $B_\mathrm{los}$ 绝对变化的中位数为 $6.02\times10^{-11}$ μG。

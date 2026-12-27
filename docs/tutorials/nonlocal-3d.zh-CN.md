# 三维非局域分子激发

[English](nonlocal-3d.md) · 简体中文

本教程求解运动中的三维云体的分子能级布居，并让两个相机视角共用求得的布居。场景为生成的小型类 CO 云体，配有两能级 LAMDA 格式分子谱表和黑体入射场。谱表使用示意性质的碰撞速率。定量研究应选用已发表的谱表，并充分解析所有相关的辐射跃迁。

## 1. 运行示例

[安装 JAXPolRT 并获取配套示例](../../README.zh-CN.md#快速上手)后，在仓库根目录运行下列命令。运行 CLI 与使用 NumPy 查看结果只需基础安装。[示例配置](../../examples/nonlocal_cartesian.toml) · [场景生成器](../../examples/nonlocal_cartesian_scene.py)

```sh
python examples/nonlocal_cartesian_scene.py
jaxpolrt forward --config examples/nonlocal_cartesian.toml --print-config
jaxpolrt forward --config examples/nonlocal_cartesian.toml
```

生成器写出 `build/nonlocal_cartesian/cloud.npz` 和 `build/nonlocal_cartesian/co_tutorial.dat`。正演成功后会写出 `build/nonlocal_cartesian/products.npz`。生成的云体有 24 个体素，密度和温度不均匀，三个坐标轴上均有速度梯度。布居求解在六个面采用开放边界。相机从同一云体的两侧输出 Stokes I。

输入文件、谱表和输出文件的相对路径均以 TOML 所在目录为基准。生成器的默认路径以检出的仓库为基准。`--print-config` 显示解析后的设置。若要改变输出文件或设置后重跑，可在 `--set` 选项中传入 TOML 字面值。CLI 保护已有结果，只有显式设置 `run.overwrite=true` 才会覆盖。[正演文件约定](../forward.zh-CN.md#configure-a-scene)

```sh
jaxpolrt forward --config examples/nonlocal_cartesian.toml \
  --set 'run.output="../build/nonlocal_cartesian/repeat.npz"'
```

### 文件和模型设置

| 字段或设置 | 含义 |
| --- | --- |
| `density` | 气体质量密度，单位 kg m⁻³，世界坐标轴顺序为 `(nx, ny, nz)`。 |
| `velocity` | 世界坐标下的气体速度，单位 m s⁻¹，轴为 `(nx, ny, nz, 3)`，分量为 `(vx, vy, vz)`。可以用单个 XYZ 向量指定全场统一的速度。 |
| `gas_temperature_k` | 动力学温度，单位 K。可以提供空间场，也可在模型中指定统一的 `temperature_k`。 |
| `cell_size_m` | 一个标量间距或三个规则笛卡尔网格间距，单位 m。`input.cell_size_m` 可提供或覆盖这个字段。 |
| `co_abundance_per_h2` | 名为 `co` 的模型的可选字段，覆盖 `[lines.co].abundance_per_h2`。从气体质量密度换算 H₂ 数密度时，JAXPolRT 采用每个 H₂ 分子对应 $2.8m_\mathrm{H}$ 气体质量。 |
| `catalog` | LAMDA 格式气体谱表的路径，其中需包含所选碰撞伙伴的数据。`levels` 指定保留谱表最前面的多少个能级。 |
| `transitions` | 从 1 起算的谱表跃迁编号及其在相机中的顺序。布居平衡包含保留能级之间的**全部**辐射跃迁。 |
| `collider_fractions` | 字符串形式的 LAMDA 碰撞伙伴编号与相对于 H₂ 的数丰度比之间的映射。请在所选谱表中查阅编号。示例只有一个示意 H₂ 碰撞伙伴，编号为 `1`。 |
| `micro_sigma_m_s` | 一维微湍流速度标准差，单位 m s⁻¹。热展宽由动力学温度和分子质量确定。 |
| `velocity_variance_m2_s2` | 可选 NPZ 数组，末轴为三个对角速度方差，单位 m² s⁻²。每个光子方向各自投影这些方差，得到相应的多普勒宽度平方中的贡献。 |
| `velocity_covariance_m2_s2` | 可替代对角方差数组。世界 XYZ 坐标系的对称半正定矩阵，单位 m²/s²，末两轴为 (3, 3)，可逐格提供或全局共用。 |
| `background_temperature_k` | 激发计算开放边界的入射黑体温度，也作为默认相机背景。 |

计算真实 CO 时，换用自己的 LAMDA 文件，同时修改 `levels`、`transitions` 和 `collider_fractions`，并使用场景的 SI 字段。例如，某个谱表可能把仲氢 para-H₂ 和正氢 ortho-H₂ 分别编为 `2` 和 `3`，相应配置可写 `collider_fractions = { "2" = 0.95, "3" = 0.05 }`。应以实际文件中的碰撞伙伴条目为准。向下跃迁碰撞速率系数在谱表中通常用 cm³ s⁻¹ 给出，读取时会换算为 m³ s⁻¹。[LAMDA](https://home.strw.leidenuniv.nl/~moldata/)

## 2. 分别设置激发网格和相机网格

`[lines.co.nonlocal_excitation]` 控制内部的频率和角度积分。`[observation]` 控制相机输出的通道和观测几何。可以只渲染谱线附近的一小段频带，同时使用更宽的激发网格覆盖辐射场中所有运动体素。

| 网格 | 坐标和符号 | 设置 |
| --- | --- | --- |
| 激发 | $u=c(\nu-\nu_0)/\nu_0$。正 $u$ 表示更高的频率。光子沿世界坐标中的 $\hat{n}$ 传播时，线型中心为 $u=\boldsymbol{v}\cdot\hat{n}$。 | 在 `lines.co.nonlocal_excitation` 下设置 `velocity_min_m_s`、`velocity_max_m_s` 和 `channels`。每条保留跃迁均在其静止频率处应用相同的相对速度网格。 |
| 相机 | $v_\mathrm{rec}=c(\nu_0-\nu)/\nu_0$。正速度表示远离观测者。 | 在 `[observation]` 或单独的谱线组中设置 `line_velocity_min_m_s`、`line_velocity_max_m_s` 和 `line_channels`。 |

`los_axis="+z"` 沿世界坐标 `+z` 指向**远离观测者**的方向，该相机接收的光子沿 `-z` 传播。这一视角下，正的世界分量 `v_z` 表示退行。把观测方向反转为 `-z` 会反转投影速度，也会反转相机穿过体素的次序。布居的角度求解属于场景，所有视角共享同一结果。[观测者参考系与符号](../forward.zh-CN.md#observer-convention)

### 选择激发谱网格

让频率范围覆盖最大的投影体速度，并在两侧各留出几个高斯标准差。可以先用体速度的最大模长作为所有投影的上界，两端扩展至约 `max_speed + 5 * max_width`。在**最窄的**局部多普勒宽度内至少取多个采样点。固定上下限后，增加通道数，直到能级布居和相机强度稳定。

求解器在每个体素和角度计算激发网格上的高斯线型面积。线翼截断会使面积偏小，过粗的采样也可能让面积偏大。默认 `minimum_profile_coverage=0.995` 要求采样面积在 `0.995` 至 `1.005` 之间。这个诊断量检查线型积分，所得观测量还需要单独做分辨率比较。

### 选择角度求积规则

`polar_order` 指定 `[-1,1]` 上的 Gauss–Legendre 方向余弦节点数。`azimuth_count` 指定 `[0,2π)` 上的均匀方位角采样数。示例用 `2 × 6` 个方向快速运行。请增加两项采样数并检查布居场和谱线图的变化。细薄结构和速度梯度较大时，可能需要更多角度。

自定义规则需在 `directions` 提供世界 XYZ 单位光子传播向量，并在 `weights_sr` 提供对应的正立体角权重，和为 $4\pi$。下面用紧凑的六方向规则举例。这些方向用于激发计算，相机的观测几何独立设置。

```toml
[lines.co.nonlocal_excitation]
velocity_min_m_s = -1100.0
velocity_max_m_s = 1100.0
channels = 89
directions = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
weights_sr = [2.0943951023931953, 2.0943951023931953, 2.0943951023931953, 2.0943951023931953, 2.0943951023931953, 2.0943951023931953]
```

## 3. 检查收敛和光谱

```sh
python - <<'PY'
import json
import numpy as np

with np.load("build/nonlocal_cartesian/products.npz", allow_pickle=False) as data:
    assert bool(data["line_co_excitation_converged"])
    print("iterations", int(data["line_co_excitation_iterations"]))
    print("largest rate-balance error", data["line_co_excitation_relative_balance_error"].max())
    print("profile area range", float(data["line_co_excitation_minimum_profile_coverage"]),
          float(data["line_co_excitation_maximum_profile_coverage"]))

    fractions = data["line_co_population_fraction"]
    occupations = data["line_co_excitation_mean_photon_occupation"]
    ids = data["line_co_excitation_transition_ids"]
    print("world-grid fraction shape", fractions.shape)
    print("excitation transition IDs", ids)
    print("world-grid occupation shape", occupations.shape)
    print("upper-level fraction range", fractions[..., 1].min(), fractions[..., 1].max())

    metadata = json.loads(data["metadata_json"].item())
    for view in ("pz", "px"):
        prefix = f"view_{view}__line_co"
        contrast = data[f"{prefix}_contrast_iquv"]
        velocity = data[f"{prefix}_velocity_receding_m_s"]
        line_intensity = contrast[0, ..., 0]
        integrated = np.trapezoid(line_intensity, velocity, axis=0)
        print(view, metadata["products"][f"{prefix}_contrast_iquv"]["axes"])
        print("integrated Stokes I contrast map", integrated)
PY
```

布居位于世界网格上，轴为 `(x, y, z, level)`。能级轴从 0 起算，沿用谱表的能级顺序。用于激发的平均光子占据数无量纲，轴为 `(x, y, z, excitation_transition)`，数值为 $c^2 I_\nu/(2h\nu_0^3)$ 对线型和角度求得的平均。可从 `line_co_excitation_transition_ids` 和 `line_co_excitation_rest_frequency_hz` 确认最后一轴。本例在相机和激发阶段都只有一条跃迁。多能级计算中，两阶段的跃迁列表长度可以不同。

标量相机数据立方体的轴为 `(transition, channel, camera_x, camera_y, stokes)`，比强度单位为 W m⁻² Hz⁻¹ sr⁻¹。`transition` 轴遵循 `lines.co.transitions`。后缀 `_iquv` 表示绝对出射比强度，`_contrast_iquv` 扣除了相机的入射场。无连续谱的标量相机在入射场无偏振时只产生 Stokes I。上面的积分是对速度变量积分，速度单位为 m s⁻¹。若需得到以 K km s⁻¹ 表示的积分亮温，请按照观测约定显式换算。

`line_co_excitation_converged` 是整个耦合布居解的单一标志。速率平衡误差逐体素输出，结果中也保留了全局最小和最大线型面积。这些都是数值诊断。在分子数密度和碰撞速率都为零的真空中，求解器约定输出零布居分数，射线仍可穿过真空传输辐射。

对仓库自带的基础网格，在 JAX 0.12.1 CPU FP64 下本例经过 13 次迭代收敛。最大的速率平衡误差约为 $8.7\times10^{-12}$，上能级分数约为 0.387 至 0.507。跨平台运行时，舍入误差可略有差别。

## 4. 加密网格和诊断失败

以下命令在固定材料输入时同时加密角度与激发谱，并将加密结果单独保存。两个相机保持原有的谱网格。

```sh
jaxpolrt forward --config examples/nonlocal_cartesian.toml \
  --set 'lines.co.nonlocal_excitation.polar_order=4' \
  --set 'lines.co.nonlocal_excitation.azimuth_count=8' \
  --set 'lines.co.nonlocal_excitation.channels=177' \
  --set 'run.output="../build/nonlocal_cartesian/refined.npz"'
```

对比基础和加密输出的 `line_co_population_fraction` 和 `view_pz__line_co_contrast_iquv`。若要分别估计角度误差和谱采样误差，每次只加密其中一个网格。体素中心激发规则在每个离散方向上，沿贯穿体素中心的均匀弦做精确传输积分。体素内平均强度的横向变化由这条中心弦取样，因此单体素内梯度较大时还要提高空间分辨率。

保持角度规则和相机不变，单独改变体素内求积。去掉布局覆盖可对照同阶的紧凑展开格式。

```bash
jaxpolrt forward --config examples/nonlocal_cartesian.toml \
  --set lines.co.nonlocal_excitation.chord_order=2 \
  --set 'lines.co.nonlocal_excitation.chord_layout="grouped"' \
  --set 'run.output="../build/nonlocal_cartesian/chords.npz"'
```

若要和局部逃逸概率闭合对比，可保持材料与相机设置并指定局部速度相干长度。本例取一个体素间距进行对照。长度的选择会影响局部解。

```sh
jaxpolrt forward --config examples/nonlocal_cartesian.toml \
  --set 'lines.co.mode="escape_probability"' \
  --set 'lines.co.nonlocal_excitation=false' \
  --set 'lines.co.escape_length_m=1e14' \
  --set 'run.output="../build/nonlocal_cartesian/local.npz"'
```

比较每个体素的上能级分数与相机的速度积分图，可以量化激发模型的选择对观测量的影响。非局域求解的数值验证可采用角度、通道和空间加密，或采用里程碑页记录的同条件独立参考。

```sh
python - <<'PY'
from pathlib import Path
import numpy as np

directory = Path("build/nonlocal_cartesian")
prefix = "view_pz__line_co"

def map_and_upper_fraction(filename):
    with np.load(directory / filename, allow_pickle=False) as data:
        intensity = data[f"{prefix}_contrast_iquv"][0, ..., 0]
        velocity = data[f"{prefix}_velocity_receding_m_s"]
        return np.trapezoid(intensity, velocity, axis=0), data["line_co_population_fraction"][..., 1]

basic_map, basic_upper = map_and_upper_fraction("products.npz")
for filename in ("refined.npz", "local.npz"):
    intensity, upper = map_and_upper_fraction(filename)
    peak_error = np.max(np.abs(intensity - basic_map)) / np.max(np.abs(basic_map))
    print(filename, "peak-normalized map difference", peak_error,
          "largest upper-fraction difference", np.max(np.abs(upper - basic_upper)))
PY
```

在这个示例中，同时加密频率与角度时，`+z` 方向积分图的最大变化为基础图峰值的 2.5%。选择上述局部长度时，最大变化为 19.8%。当 2.5% 的差异足以影响科学问题时，应使用更细的角度规则。

| 现象 | 检查方法 |
| --- | --- |
| 最小线型面积偏低 | 扩宽激发网格的上下限，同时保持足够细的通道间距以解析最窄高斯线型。相机速度范围可以保持原值。 |
| 最大线型面积偏高，或扩宽网格后误差更大 | 增加激发通道数。当前通道间距可能过粗，无法解析窄线。 |
| 非线性求解器达到迭代上限 | 检查线型诊断、光学深度与辐射场。若被动模型只是收敛较慢，可提高 `max_iterations`，并在采用结果前检查速率残差。默认值为 500。 |
| 速率残差很小，改变角度或通道分辨率仍会改变结果 | 继续比较分辨率。速率残差衡量当前分辨率下的离散方程。 |
| 布居收敛，但梯度出现非有限值 | 检查物理扰动、固定的真空掩码和线性求解。切向和伴随方程各自检查残差。线性系统较难求解时可增大 `linear_max_iterations`（Krylov 迭代预算），并用有限差分核对梯度。 |
| 几何准备占用内存过大 | 先用较小的裁剪和较少的角度方向。`ray_batch_size` 调节每个传输块的目标体素数。准备好的笛卡尔射线路径仍存储所有方向的几何。 |

CLI 将未收敛的非局域解报告为失败。Python 结果保留收敛状态与速率平衡诊断。速率模型要求被动谱线和有效的谱线覆盖率。一个接受的解可以包含净光学深度为零而自发发射有限的跃迁。

## 5. 对相机观测量求导

同一个配置可用于 JAX 跟踪的 Python 工作流。在 JIT 外一次性准备谱表和非局域几何。下例用标量因子改变 CO 丰度场，对积分 Stokes I 对比度求导。几何、速度求积和真空拓扑保持固定。[连续正演参数](../forward.zh-CN.md#continuous-forward-parameters)

```sh
python - <<'PY'
import jax
import jax.numpy as jnp
from jaxpolrt import (
    load_config, load_forward_fields, prepare_line_catalogs,
    prepare_nonlocal_geometry, render_forward,
)

jax.config.update("jax_enable_x64", True)
config = load_config("examples/nonlocal_cartesian.toml")
fields = load_forward_fields(config)
catalogs = prepare_line_catalogs(config)
geometry = prepare_nonlocal_geometry(config, fields)

def integrated_intensity(abundance_scale):
    perturbed = {**fields, "co_abundance_per_h2": fields["co_abundance_per_h2"] * abundance_scale}
    products = render_forward(config, perturbed, line_catalogs=catalogs, nonlocal_geometry=geometry)
    prefix = "view_pz__line_co"
    mean_spectrum = products[f"{prefix}_contrast_iquv"][0, ..., 0].mean(axis=(1, 2))
    return jnp.trapezoid(mean_spectrum, x=products[f"{prefix}_velocity_receding_m_s"])

value_and_gradient = jax.jit(jax.value_and_grad(integrated_intensity))
value, gradient = value_and_gradient(1.0)
print("integrated Stokes I contrast", float(value))
print("derivative per unit abundance scale", float(gradient))

for step in (1e-3, 1e-4):
    above, _ = value_and_gradient(1.0 + step)
    below, _ = value_and_gradient(1.0 - step)
    finite_difference = (above - below) / (2 * step)
    print("step", step, "relative derivative difference", float(abs(finite_difference / gradient - 1)))
PY
```

自动微分包括收敛的耦合能级布居的变化及其对相机有序传输的影响。每单位丰度缩放因子对应的导数约为 $2.14\times10^{-15}$，单位为积分强度。可用中心有限差分比较，并减小步长直到差异稳定。从空体素切换到有分子的体素会改变真空拓扑。本教程在同一网格上改变正丰度场。

检验微弱梯度时，可在 `[lines.co.nonlocal_excitation]` 下加入 `linear_tolerance = 1e-12`，保持丰度扰动步长和非线性容差不变，用 FP64 再运行上述 Python 计算。将梯度及其有限差分与第一次的结果比较。该参数控制隐式导数求解。只运行正演的 CLI 不计算梯度。多能级计算中，[自动局部速率矩阵预条件](../nonlocal_cartesian.zh-CN.md#隐式求解中的局部速率矩阵)可以减少三维传输的重复计算，求导期间每个体素需额外保存一个小矩阵。

## 改用偏振谱线配置

以支持碰撞的 M19 `zeeman_escape_probability` 谱线为起点，使用与之匹配的 `zeeman_catalog` 和场景中以 T 为单位的 XYZ `magnetic_field`。将模式改为 `zeeman_nonlocal`，去掉 `escape_length_m`，并设置 `excitation_radiation = "blackbody"` 或省略该键以使用默认值。在 `[lines.<name>.nonlocal_excitation]` 中提供能解析线型的激发速度网格和适当的角度求积。相机速度网格、选中的跃迁和 Zeeman 分量设置均留在同一谱线组中。相机将选定的偏振跃迁合并到同一个窗内，返回 `(channel, camera_x, camera_y, stokes)`。激发诊断记录标量速率方程中使用的完整辐射跃迁列表。OH 气体与 Zeeman 谱表设置见 M19 指南。[M19 非 LTE Zeeman 示例](../forward.zh-CN.md#non-lte-polarized-spectra)

## 物理适用范围

- M20 求解稳态的标量多能级统计平衡。谱线光子在体素间交换，高斯线型包含速度偏移，并在每条保留跃迁内采用完全频率重分布。速率平衡中，每条跃迁各自使用独立的传输窗口。
- `zeeman_nonlocal` 将上述标量母能级布居传给偏振 Zeeman 相机。使用方式与 M19 相同，包含 `zeeman_catalog`、分量图样以及每个磁子能级多重态内的统计布居。该做法适合用标量、未分裂谱线来描述激发的情况。强分裂或偏振泵浦可能需要磁子能级速率方程。
- 非局域激发阶段使用开放黑体边界。速率平衡暂不包含内部的尘埃或恒星连续谱传输、跃迁重叠和脉泽反馈。根据求解后的布居进行相机计算时，可以单独指定谱线窗口中的热尘埃模型。
- 几何准备面向规则笛卡尔网格。更换网格形状、网格间距或角度规则时重新准备几何。为分子云模型增加能级或方向时，请同时检查速率残差、线型面积、有限差分、空间分辨率和内存占用。

[M19 非 LTE Zeeman 相机与输入](../forward.zh-CN.md#non-lte-polarized-spectra) · [里程碑与验收算例](../../benchmarks/milestones.zh-CN.md#forward-roadmap) · [三维激发技术参考](../nonlocal_cartesian.zh-CN.md)

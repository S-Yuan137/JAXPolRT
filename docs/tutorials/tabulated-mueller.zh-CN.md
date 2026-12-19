# 用尘埃光学表计算偏振散射

[English](tabulated-mueller.md) · 简体中文

本教程渲染一个给定尘埃温度的小型云体。场景包括一个外部致密连续谱光源，以及覆盖两个频段的 Mueller 相矩阵表。它与 Rayleigh 散射和分子谱线示例共用 `jaxpolrt forward` 命令。场景与尘埃表均在本地生成。[正向配置](../forward.zh-CN.md#illumination-from-toml-and-model-files)

<a id="1-generate-the-scene-and-run-the-camera"></a>

## 1. 生成场景并运行相机

使用 Python 3.12 或更新版本。首次检出时，请在仓库根目录安装。软件包选用 JAX 0.12.1。若已安装 JAXPolRT，可从生成场景的命令继续。[示例 TOML](../../examples/mueller_scattering.toml) · [场景生成器](../../examples/mueller_scattering_scene.py)

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/mueller_scattering_scene.py
jaxpolrt forward --config examples/mueller_scattering.toml --print-config
jaxpolrt forward --config examples/mueller_scattering.toml
```

生成器在 `build/mueller_scattering` 下创建 `cloud.npz`、`optical_model.npz` 和 `compact_source.npz`。最后一条命令在同一目录写入 `products.npz`。`--print-config` 显示解析后的路径和配置。TOML 中的相对路径以该文件所在目录为基准。再次运行时，可指定不同的 `run.output`，或在需要覆盖现有文件时设置 `run.overwrite = true`。

云体采用密度和温度均不均匀的 $3^3$ 规则网格。相机各柱的总光学深度在 230 GHz 为 0.36–0.71，在 345 GHz 为 0.64–1.26。`los_axis = "+z"` 表示世界坐标 $z$ 正方向背离观测者。光子沿 $-z$ 传播至相机。在这个视角中，致密光源位于云体后方。解释观测结果时，请使用适合目标和材料的光学模型与光源光谱。

`cloud.npz` 中的 `density`（kg m⁻³）与 `dust_temperature_k`（K）均按 `(world_x, world_y, world_z)` 排列。`cell_size_m` 给出各世界坐标轴的网格间距，单位为 m。移动光源时修改 `illumination.sources.compact.position_m`，其世界 XYZ 坐标同样以 m 为单位。若需改变光谱，请提供包含一维 `frequency_hz` 与 `spectral_luminosity_w_hz` 的 NPZ。对于星团，可定义多个具名光源，各自指定位置与光谱。[光源和边界设置](../forward.zh-CN.md#illumination-from-toml-and-model-files)

<a id="2-supply-a-dust-model"></a>

## 2. 提供尘埃模型

在 `[illumination]` 中设置 `phase_function = "mueller"`，并令 `optical_model` 指向 NumPy NPZ 文件。若希望保留场景和光源，只换尘埃模型，可在命令行覆盖光学文件与输出路径。[场景和文件约定](../forward.zh-CN.md#illumination-from-toml-and-model-files)

```sh
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'illumination.optical_model="/path/to/dust_optics.npz"' \
  --set 'run.output="../build/mueller_scattering/custom.npz"'
```

`optical_model` 归档包含以下数组。

| 键 | 形状 | 单位和顺序 |
| --- | --- | --- |
| `frequency_hz` | `(n_frequency,)` | 频率，单位 Hz，严格递增，覆盖 `illumination.frequencies_hz` 所请求的频段。 |
| `kappa_abs_m2_kg` | `(n_frequency,)` | 非负吸收不透明度，单位 m² kg⁻¹。 |
| `kappa_sca_m2_kg` | `(n_frequency,)` | 非负总散射不透明度，单位 m² kg⁻¹。 |
| `scattering_cosine` | `(n_mu,)` | 无量纲 $\mu=\hat n_{\rm in}\cdot\hat n_{\rm out}$，从恰好 −1 严格递增至 +1。 |
| `mueller_matrix` | `(n_frequency, n_mu, 4, 4)` | 无量纲 IQUV 相矩阵。行索引为出射 Stokes，列索引为入射 Stokes。各元素可带符号。 |

两个质量不透明度须与场景的 `density` 采用同一质量基准。例如，若输入密度包含气体和尘埃总质量，不透明度也须以气体和尘埃总质量为分母。标量消光系数为 $\rho(\kappa_{\rm abs}+\kappa_{\rm sca})$。热发射项为 $\rho\kappa_{\rm abs} B_\nu(T_{\rm dust})$。示例通过场景归档提供 `dust_temperature_k`。`illumination_temperature_k` 字段可覆盖它。若场景中没有适用的温度字段，则通过 `[illumination].temperature_k` 提供默认温度。

数组接口也接受场景映射或 NPZ 中的 `illumination_scattering_cosine` 和 `illumination_mueller_matrix`。可供所有频段共用一张形状为 `(n_mu, 4, 4)` 的表，也可按配置的频段顺序提供形状为 `(n_band, n_mu, 4, 4)` 的表。采用这种方式且省略 `optical_model` 时，可在 TOML 中以标量或逐频段值指定吸收与散射不透明度。

<a id="normalization-and-polarization-basis"></a>

### 归一化和偏振基底

此相矩阵表适用于随机取向、镜像对称的颗粒，仅依赖散射角。对两条光线，表格均采用**垂直于散射平面的正 Q**。每条光线的第二天空轴由光子传播方向与第一天空轴叉乘得到。求解器先把入射天空基底转至散射基底，施加相矩阵，再转回出射天空基底。相机的正 Q 仍沿相机 x 轴。`metadata_json` 中的 `camera_axes_in_world` 记录该基底。

请使用以下从 1 开始编号的镜像对称矩阵。$P_{34}$ 把入射 V 耦合到出射 U，$P_{43}=-P_{34}$ 把入射 U 耦合到出射 V。

$$
P(\mu)=
\begin{pmatrix}
P_{11}&P_{12}&0&0\\
P_{12}&P_{22}&0&0\\
0&0&P_{33}&P_{34}\\
0&0&-P_{34}&P_{44}
\end{pmatrix}.
$$

当 $\mu=\pm1$ 时，散射平面可任意选取。两个端点都须满足 $P_{12}=P_{34}=0$，且在相应端点满足 $P_{22}=\pm P_{33}$。加载器检查这些极限、矩阵块结构，以及每个矩阵能否由物理允许的偏振变换混合得到。如果原始表的正 Q 平行于散射平面且 V 符号约定相同，可将两侧基底各旋转 90 度。此时 $P_\perp = D P_\parallel D$，其中 $D=\operatorname{diag}(1,-1,-1,1)$。转换前务必核对原始数据的圆偏振约定。

求解器将角度权重除以 $4\pi$ 后与相矩阵表相乘。各频段应归一化为

$$
\frac{1}{2}\int_{-1}^{1}P_{11}(\mu)\,d\mu=1.
$$

用 `0.5 * np.trapezoid(mueller_matrix[..., 0, 0], scattering_cosine, axis=-1)` 计算该积分。对分段线性插值，该积分公式是精确的。加载器以 $10^{-6}$ 的容差检查归一化，并保留提供的数值。在文件覆盖范围内按频率线性插值。每个频段内，相矩阵按光线夹角余弦 $\mu$ 线性插值。如果模型给出角微分散射截面矩阵，将该频段的矩阵乘以 $4\pi$ 再除以同频段总散射截面，即可得到相应的无量纲表。

生成的表混合了 Rayleigh 矩阵和各向同性退偏振分量。230 GHz 和 345 GHz 的 Rayleigh 相矩阵混合比例分别为 0.80 和 0.55。生成器在混合前，以梯形法归一化离散采样的 Rayleigh 分量。表中 $P_{34}=0$，因此示例的无偏振光源和热场给出零 Stokes V。当输入相矩阵将 V 与其他 Stokes 分量耦合时，完整传输会传播 V。

<a id="3-read-the-stokes-images-and-convergence-diagnostics"></a>

## 3. 读取 Stokes 图像和收敛诊断

每个连续谱图像的轴顺序为 `(frequency, x, y, stokes)`，SI 单位为 W m⁻² Hz⁻¹ sr⁻¹。`illumination_iquv` 是直达星光图与 `illumination_diffuse_iquv` 的和。漫射图包含散射光、热发射及透射的漫射边界光。`illumination_direct_iquv` 汇集从点源到观测者、已计入消光的光线。热发射会稀释漫射图中的偏振分数。示例启用的 `illumination_contrast_iquv` 还会扣除未衰减的边界强度。

```sh
python - <<'PY'
import json
import numpy as np

with np.load("build/mueller_scattering/products.npz", allow_pickle=False) as data:
    assert np.all(data["illumination_converged"])
    assert np.all(data["illumination_camera_valid"])
    print("bands in GHz", data["illumination_frequency_hz"] / 1e9)
    print("radiation solve residuals", data["illumination_relative_residual"])
    print("angular conservation defects", data["illumination_angular_conservation_error"])

    diffuse = data["illumination_diffuse_iquv"]
    i, q, u, v = np.moveaxis(diffuse, -1, 0)
    polarization = np.divide(np.hypot(q, u), i, out=np.zeros_like(i), where=i > 0)
    print("diffuse polarization maxima", polarization.max(axis=(1, 2)))
    print("largest absolute diffuse V", np.abs(v).max())
    print("source pixels with direct flux", np.count_nonzero(data["illumination_direct_iquv"][0, ..., 0]))
    metadata = json.loads(data["metadata_json"].item())
    print("camera axes in world coordinates", metadata["camera_axes_in_world"])
    print("image metadata", metadata["products"]["illumination_diffuse_iquv"])
PY
```

辐射求解残差衡量对离散传输方程的满足程度。角度守恒误差衡量离散**出射**立体角规则对旋转后相矩阵第一行的积分精度。对每个离散入射方向，积分行应趋于 $(1,0,0,0)$，使能量守恒与入射偏振无关。该诊断量取所有入射方向和 Stokes 分量上的最大绝对行偏差。即使求解残差很小且连续相矩阵表满足归一化，离散角度误差也可能较大。该数值只衡量角度求积。云体的完整边界能量收支需另行核对。

若某个频段求解失败，CLI 会报告第一个失败频率、方程残差及其角度积分误差。角度分辨率较粗时，前向强峰可能产生无效的 Stokes 值，即使方程残差很小。请按下文加密角度并重新检查 Stokes 图。[求解器通过条件](../mueller_cartesian.zh-CN.md#angular-conservation-and-solver-residual)

<a id="plot-the-signed-linear-polarization"></a>

### 绘制带符号的线偏振

安装 Matplotlib 后，可使用相同的带符号色标绘制第二个频段的漫射 Q 和 U，并绘制线偏振分数。归档中的 x 轴在 y 轴之前。转置使相机 x 对应图中的横轴。

```sh
python -m pip install -e '.[prototype]'
python - <<'PY'
import matplotlib.pyplot as plt
import numpy as np

with np.load("build/mueller_scattering/products.npz", allow_pickle=False) as data:
    frequency_ghz = data["illumination_frequency_hz"][1] / 1e9
    i, q, u, v = np.moveaxis(data["illumination_diffuse_iquv"][1], -1, 0)

linear = np.divide(np.hypot(q, u), i, out=np.full_like(i, np.nan), where=i > 0)
limit = np.max(np.abs([q, u]))
fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
for ax, stokes, label in zip(axes[:2], (q, u), ("Q", "U"), strict=True):
    signed = ax.imshow(stokes.T, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_title(label)
fig.colorbar(signed, ax=list(axes[:2]), label="W m⁻² Hz⁻¹ sr⁻¹")
fraction = axes[2].imshow(100 * linear.T, origin="lower", cmap="viridis", vmin=0)
axes[2].set_title("Linear polarization")
fig.colorbar(fraction, ax=axes[2], label="%")
for ax in axes:
    ax.set(xlabel="Camera x pixel", ylabel="Camera y pixel")
fig.suptitle(f"Diffuse emission at {frequency_ghz:g} GHz")
fig.savefig("build/mueller_scattering/polarization.png", dpi=140)
PY
```

<a id="4-refine-the-angles-and-compare-a-physical-model"></a>

## 4. 加密角度并对照物理模型

默认使用六个坐标轴方向，立体角权重相等。以更高角度分辨率比较漫射角向解时，请同时提供 `illumination.directions` 和 `illumination.weights_sr`。单位向量表示世界 XYZ 中的光子传播方向。权重为正且总和为 $4\pi$。示例采用两个极角余弦 Gauss–Legendre 节点和八个方位角采样点。

```sh
python - <<'PY'
import json
import subprocess
import numpy as np

mu, weight = np.polynomial.legendre.leggauss(2)
phi = 2 * np.pi * np.arange(8) / 8
directions = [
    [np.sqrt(1 - m*m) * np.cos(p), np.sqrt(1 - m*m) * np.sin(p), m]
    for m in mu for p in phi
]
weights = np.repeat(weight, phi.size) * (2 * np.pi / phi.size)
subprocess.run([
    "jaxpolrt", "forward", "--config", "examples/mueller_scattering.toml",
    "--set", 'illumination.volume_geometry="sweep"',
    "--set", f"illumination.directions={json.dumps(directions)}",
    "--set", f"illumination.weights_sr={json.dumps(weights.tolist())}",
    "--set", 'run.output="../build/mueller_scattering/refined.npz"',
], check=True)
PY
```

这里的 `"sweep"` 沿 16 个漫射方向逐一推进全网格，观察方向保持不变。若要核对传播实现，请保留相同的 16 个方向和权重，把 `"sweep"` 换成 `"streamed"` 并另存为 `refined_streamed.npz`，对照两个文件的 `illumination_diffuse_iquv` 和 `illumination_relative_residual`。若要核对角度收敛性，请比较六方向与 16 方向的结果。[扫描原理与内存开销](../scattering_scalability.zh-CN.md#斜向扫描)

将角度守恒误差与各张漫射 I、Q 和 U 图一并比较。下表为此示例在 FP64 下的近似结果。

| 频段 | 六方向角度误差 | 16 方向角度误差 | 漫射线偏振分数峰值，六方向 → 16 方向 |
| --- | ---: | ---: | ---: |
| 230 GHz | $6.10\times10^{-6}$ | $9.79\times10^{-7}$ | 6.65% → 6.75% |
| 345 GHz | $4.20\times10^{-6}$ | $6.73\times10^{-7}$ | 4.38% → 4.74% |

即使角度守恒误差很小，偏振峰值的变化仍然可见。请逐步加密角度网格。如果不同体素间的物理量变化较大，也需重新做空间分辨率对照。若相矩阵表存在前向峰，应同时增加表格在峰附近的角度采样及角度求积点数。仅加密角度求积仍会保留粗相矩阵表的插值误差。

若要单独考察相函数的影响，可在场景、不透明度和入射场相同的条件下运行解析 Rayleigh 模型。示例表包含各向同性退偏振分量，因此与 Rayleigh 对照相比，偏振和强度可产生物理上的差别。

```sh
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'illumination.phase_function="rayleigh"' \
  --set 'run.output="../build/mueller_scattering/rayleigh.npz"'
```

| 现象 | 检查项目 |
| --- | --- |
| 加载器报告相矩阵归一化错误 | 核实输入是已归一化的相矩阵、微分散射截面，还是以单位角度表示的表。在散射角余弦上进行梯形积分，且所有元素使用同一归一化。 |
| 加载器报告镜像对称性、端点协变性或相干性无效 | 检查表中的 IQUV 顺序、散射平面约定和端点行。确认颗粒模型满足仅依赖散射角且镜像对称的接口要求。 |
| 计算收敛，但增加角度后偏振改变 | 逐一对比更细角网格上的 Stokes 图，检查相矩阵表在角度变化剧烈处的采样。 |
| 求解器报告频段失败 | 核实光学深度、不透明度和相矩阵表的角度归一化。排查失败计算时，可在 Python 中读取诊断量。CLI 会在写出结果前拒绝失败频段。 |

<a id="5-differentiate-the-camera-in-python"></a>

## 5. 用 Python 对相机观测量求导

统一 Python 接口读取同一个 TOML。先在 `jit` 外预处理辐照几何，然后在固定路径和相矩阵表网格的条件下连续改变材料输入。此处参数同时缩放两个频段的质量散射不透明度。观测量为第一个频段空间平均的漫射 Stokes I。导数计入了耦合多次散射解、入射光衰减和相机传输的变化。

```sh
JAX_ENABLE_X64=1 python - <<'PY'
import jax
import jax.numpy as jnp
import numpy as np
from jaxpolrt import load_config, load_forward_fields, prepare_forward_illumination, render_forward

config = load_config("examples/mueller_scattering.toml")
fields = load_forward_fields(config)
geometry = prepare_forward_illumination(config, fields)
with np.load(config.illumination.optical_model, allow_pickle=False) as optics:
    scattering = jnp.asarray(optics["kappa_sca_m2_kg"])

def mean_diffuse_i(scale):
    scene = {**fields, "illumination_kappa_sca_m2_kg": scale * scattering}
    products = render_forward(config, scene, illumination=geometry)
    return jnp.mean(products["illumination_diffuse_iquv"][0, ..., 0])

observable = jax.jit(mean_diffuse_i)
value, derivative = jax.value_and_grad(observable)(1.0)
step = 1e-4
finite_difference = (observable(1.0 + step) - observable(1.0 - step)) / (2 * step)
print(float(value), float(derivative), float(finite_difference))
PY
```

FP64 示例中的观测量约为 $2.88843\times10^{-17}$ W m⁻² Hz⁻¹ sr⁻¹，对无量纲缩放因子的导数约为 $7.80881\times10^{-18}$，单位相同。中心差分独立验证该导数。在 JAX 中变化物理表格元素时，请固定预处理的余弦节点，并在参数化中保持归一化、端点和相干性约束。

该求解器使用固定笛卡尔网格、标量消光和稳态弹性散射。每个频段使用一张全空间共用的、仅依赖散射角的相矩阵。独立的尘埃偏振模型使用外部提供的取向并产生自身的 `dust_iquv`。三维求解会存储每个体素和每个离散方向的漫射 IQUV。增加角度采样会扩大辐射状态和入射–出射方向对的数量。请在外部建立颗粒温度与尘埃性质的模型，再把得到的材料场提供给传输求解器。[按模块查找教程](README.zh-CN.md) · [里程碑与验证算例](../../benchmarks/milestones.zh-CN.md#m21a-validation-for-tabulated-polarized-scattering)

## 6. 减少散射迭代的工作内存

先运行第 1 步。原场景的 27 个体素都散射。为演示稀疏场景，另存一份带真空层的云，两次求解都读取同一份新文件。示例表的两个频段都有正的散射不透明度，所以非零密度计数就是本例所需的容量。实际模型中只要散射系数非零，即使非常微弱，也要计入。

```sh
python - <<'PY'
from pathlib import Path
import numpy as np

root = Path("build/mueller_scattering")
with np.load(root / "cloud.npz") as source:
    cloud = dict(source)
cloud["density"][0] = 0.
np.savez(root / "masked.npz", **cloud)
print(np.count_nonzero(cloud["density"]))
PY
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'input.path="../build/mueller_scattering/masked.npz"' \
  --set 'run.output="../build/mueller_scattering/full.npz"'
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'input.path="../build/mueller_scattering/masked.npz"' \
  --set 'illumination.mueller_preconditioner="isotropic"' \
  --set illumination.mueller_active_cells=18 \
  --set 'run.output="../build/mueller_scattering/restricted.npz"'
python - <<'PY'
import numpy as np

images = []
for name in ("full", "restricted"):
    with np.load(f"build/mueller_scattering/{name}.npz") as result:
        assert result["illumination_converged"].all()
        print(name, result["illumination_relative_residual"])
        images.append(result["illumination_diffuse_iquv"])
print(np.max(np.abs(images[0] - images[1])) / np.max(np.abs(images[0])))
PY
```

这里比较漫射 IQUV，避免直达星光掩盖误差。FP64 CPU 上差值相对峰值约为 $4.6\times10^{-12}$。把上限设成 17 并选一个新的输出路径，CLI 会拒绝写入结果。若所有体素都散射，省略 `mueller_active_cells`。高光深时可单独使用 `mueller_preconditioner = "isotropic"`，再试 `krylov_restart = 4` 并核对收敛。若所有方向都无法分辨局域逃逸和吸收，应细化空间网格。[公式与限制](../scattering_scalability.zh-CN.md#mueller-求解参数)

## 7. 保留完整角度场并缩小 GMRES 迭代基

用第 1 步生成的原始稠密云体。以下命令同时打开两个选项，便于直接和原来的文件对照。实际调优时建议每次只改一项。也可以把参数写进 TOML 的 `[illumination]`，去掉键名前的 `illumination.`。

```sh
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'illumination.mueller_preconditioner="diffusion"' \
  --set illumination.mueller_angular_rank=9 \
  --set 'run.output="../build/mueller_scattering/dense-modes.npz"'
python - <<'PY'
import numpy as np

images = []
for name in ("products", "dense-modes"):
    with np.load(f"build/mueller_scattering/{name}.npz") as result:
        assert result["illumination_converged"].all()
        print(name, result["illumination_relative_residual"])
        images.append(result["illumination_diffuse_iquv"])
print(np.max(np.abs(images[0] - images[1])) / np.max(np.abs(images[0])))
PY
```

CPU FP64 下两个频段均收敛，漫射图的最大差值为参考峰值的 $1.66\times10^{-11}$。这个小例子用于核对配置和观测量。性能对照见[较大合成云体的基准](../../benchmarks/extreme_mueller.zh-CN.md)。

* 内存紧张时先试 `krylov_restart = 4`。如果短重启导致迭代停滞，恢复原重启长度，再试 `mueller_angular_rank = 9`。本例有六个方向，每个 GMRES 向量为每个体素保存 9 个系数，完整基需要 24 个。求解结果仍包含全部六个方向的 IQUV。
* 高反照率、高光深时，在相同迭代预算下对比 `"diffusion"` 和 `"isotropic"`。扩散修正耦合相邻体素，在透明区域可能增加开销。
* 保持容差不变。完整残差未达标时，提高秩或移除此设置，与参考解重新对照。逐项检查较弱的偏振分量和将要使用的梯度。[求解公式与适用范围](../scattering_scalability.zh-CN.md#稠密角度场和高光深)

## 8. 为局部散射云体生成单视角图像

先按第 6 步生成 `masked.npz` 和 `full.npz`。这个例子的 27 个体素中有 18 个参与散射。使用自己的云体时，逐频段统计 `density * kappa_sca_m2_kg` 非零的体素数，弱散射体素也要计入，取各频段的最大值。输入文件中仍须保留原有的吸收和发射体素。

```sh
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'input.path="../build/mueller_scattering/masked.npz"' \
  --set illumination.mueller_active_cells=18 \
  --set illumination.mueller_camera_only=true \
  --set 'illumination.mueller_preconditioner="isotropic"' \
  --set 'run.output="../build/mueller_scattering/camera.npz"'
python - <<'PY'
import numpy as np

images = []
for name in ("full", "camera"):
    with np.load(f"build/mueller_scattering/{name}.npz") as d:
        assert d["illumination_converged"].all() and d["illumination_camera_valid"].all()
        print(name, d["illumination_relative_residual"])
        images.append(d["illumination_diffuse_iquv"])
print(np.max(abs(images[1] - images[0])) / np.max(abs(images[0])))
PY
```

这个 CPU FP64 例子的最大差值约为参考峰值的 $4.63\times10^{-12}$。紧凑求解检查选中体素的残差，完整求解检查整个方向场，因此两个残差可有差别，两者均须收敛。直达星光图和边界处理保持不变。

只有单个观测方向且散射区域较小时，可以使用此模式。选择 GMRES 和 `"diagonal"` 或 `"isotropic"`，省略 `mueller_angular_rank`。如需漫射平均强度驱动激发、多视角或跨散射区域变化的高阶导数，请移除 `mueller_camera_only`。新增散射体素的系数再小，也可能超过上限，应在改动云体前增加容量。[如何保留零散射处的一阶导数](../scattering_scalability.zh-CN.md#局部散射与单相机求解)

# 从取向尘埃云生成偏振图

[English](aligned-dipole.md) · 简体中文

本示例计算穿过一团尘埃云的两个连续谱频段。颗粒参考系沿视线扭转。云后的致密点源既照亮尘埃云，也出现在相机图像中。模型包含偏振吸收和热发射、双折射，以及多次电偶极散射。示例的光学系数用于演示传输，密度、温度和颗粒参考系均由输入给定。[光学数据格式与方程](../aligned_dipole.zh-CN.md)

## 生成场景并运行

使用 Python 3.12 或更高版本。若当前环境尚未安装 JAXPolRT，请从仓库根目录安装。JAXPolRT 使用 JAX 0.12.1。

```sh
python -m pip install -e .
python examples/aligned_dipole_scene.py
jaxpolrt forward --config examples/aligned_dipole.toml --print-config
jaxpolrt forward --config examples/aligned_dipole.toml
```

生成器在 `build/aligned_dipole` 中写出 `cloud.npz` 和 `optical_model.npz`。最后一条命令会在同一目录生成 `products.npz`。场景是一个 $3^3$ 的长方体 SI 体素网格，密度和温度均不均匀，双轴颗粒参考系随位置倾斜和扭转。对初始无偏振的测试光束，关闭局部发射时，有效柱光学深度 $-\log(I_\mathrm{out}/I_\mathrm{in})$ 在 230 GHz 为 0.70–1.07，在 345 GHz 为 0.95–1.45。`los_axis = "+z"` 指向远离观测者的方向，因此光子沿 $-z$ 传播。光源从 $+z$ 一侧照入。直达星光初始无偏振，穿过取向扭转的前景后产生 Q、U 和 V。[示例 TOML](../../examples/aligned_dipole.toml) · [场景生成器](../../examples/aligned_dipole_scene.py) · [观测方向约定](../forward.zh-CN.md#observer-convention)

## 使用自己的光学数据

在统一的 `[illumination]` 配置段选择模型。用 `optical_model` 指定光学模型文件，并以 Hz 指定观测频段。输入相对路径以 TOML 所在目录为基准。以下配置读取示例生成的文件。

```toml
[input]
format = "npz"
path = "../build/aligned_dipole/cloud.npz"

[illumination]
phase_function = "aligned_dipole"
frequencies_hz = [2.30e11, 3.45e11]
optical_model = "../build/aligned_dipole/optical_model.npz"
ray_batch_size = 8
```

CLI 覆盖项使用 TOML 值。试用其他模型时，可另设输出路径保留前一次结果。

```sh
jaxpolrt forward --config examples/aligned_dipole.toml \
  --set 'illumination.optical_model="/absolute/path/to/my_dipoles.npz"' \
  --set 'run.output="../build/aligned_dipole/custom.npz"'
```

模型归档必须包含 `frequency_hz`、`absorption_tensor_m2_kg` 和 `scattering_jones_real_sqrt_m2_kg`。若模型提供相应系数，可同时传入 `retardance_tensor_rad_m2_kg` 和 `scattering_jones_imag_sqrt_m2_kg`。光学系数的质量基准须与场景密度一致。吸收张量的轴为 `(frequency, 3, 3)`，Jones 振幅的轴为 `(frequency, channel, 3, 3)`。每个通道对应一个复散射振幅，完整角分布及相应的散射消光均由同一组振幅推导。若模型没有弹性散射，传入一个全零通道。[单位、张量与校验](../aligned_dipole.zh-CN.md#optical-model-and-grain-frame)

场景包含以 kg m⁻³ 为单位的 `density`、以 m 为单位的 `cell_size_m` 和以 K 为单位的 `dust_temperature_k`。通过 `illumination_grain_frame` 提供颗粒参考系，可以是全场共享的一个正旋转矩阵，也可以逐体素提供，轴为 `(world_x, world_y, world_z, 3, 3)`。矩阵的列是颗粒本体坐标轴在世界坐标中的分量。还可以通过带 `illumination_` 前缀的原生数组输入逐体素光学系数。在 `[illumination.sources.<name>]` 中以世界 XYZ 坐标、米为单位设置恒星位置。示例给定各频段的光度，单位为 W Hz⁻¹。同一工作流也支持光源频谱文件、黑体参数、多个命名光源和定向的面边界照明。[光源与边界文件](../forward.zh-CN.md#illumination-from-toml-and-model-files)

## 检查 Stokes 数据产品

每幅图像的轴为 `(band, camera_x, camera_y, stokes)`，最后一轴按 IQUV 排列，比强度单位为 W m⁻² Hz⁻¹ sr⁻¹。总图像 `illumination_iquv` 等于漫射图像和直达图像之和。漫射部分包含热发射、散射光和透过介质的边界照明。直达部分包含沿各自前景路径经过偏振消光的未分辨恒星像。对比度图扣除了未经衰减的漫射边界。正 Q 由相机 $+x$ 轴定义。

```sh
python - <<'PY'
import json
import numpy as np

with np.load("build/aligned_dipole/products.npz", allow_pickle=False) as archive:
    assert archive["illumination_converged"].all()
    assert archive["illumination_camera_valid"].all()
    print("bands in GHz", archive["illumination_frequency_hz"] / 1e9)
    print("solve residual", archive["illumination_relative_residual"])
    print("angular conservation defect", archive["illumination_angular_conservation_error"])
    i, q, u, v = np.moveaxis(archive["illumination_diffuse_iquv"], -1, 0)
    p_linear = np.divide(np.hypot(q, u), i, out=np.full_like(i, np.nan), where=i > 0)
    p_circular = np.divide(v, i, out=np.full_like(i, np.nan), where=i > 0)
    print("largest linear fraction", np.nanmax(p_linear, axis=(1, 2)))
    print("signed circular fraction ranges", np.nanmin(p_circular, axis=(1, 2)),
          np.nanmax(p_circular, axis=(1, 2)))
    print("sky basis in world XYZ", json.loads(archive["metadata_json"].item())["camera_axes_in_world"])
PY
```

在每个频段，求解残差衡量离散多次散射方程满足的程度。角度诊断衡量电偶极散射损失与发射的角积分恒等式。默认六轴规则可以满足能量恒等式，增加射线方向后图像结构仍可能变化。[诊断量定义](../aligned_dipole.zh-CN.md#iteration-angular-quadrature-and-diagnostics)

使用六轴规则时，示例两个频段的漫射线偏振度峰值分别为 12.85% 和 9.47%。有符号的漫射 V/I 在 230 GHz 为 +7.19% 至 +12.91%，在 345 GHz 为 +6.96% 至 +13.00%。这些数值对应本示例选定的材料和光源。

要快速查看有符号偏振，可以用同一个色标绘制第二个频段的漫射 Q、U 和 V。图像数组先存储 x 轴，绘图时将每幅图转置，使相机 x 轴为横轴。安装 Matplotlib 后运行以下命令。

```sh
python -m pip install -e '.[prototype]'
python - <<'PY'
import matplotlib.pyplot as plt
import numpy as np

with np.load("build/aligned_dipole/products.npz", allow_pickle=False) as archive:
    maps = archive["illumination_diffuse_iquv"][1, ..., 1:]
    frequency = archive["illumination_frequency_hz"][1] / 1e9
limit = np.max(np.abs(maps))
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
for index, (ax, label) in enumerate(zip(axes, ("Q", "U", "V"), strict=True)):
    plotted = ax.imshow(maps[..., index].T, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set(title=f"Stokes {label}", xlabel="Camera x pixel", ylabel="Camera y pixel")
fig.colorbar(plotted, ax=list(axes), label="W m⁻² Hz⁻¹ sr⁻¹")
fig.suptitle(f"Diffuse polarization at {frequency:g} GHz")
fig.savefig("build/aligned_dipole/diffuse_quv.png", dpi=140)
PY
```

## 加密角度求积

自定义规则需提供 XYZ 世界坐标中的单位光子方向和正的立体角权重，单位为 sr，权重和为 $4\pi$。下面的命令用两个 Gauss–Legendre 极角节点和八个方位角替换默认六轴，并将每个体积射线块设为四条射线。在离散设置固定时，块大小可以调节内存和运行时间。

```sh
python - <<'PY'
import json
import subprocess

import numpy as np

mu, w_mu = np.polynomial.legendre.leggauss(2)
phi = 2 * np.pi * np.arange(8) / 8
directions = [[np.sqrt(1-m*m)*np.cos(p), np.sqrt(1-m*m)*np.sin(p), m] for m in mu for p in phi]
weights = np.repeat(w_mu, phi.size) * (2*np.pi/phi.size)
subprocess.run([
    "jaxpolrt", "forward", "--config", "examples/aligned_dipole.toml",
    "--set", f"illumination.directions={json.dumps(directions)}",
    "--set", f"illumination.weights_sr={json.dumps(weights.tolist())}",
    "--set", "illumination.ray_batch_size=4",
    "--set", 'run.output="../build/aligned_dipole/refined.npz"',
], check=True)

with np.load("build/aligned_dipole/products.npz") as coarse, np.load("build/aligned_dipole/refined.npz") as fine:
    c = coarse["illumination_diffuse_iquv"]
    f = fine["illumination_diffuse_iquv"]
    relative = np.max(np.abs(f - c), axis=(1, 2)) / np.max(np.abs(f), axis=(1, 2))
    print("maximum change over respective Stokes peaks", relative)
PY
```

本例中，16 方向规则算得的 345 GHz 漫射 I、Q、U 和 V 图像相对原规则的最大变化分别为各自加密结果峰值的 3.5%、37%、21% 和 6.9%。两种分辨率的守恒诊断均在舍入精度附近。请分别比较各 Stokes 图像、角积分诊断和求解残差，继续加密直到关心的观测量稳定。对空间可分辨的云体，还应单独改变体素大小。外部边界光束很窄时，角度规则也需要在光束范围内取样。

## 对物理参数求导

从同一个 TOML 一次性准备固定几何，用正的比例因子同时缩放两个频段的吸收张量。观测量为平均漫射 I。其导数包含热发射、直达光和漫射光衰减以及散射场重求解的贡献。

```sh
JAX_ENABLE_X64=1 python - <<'PY'
import jax
import jax.numpy as jnp
import numpy as np
from jaxpolrt import load_config, load_forward_fields, prepare_forward_illumination, render_forward

config = load_config("examples/aligned_dipole.toml")
fields = load_forward_fields(config)
geometry = prepare_forward_illumination(config, fields)
with np.load(config.illumination.optical_model, allow_pickle=False) as optics:
    absorption = jnp.asarray(optics["absorption_tensor_m2_kg"])

@jax.jit
def mean_diffuse_i(factor):
    scene = {**fields, "illumination_absorption_tensor_m2_kg": factor * absorption}
    products = render_forward(config, scene, illumination=geometry)
    return products["illumination_diffuse_iquv"][0, ..., 0].mean()

value, derivative = jax.value_and_grad(mean_diffuse_i)(1.0)
step = 1e-4
difference = (mean_diffuse_i(1 + step) - mean_diffuse_i(1 - step)) / (2 * step)
print("value, JAX derivative and centered difference", float(value), float(derivative), float(difference))
np.testing.assert_allclose(derivative, difference, rtol=3e-5)
PY
```

示例的平均漫射 I 为 $5.466\times10^{-17}$ W m⁻² Hz⁻¹ sr⁻¹，吸收缩放因子的导数约为 $2.530\times10^{-17}$，单位相同。FP64 下中心有限差分的相对差约为 $2.8\times10^{-10}$。`mean_diffuse_i` 在固定光学频段与拓扑时接受一个连续系数。如果要改变颗粒取向，请用旋转参数化来保持参考系正交且右手定向。[电偶极张量参考](../aligned_dipole.zh-CN.md) · [教程目录](README.zh-CN.md)

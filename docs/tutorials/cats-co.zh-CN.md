# 固定 CATS 云体范围，计算 CO 谱线图

[English](cats-co.md) · 简体中文

先求解一次三维非局域激发，再从三个视角分别计算 CO(1–0) 和 CO(2–1)。随后保持云体的物理边界不变，比较不同分辨率下的结果。本例计算有限光深下的标量谱线传输，输出原生数组。

## 1. 生成云体并校验气体谱表

请使用包含 `examples/cats_co.toml` 的仓库版本，并从仓库根目录运行所有命令。在新建的 Python 3.12 或更高版本环境中，可用 `python -m pip install .` 安装与本例配套的求解器和 CLI。[安装选项](../../README.zh-CN.md#快速上手)

[场景生成器](../../examples/cats_co_scene.py)使用仓库内的 CATS Cho-ENO `b1p.1` 模型 `t_900` 快照裁剪块，世界坐标三轴均取零基索引 `[120:136]`。使用数据时请引用 [Burkhart 等（2020）](https://doi.org/10.3847/1538-4357/abc484)和 [Cho-ENO 目录](https://www.mhdturbulence.com/cho)列出的文献。[数据说明](../../examples/data/README.zh-CN.md#cats-cho-eno-裁剪块)附完整引用、原始 FITS 文件链接与单位换算。

```sh
python -m examples.cats_co_scene --fetch-catalog
```

命令写出 `build/cats_co/cloud.npz`。`--fetch-catalog` 会在同一目录下缺少 `molecule_co.inp` 时下载 [RADMC-3D 固定版本的 LAMDA 格式 CO 表](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp)，并核验 SHA-256。已有文件会就地校验，校验失败时保留原件。离线使用时预先把所列谱表放在该目录。若要使用自己的谱表，省略此选项，在正演时用 `--set 'lines.co.catalog="/path/to/co.dat"'` 指定本地文件，同时核对能级数、跃迁和碰撞伙伴编号。

## 2. 求解布居并计算两条谱线

```sh
jaxpolrt forward --config examples/cats_co.toml --print-config
jaxpolrt forward --config examples/cats_co.toml
```

[配置文件](../../examples/cats_co.toml)及 `--set` 覆盖项中的相对路径均以 TOML 所在目录为基准。默认输出为 `build/cats_co/products.npz`。CLI 默认保护已有结果。不同实验应指定不同输出文件名。

- 云体边长为 0.125 pc，气温为 10 K。原始 MHD 模拟采用周期边界。本例在六个面采用开放辐射边界，入射为 2.725 K 黑体。气体密度和速度采用[示例设定的 SI 尺度](../../examples/cats_data.py)。
- 设定 CO/H₂ 丰度为 10⁻⁴。此表中碰撞伙伴 `2` 和 `3` 分别是仲氢和正氢，示例假设数密度占比依次为 0.95 和 0.05。表内注明碰撞数据来自 Flower（2001）与 Wernli 等（2006），含外推值。前六个能级间全部辐射跃迁参与统计平衡，相机选取目录编号 `[1, 2]`。
- 激发采用 8 个极角求积节点、12 个方位角和 97 个频率采样，频率偏移换算为速度后覆盖 ±2100 m/s。相机使用 129 道，覆盖 ±2000 m/s。视线正方向指向远离观测者的一侧。沿 `-z` 观察时，退行速度为 `-v_z`，光子沿 `+z` 传播。[坐标约定](../forward.zh-CN.md#observer-convention)

## 3. 检查收敛并生成积分图

每个相机的对比度数组按 `(跃迁, 谱道, 图像 x, 图像 y, Stokes)` 排列，末轴为 IQUV。无偏振入射下，标量模型仅产生 I。后缀 `_contrast_iquv` 表示扣除入射光谱后的结果，`_iquv` 表示含背景的出射光谱。

```python
import numpy as np

maps = {}
with np.load("build/cats_co/products.npz", allow_pickle=False) as data:
    if not data["line_co_excitation_converged"].item():
        raise RuntimeError("CO excitation failed")
    print("iterations", data["line_co_excitation_iterations"].item())
    print("max rate residual", data["line_co_excitation_relative_balance_error"].max())
    print("profile area range", data["line_co_excitation_minimum_profile_coverage"].item(),
          data["line_co_excitation_maximum_profile_coverage"].item())
    print("population shape", data["line_co_population_fraction"].shape)
    print("excitation IDs", data["line_co_excitation_transition_ids"])
    for axis in "xyz":
        prefix = f"view_m{axis}__line_co_"
        velocity = data[prefix + "velocity_receding_m_s"]
        intensity = data[prefix + "contrast_iquv"][..., 0]
        w = np.trapezoid(intensity, x=velocity, axis=1)
        maps["-" + axis] = w
        print("-" + axis, "mean W for CO(1-0), CO(2-1)", w.mean(axis=(-2, -1)))

print("CO(2-1) map along -z", maps["-z"][1])
```

这里的 $W=\int (I_\nu-I_{\nu,\mathrm{bg}})\,dv_{\mathrm{rec}}$ 单位为 (W m⁻² Hz⁻¹ sr⁻¹)(m s⁻¹)。若要得到 K km s⁻¹ 形式的积分亮温，需指定亮温定义并转换速度单位。默认计算中，`maps` 每个视角的数组形状为 `(2, 4, 4)`。由于像素等面积，对最后两轴取算术平均即为视场均值。三个视角共用世界坐标下的布居场，其轴为 `(x, y, z, 能级)`。

## 4. 每次只加密一项

将角度求积从 8×12 加密到 12×16，共 192 个方向，与基准使用的规则一致。保持云体和谱表不变，比较每个视角的两条线。

```sh
jaxpolrt forward --config examples/cats_co.toml \
  --set lines.co.nonlocal_excitation.polar_order=12 --set lines.co.nonlocal_excitation.azimuth_count=16 \
  --set 'run.output="../build/cats_co/angles192.npz"'
```

若要复核 192 方向的结果，可继续用极向阶数 16、方位角数 24，并同时比较积分亮度与逐谱道谱形。比较两个空间网格时，先保持角度规则一致。[角度与空间配对对照](../../benchmarks/cats_co_angular.zh-CN.md)

后续可在各次独立计算中分别尝试 `--set lines.co.levels=9`、`--set lines.co.nonlocal_excitation.channels=193` 或 `--set observation.line_channels=257`。平衡残差小说明当前离散下的统计平衡求解已达到要求。还需查看线型积分范围，检查线翼是否截断、线芯是否充分解析，并在加密后对比 $W$ 和光谱。[激发与相机网格](nonlocal-3d.zh-CN.md)

空间加密时，将同一物理范围的云体生成为 8³ 网格。用独立目录保存新输入，避免覆盖原始云体。

```sh
python -m examples.cats_co_scene --size 8 --output-dir build/cats_co/grid8
jaxpolrt forward --config examples/cats_co.toml \
  --set 'input.path="../build/cats_co/grid8/cloud.npz"' \
  --set 'run.output="../build/cats_co/grid8/products.npz"'
```

将 `--size` 改为 `16`，换用 `grid16` 目录即可使用裁剪块的原生分辨率。逐像素比较前，先把较细图像上对应同一粗像素的区域做面积平均。例如 8³ 计算中某视角的两条谱线积分图为 `w8`，使用 `w8.reshape(2, 4, 2, 4, 2).mean(axis=(2, 4))` 即可与 4×4 图像对齐。

粗粒化守恒总质量、动量和速度二阶矩的各个对角分量。生成器提供质量加权平均速度与未解析运动的方差 `velocity_variance_m2_s2`。求解器将方差投影到各射线方向，并与热展宽方差和标准差为 85 m/s 的微湍流方差相加。这个高斯近似省略了非对角协方差、非高斯速度结构与粗网格内部的气体排列顺序。因此平均后光深和激发仍可能变化。可另用 `--model smooth` 在相同物理范围内对连续可分离密度场和线性速度场计算解析单元矩，作为第二组空间检验。[分辨率研究及适用范围](../../benchmarks/milestones.zh-CN.md#m23-co)

要保留全部六个独立速度二阶矩，可使用相同的固定谱表运行以下命令。

```sh
python -m examples.cats_co_scene --full-covariance --output-dir build/cats_co/tensor
jaxpolrt forward --config examples/cats_co.toml \
  --set 'input.path="../build/cats_co/tensor/cloud.npz"' \
  --set 'run.output="../build/cats_co/tensor/products.npz"'
```

生成器对各格相对均速的速度残差求质量加权外积平均，以 `velocity_covariance_m2_s2` 替代三个方差。三个轴向相机的投影宽度均不变，但激发的 96 个方向含斜向射线，因此布居和图像仍会变化。

在上述 4³ CPU 双精度算例（JAX 0.12.1）中，两组均迭代 33 次，平衡残差低于 2.3e−11，最小覆盖率高于 0.9999999。布居最大绝对差除以对角组全局峰值为 0.329%。六张积分亮度差图中，以各对角组峰值归一化的最大变化为 0.791%。这些数值只衡量固定离散条件下对交叉项的敏感性。高斯近似仍会遗漏[子格线型结构](../../benchmarks/cats_co_subcell.zh-CN.md)。

验证导数时令 D 为 Σ 的对角矩阵，将输入写成 D + t(Σ − D)。在 t = 0.5 对 `render_forward` 求导并重新求解中心差分端点。步长 0.002 和 0.001 下，各图以自身 JVP 峰值归一化的最大导数偏差分别为 4.36e−7 和 1.09e−7。此处扰动的是协方差。

若想区分网格采样与气体结构的影响，可参考[空间细分对照](../../benchmarks/cats_co_spatial.zh-CN.md)。其中一组把每个母格原样复制为八个子格，再重新求解布居。这样可以在气体不变时测量激发对空间分辨率的敏感性。 [体素求积与表层细分实验](../../benchmarks/cats_co_p0.zh-CN.md)进一步比较精度、运行时间和丰度导数。表层细分仍属于研究基准。TOML 默认使用中心弦，可按[三维教程](nonlocal-3d.zh-CN.md)选择体素内多弦求积。关于光深切面位置、内存开销和导数收敛，见[表层参考解与多层细分](../../benchmarks/cats_co_layers.zh-CN.md)。

### 隐式求导内存

对较大的三维算例，用 `--set lines.co.nonlocal_excitation.krylov_restart=16` 或在 TOML 同一节写入 `krylov_restart = 16`，可以限制每个 GMRES 周期保留的基向量数。省略时保留默认求解器。该选项只影响导数计算，需核验收敛。见[求解器说明](../nonlocal_cartesian.zh-CN.md)和[深层与气体分辨率对照](../../benchmarks/cats_co_depth.zh-CN.md)。

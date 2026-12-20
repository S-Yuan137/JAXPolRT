# 相邻视线的气体如何改变 OH Zeeman 光谱

[English](oh-nonlocal.md) · 简体中文

这个实验只做两次正演。先计算一条视线的 Stokes V，再把相邻视线内一个体素的气体密度提高 1%。目标视线没有穿过改动的体素，为什么光谱还会改变？

气体吸收来自其他方向的谱线辐射，因而邻近区域会影响目标视线上的分子激发。JAXPolRT 先在三维云中联合求解统计平衡与辐射场，再以这些布居沿相机射线依次传播四个 Stokes 分量。固定温度、速度、磁场和 OH/H₂ 丰度后，改变气体密度同时改变碰撞伙伴和 OH 分子数密度。

## 1. 从文件生成光谱

[安装并取得配套示例](../../README.zh-CN.md#快速上手)后，在仓库根目录运行。生成器只需 NumPy，基础安装即可完成正演，无须下载外部谱表。

```sh
python examples/oh_nonlocal_scene.py
jaxpolrt forward --config examples/oh_nonlocal.toml --print-config
jaxpolrt forward --config examples/oh_nonlocal.toml
```

[生成器](../../examples/oh_nonlocal_scene.py)在 `build/oh_nonlocal/` 写出 SI 场 `cloud.npz`、LAMDA 格式气体表 `gas.dat` 和磁分量表 `splitting.dat`。CLI 成功后在同一目录写出 `products.npz`。[TOML](../../examples/oh_nonlocal.toml) 中的相对路径以配置文件所在目录为准。更换输入路径时可用 `--set 'input.path="/path/to/cloud.npz"'`。再次运行时可选用新文件名 `--set 'run.output="../build/oh_nonlocal/repeat.npz"'`，或明确用 `--set run.overwrite=true` 覆盖旧文件。

| 本例的设置 | 物理含义 |
| --- | --- |
| `density`、`gas_temperature_k`、`velocity`、`magnetic_field` | 世界网格为 2×2×3，体素边长 2×10¹⁴ m。密度用 kg m⁻³，气温 10 K，速度用 m s⁻¹，磁场用 T。矢量末轴为 (x,y,z)。 |
| `lines.oh.mode = "zeeman_nonlocal"` | 1667.359 MHz，保留两个母能级和跃迁编号 3。热展宽与 42 m/s 微湍流标准差按方差相加。 |
| `lines.oh.nonlocal_excitation` | 六面入射为 2.725 K 黑体。12 个方向、81 个激发采样，覆盖 ±850 m/s。未分裂标量谱线按高斯线型决定激发。 |
| `observation` | 相机单独取 51 道，覆盖 ±500 m/s。沿深度变化的横向磁场产生 Q、U，纵向场为 +14.4 μG。传播包括有限光深、自然阻尼和色散。 |

## 2. 先核实相机朝向和求解状态

```python
import json
import numpy as np

with np.load("build/oh_nonlocal/products.npz", allow_pickle=False) as data:
    meta = json.loads(data["metadata_json"].item())
    assert data["line_oh_excitation_converged"].item()
    print(meta["camera_axes_in_world"], meta["stokes_order"])
    print("max residual", data["line_oh_excitation_relative_balance_error"].max())
    print("populations", data["line_oh_population_fraction"].shape)
    velocity = data["line_oh_velocity_receding_m_s"]
    contrast = data["line_oh_contrast_iquv"]
    print("cube", contrast.shape)
    print("peak |I,Q,U,V| at (0,0)", np.max(np.abs(contrast[:, 0, 0, :]), axis=0))
```

`los_axis="+z"` 表示从观测者向云内看，退行速度为正，指向远离观测者的磁场为正。光子沿 −z 到达相机。相机基底为 (−x,+y,−z)，所以零基图像像素 `(0,0)` 对应世界坐标 `(1,0,z)`，传播顺序为 z = 2、1、0。体素 `(0,0,1)` 在隔壁一列。更换视角后应重新检查元数据中的基底。

`line_oh_population_fraction` 的轴是世界 (x,y,z,能级)。`line_oh_excitation_mean_photon_occupation` 的末轴是跃迁。相机光谱形状为 `(51,2,2,4)`，轴为 (谱道,图像 x,图像 y,IQUV)，单位为 W m⁻² Hz⁻¹ sr⁻¹。`line_oh_iquv` 含边界辐射，`line_oh_contrast_iquv` 为扣除边界的谱。黑体入射没有偏振，二者只在 I 上有物理差别。弱信号请直接读取对比度。

## 3. 改变一个体素，重新求解整盒布居

下列代码可在仓库根目录单独执行。两次正演共用谱表和固定几何，分别求解激发。无需损失函数、反向传播或参数拟合。

```python
import jax
import jax.numpy as jnp
import numpy as np
import jaxpolrt as rt

jax.config.update("jax_enable_x64", True)
cfg = rt.load_config("examples/oh_nonlocal.toml")
fields = rt.load_forward_fields(cfg)
catalogs = rt.prepare_line_catalogs(cfg)
geometry = rt.prepare_nonlocal_geometry(cfg, fields)
density = jnp.asarray(fields["density"])

@jax.jit
def spectrum(scale):
    rho = density.at[0, 0, 1].multiply(scale)
    result = rt.render_forward(
        cfg, dict(fields, density=rho),
        line_catalogs=catalogs, nonlocal_geometry=geometry,
    )
    return result["line_oh_contrast_iquv"][:, 0, 0, 3], result["line_oh_excitation_converged"]

v0, ok0 = spectrum(1.0)
v1, ok1 = spectrum(1.01)
assert bool(ok0 & ok1)
delta = np.asarray(v1 - v0)
print("peak |delta V| / peak |V| (%)", 100 * np.max(np.abs(delta)) / np.max(np.abs(v0)))
```

比较整条差谱绝对峰值与原 V 谱绝对峰值，两者可位于不同谱道。这个比例度量场景对指定扰动的响应。逐道除以 V 会在过零处失去意义。固定逃逸长度的局域模型只根据本地条件决定激发，因此目标谱应保持不变。[独立参考、局域对照与谱图](../../benchmarks/milestones.zh-CN.md#m22-oh)

**加密激发方向。** 教学用的 12 个方向足以检查实现。视线外的小信号对求积规则更敏感，不能仅凭平衡残差或 V 峰值判断方向数已足够。以下命令在相同云体上改为 8×24 = 192 个方向。若要比较两次正演的差谱，在上面的 Python 代码中也要将同样两个覆盖项传给 `load_config`，再重新准备几何。

```sh
jaxpolrt forward --config examples/oh_nonlocal.toml \
  --set lines.oh.nonlocal_excitation.polar_order=8 \
  --set lines.oh.nonlocal_excitation.azimuth_count=24 \
  --set 'run.output="../build/oh_nonlocal/fine.npz"'
```

## 4. 识别失败和适用范围

刻意把迭代上限降至一次，用新的输出路径运行以下命令。此例应报告非局域激发未收敛、以非零状态退出且不写文件。实际计算可检查最大平衡残差和线型积分范围。若缺失线翼，先扩大激发窗口，并相应增加采样数以保持分辨率。

```sh
jaxpolrt forward --config examples/oh_nonlocal.toml \
  --set lines.oh.nonlocal_excitation.max_iterations=1 \
  --set 'run.output="../build/oh_nonlocal/rejected.npz"'
```

谱线数据取自 [POLARIS 固定版本 OH 表](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas)中的 `oh@hfs.dat` 与 `oh@hfs_zeeman.dat`。原能级 2 和 4 映射为 1 和 2，间隔按静止频率设定。取 OH/H₂ = 10⁻⁵ 和示意性的 10 K 碰撞退激发系数 3×10⁻¹² cm³ s⁻¹，用于构造有明显光深的测试。磁子能级按统计权重布居，分裂只进入相机。解释真实 OH 云还需检验更多能级、碰撞数据、泵浦与角度和频率收敛。本例不覆盖磁子能级取向、反转放大或分裂谱线对激发的反馈。[非局域激发假设与方程](../nonlocal_cartesian.zh-CN.md) · [多视角 CO 教程](nonlocal-3d.zh-CN.md)

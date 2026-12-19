# 用 CATS 裁剪块计算分子云偏振

[English](cats-cloud.md) · 简体中文

本教程读取仓库附带的 $16^3$ CATS 裁剪块，取自 Cho–ENO MHD 模拟 `b1p.1` 的 `t_900` 快照。从两个理想相机视角计算 850 μm 热尘埃和 OH 1667 MHz 静止频率处的普通 Zeeman 三重线。数据说明列出了论文引用、原始快照链接、裁剪索引和单位换算。[CATS 数据与引用](../../examples/data/README.zh-CN.md)

## 从仓库运行

[安装 JAXPolRT 并获取配套示例](../../README.zh-CN.md#快速上手)后，在仓库根目录运行下列命令。转换脚本采用与 CATS 基准相同的密度、速度、磁场和长度标度，将模拟数据转换为 SI。

```sh
python -m examples.cats_scene
jaxpolrt forward --config examples/cats_forward.toml
```

转换脚本写出 `build/cats/cloud.npz`。TOML 以 `examples/` 为基准解析相对路径，读取该文件并写出 `build/cats/products.npz`。谱线和尘埃参数可以在 TOML 中修改，也可用命令行覆盖。裁剪块随 GitHub 仓库分发。Python 分发包提供计算库。

尘埃模型采用 18 K 和给定的不透明度及对齐效率。谱线模型采用 10 K、95 m/s 的高斯速度弥散与给定的 LTE 积分不透明度，峰值光深约为 1。这些量是针对无量纲 MHD 数据选取的示例物理参数。求解器沿每条射线计算有限光深下的 Stokes 传播。[TOML 配置](../../examples/cats_forward.toml)

## 读取原生 Stokes 数组

```python
import jax
import numpy as np
from jaxpolrt import linear_polarization

jax.config.update("jax_enable_x64", True)
with np.load("build/cats/products.npz", allow_pickle=False) as data:
    dust = data["view_pz__dust_contrast_iquv"][0]
    line = data["view_pz__zeeman_contrast_iquv"]
    velocity_m_s = data["view_pz__line_velocity_receding_m_s"]

q, u = dust[..., 1], dust[..., 2]
fraction = linear_polarization(dust).fraction
stokes_v = line[..., 3]
```

`q`、`u` 和 `fraction` 均为 $16\times16$ 的像平面图。`stokes_v` 包含 41 个速度谱道。这些数组是相对入射黑体的对比度。绝对出射 IQUV 对应 `view_pz__dust_iquv` 和 `view_pz__zeeman_iquv`。前缀 `view_px__` 选取深度轴沿世界坐标 `+x` 的视角。速度与 $B_{\rm los}$ 沿所选深度轴远离观察者时为正。[输出约定](../forward.zh-CN.md#observer-convention)

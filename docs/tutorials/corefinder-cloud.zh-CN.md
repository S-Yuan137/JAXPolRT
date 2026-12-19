# 从 CoreFinder 云核计算尘埃偏振与 OH Zeeman

[English](corefinder-cloud.md) · 简体中文

本教程从 CoreFinder 的 CoreCube pickle 读取云核，使用轴向理想相机计算 450 和 850 μm 热尘埃辐射及 1667.359 MHz 的 LTE OH 谱线。产物包括原生 Stokes 数组、尘埃偏振图和带符号的有效视线磁场图。[示例 TOML](../../examples/corefinder_forward.toml) · [示例目录](../../examples/README.zh-CN.md)

## 1. 下载并计算快照

[安装 JAXPolRT 并获取配套示例](../../README.zh-CN.md#快速上手)后，在仓库根目录运行下列命令。绘图脚本使用 `prototype` 额外依赖中的 Matplotlib。固定版本快照为 $135\times189\times90$ 网格，间距为 0.005 pc。[CoreFinder 快照](https://github.com/S-Yuan137/CoreFinder/blob/e28ef77c03b624b548e5e9427e202e055755042a/tests/core_snap042id001.pickle)

```sh
python -m pip install 'JAXPolRT[prototype]'
curl -fL --create-dirs -o examples/data/core_snap042id001.pickle \
  https://raw.githubusercontent.com/S-Yuan137/CoreFinder/e28ef77c03b624b548e5e9427e202e055755042a/tests/core_snap042id001.pickle
echo 'cdf19d42f962c032ca03e00bc0194311f5e5835f1907d1003a34e1aea642e1ef  examples/data/core_snap042id001.pickle' | sha256sum -c -
jaxpolrt forward --config examples/corefinder_forward.toml
```

读取器将以 $M_\odot\,\mathrm{pc}^{-3}$ 计的密度和以 pc/Myr 计的速度转换为 SI。TOML 将 5.044982 个磁场代码单位标定为 14.4 μG，即每个代码单位为 $2.854321383108998\times10^{-10}$ T。计算采用模拟中的 10 K 气体温度、估算的 12 K 尘埃温度，以及指定的尘埃不透明度、取向和 OH 丰度。TOML 中的 OH 跃迁参数来自固定版本的 POLARIS 目录。[读取器实现](../../jaxpolrt/corefinder.py) · [OH 谱线目录](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs.dat) · [Zeeman 谱线目录](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs_zeeman.dat)

默认计算文件中的整个长方体。设置 `input.core_mask_only=true` 可以将保存的掩膜以外的密度置零。如果快照含多个掩膜，可用 `input.core_mask_threshold` 选择阈值。此快照只有一个阈值为 `-2` 的掩膜。通过 `observation.los_axis` 可按带符号的世界坐标轴选择视角，例如 `--set 'observation.los_axis="-x"'` 使视线沿负 x 方向指入云内。[配置选项](../forward.zh-CN.md#configure-a-scene) · [观测方向约定](../forward.zh-CN.md#observer-convention)

## 2. 读取原生 Stokes 数组

正向命令写出 `build/corefinder/products.npz`。默认产物包含两个尘埃频段和 49 个 OH 通道，各立方体的末轴顺序为 `(I, Q, U, V)`。要获得相对入射背景的对比度，可减去配置中的入射边界。

```python
import numpy as np

with np.load("build/corefinder/products.npz", allow_pickle=False) as data:
    dust = data["dust_iquv"] - data["dust_boundary_iquv"][:, None, None, :]
    oh = data["zeeman_iquv"] - data["zeeman_boundary_iquv"][:, None, None, :]
    frequency_offset_hz = data["line_frequency_offset_hz"]

q, u = dust[..., 1], dust[..., 2]
stokes_v = oh[..., 3]
print(dust.shape, oh.shape)
```

尘埃和谱线数组的形状分别是 `(2, 135, 189, 4)` 和 `(49, 135, 189, 4)`。当背景很亮、信号很弱时，可加入 `--set observation.output_contrast=true`，读取直接求得的 `dust_contrast_iquv` 和 `zeeman_contrast_iquv`，避免相减两个数值接近的强度。远离观测者的视线速度和磁场为正。默认的 `los_axis="+z"` 使相机天空基底在模拟坐标中为 $(-x,+y)$。[输出字段与单位](../forward.zh-CN.md#read-the-outputs)

## 3. 绘制尘埃图与视线磁场图

弱 Zeeman 拟合中的频谱导数需要更密的通道。以下命令将 385 通道计算另存为一个归档，再传给绘图示例。`--set` 中的输出路径相对于 TOML 目录。如果归档来自另一个工作区，请在绘图命令添加 `--core examples/data/core_snap042id001.pickle`。脚本会验证快照与归档中记录的输入校验和一致。

```sh
jaxpolrt forward --config examples/corefinder_forward.toml \
  --set 'observation.line_channels=385' \
  --set 'run.output="../build/corefinder/products_fine.npz"'
python examples/corefinder_maps.py build/corefinder/products_fine.npz --output-dir build/corefinder/maps
```

连续谱图显示带符号的 Stokes Q 和 U，以及分母为正时的线偏振分数 $\sqrt{Q^2+U^2}/(I-I_\mathrm{bg})$。短线表示相机偏振基底下的电场矢量角 $\tfrac12\operatorname{atan2}(U,Q)$，具有 $180^\circ$ 简并。

OH 图用扣除背景后的谱线拟合 $V=C_Z B_\mathrm{los}\,\mathrm{d}I/\mathrm{d}\nu+aI$，其中 $a$ 是额外拟合的干扰系数。使用 `line_frequency_offset_hz` 求频谱导数。随退行速度递增，频差递减。拟合得到的是有限光深出射谱线的有效磁场。输出并列显示这一有效磁场、模拟中的柱质量加权磁场、两者的带符号差值，以及 Stokes V 的相对残差。解释拟合前，请检查残差与通道加密的影响。[绘图示例源码](../../examples/corefinder_maps.py) · [归档图与验证](../../benchmarks/results/corefinder-validation.zh-CN.md)

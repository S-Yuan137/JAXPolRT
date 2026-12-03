# JAXPolRT 教程

[English](README.md) · 简体中文

`jaxpolrt forward` 命令与 Python 的 `run_forward` 函数共用同一套 TOML 结构。按已有数据和目标观测量选择教程。全部示例使用 SI 数组和 JAX 0.12.1，各教程会随命令说明物理假设。[安装与首个数组示例](../../README.zh-CN.md#安装与运行)

## 运行可自动生成数据的示例

使用 Python 3.12 或更新版本，在仓库根目录安装一次，然后运行任意一组生成脚本和对应的 TOML。以下三个示例均在本地生成场景和模型输入。运行成功后，会在 `build/` 的对应子目录生成 `products.npz`。

```sh
python -m pip install -e .

python examples/nonlocal_cartesian_scene.py
jaxpolrt forward --config examples/nonlocal_cartesian.toml

python examples/mueller_scattering_scene.py
jaxpolrt forward --config examples/mueller_scattering.toml

python examples/aligned_dipole_scene.py
jaxpolrt forward --config examples/aligned_dipole.toml
```

## 选择工作流

| 我想做什么 | 实操指南 |
| --- | --- |
| 加载 SI 场景或 CoreFinder pickle，并选择视角 | [场景配置](../forward.zh-CN.md#configure-a-scene) · [CoreFinder 示例](../forward.zh-CN.md#run-the-corefinder-example) · [斜向正交相机](../forward.zh-CN.md#oblique-orthographic-camera) |
| 运行仓库附带的 MHD 裁剪块 | [CATS 尘埃与 Zeeman 教程](cats-cloud.zh-CN.md) · [数据与引用](../../examples/data/README.zh-CN.md) |
| 生成偏振尘埃连续谱图和 OH Zeeman 图 | [CoreFinder 尘埃与 Zeeman 图](../forward.zh-CN.md#dust-polarization-and-zeeman-maps) · [尘埃热辐射 API 与示例](../../README.zh-CN.md#光学薄尘埃热辐射) |
| 输入恒星光谱和方向照明 | [光源、尘埃光学表和边界图](../forward.zh-CN.md#illumination-from-toml-and-model-files) · [直角网格 Rayleigh 示例](../../README.zh-CN.md#直角网格上的-rayleigh-散射) |
| 使用自定义尘埃模型计算偏振散射 | [生成双频段相矩阵、加入恒星并细化角度采样](tabulated-mueller.zh-CN.md) · [相矩阵格式及求解器参考](../mueller_cartesian.zh-CN.md) |
| 模拟定向颗粒及前景引起的恒星偏振 | [模拟颗粒坐标系扭转的云并计算成像导数](aligned-dipole.zh-CN.md) · [电偶极张量参考](../aligned_dipole.zh-CN.md) |
| 指定能级布居或求解局域分子激发 | [OH 和 CN 非 LTE 配置示例](../forward.zh-CN.md#non-lte-polarized-spectra) · [CO 逃逸概率基准](../../README.zh-CN.md#非-lte-co-激发和成像) |
| 求解云内三维非局域分子激发 | [生成分子云、计算两个视角并对丰度微分](nonlocal-3d.zh-CN.md) · [求解器参考](../nonlocal_cartesian.zh-CN.md) |
| 用 Python 求解温度或布居平衡 | [尘埃平衡和平行平板分子激发](../forward.zh-CN.md#equilibrium-temperatures-and-populations) |
| 应用波束、光谱通道或干涉采样 | [波束和接收机配置](../forward.zh-CN.md#catalog-backed-models-and-receiver-products) · [Stokes 图像与可见度](../../README.zh-CN.md#stokes-图像与干涉可见度) |

正向计算指南说明配置优先级、数组形状和归档元数据。里程碑记录与解析解和锁定修订版本的外部软件所做的比较。回归测试运行了三维非局域教程的生成脚本和 TOML，也检查了激发窗口覆盖不足时在写出归档前报告失败。[正向计算指南](../forward.zh-CN.md) · [里程碑报告](../milestones.zh-CN.md)

# JAXPolRT

[English](README.md) · 简体中文

JAXPolRT 是面向天体物理的可微偏振辐射转移原型。它计算模型云中由尘埃热辐射、分子谱线和多次散射产生的出射 Stokes 量。JAX 数组接口与 TOML 命令行工作流共用同一套物理模型。

[软件文档](docs/README.zh-CN.md) · [配置示例](examples/README.zh-CN.md) · [教程](docs/tutorials/README.zh-CN.md) · [科学基准](benchmarks/README.zh-CN.md)

## 快速上手

使用 Python 3.12 或更高版本，从 [PyPI](https://pypi.org/project/JAXPolRT/) 安装 Python 接口和命令行工具。使用 NVIDIA GPU 时请参阅 [CUDA 安装说明](docs/cuda.zh-CN.md)。

```sh
python -m pip install JAXPolRT
jaxpolrt forward --help
```

### 获取示例

示例脚本、TOML 配置和 CATS 数据随仓库分发。要运行与已安装软件包配套的示例，可按版本标签将仓库克隆到新目录。

```sh
version=$(python -c 'from importlib.metadata import version; print(version("JAXPolRT"))')
git clone --depth 1 --branch "v$version" https://github.com/S-Yuan137/JAXPolRT.git
cd JAXPolRT
```

### 运行示例

在仓库根目录运行合成云算例，计算尘埃 Stokes 图、Zeeman 光谱立方体，以及对密度和磁场缩放因子的导数。

```sh
JAX_ENABLE_X64=1 python examples/molecular_cloud.py
```

接着可用仓库附带的 CATS MHD 裁剪块，从两个视角进行有限光深计算。场景生成器将模拟数组转换为 SI，命令行将出射 Stokes 及其相对于背景的对比度写入 `build/cats/products.npz`。

```sh
python -m examples.cats_scene
jaxpolrt forward --config examples/cats_forward.toml
```

教程说明了模型的物理假设，以及如何读取 $Q$、$U$、偏振分数和 Zeeman $V$。[CATS 教程](docs/tutorials/cats-cloud.zh-CN.md) · [数据来源与引用](examples/data/README.zh-CN.md)

## 模型与接口

- **连续谱与谱线。** 支持尘埃热发射和二向色消光、有限光深 Zeeman 传输、含色散的重叠磁分量，以及谱线与尘埃的联合传播。[传输 API](docs/transport.zh-CN.md)
- **分子激发。** 支持 LTE、外部给定布居、局域逃逸概率和三维标量非局域统计平衡，可将求得的布居用于偏振相机传输。[激发参考](docs/nonlocal_cartesian.zh-CN.md)
- **照明与连续谱散射。** 支持物理边界光、未分辨恒星光源及 Rayleigh、查表 Mueller 和取向电偶极光学模型下的多次散射。[照明设置](docs/forward.zh-CN.md#illumination-sources)
- **输入与输出。** 可输入 SI 数组、NPZ 或受支持的 CoreFinder pickle，选择轴向或斜视相机。视线速度和磁场均以远离观测者为正，正向工作流默认使用 FP64。[配置与数组格式](docs/forward.zh-CN.md)

## 科学验证

开发者基准集中保存复现命令、锁定的参考代码版本，以及与解析解、RADMC-3D、POLARIS 和 LOC 的对照。各算例记录所检验的物理设置和适用范围。[基准指南](benchmarks/README.zh-CN.md) · [结果归档](benchmarks/results/README.zh-CN.md) · [GitHub 发布](https://github.com/S-Yuan137/JAXPolRT/releases)

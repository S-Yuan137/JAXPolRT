# JAXPolRT 软件文档

[English](README.md) · 简体中文

请按[快速上手](../README.zh-CN.md#快速上手)从 PyPI 安装并获取配套示例。开发 JAXPolRT 时，可在工作目录根部运行 `python -m pip install -e '.[test,prototype]'`，让源码修改直接在当前环境生效。

完整场景计算可使用正向工作流。若需输入自定义系数或对模型中的某个环节求导，可直接调用数组接口。

| 参考文档 | 内容 |
| --- | --- |
| [科学文献与实现说明](references/README.zh-CN.md) | 各物理模型的文献出处、公式推导、符号约定与数值选择。 |
| [正向计算工作流](forward.zh-CN.md) | 场景文件与数组、TOML 和命令行设置、物理模型、相机坐标、输出字段与可微参数树。 |
| [NVIDIA CUDA](cuda.zh-CN.md) | 安装、强制选择 CUDA 设备，以及如何在 GPU 上运行科学回归。 |
| [底层传输 API](transport.zh-CN.md) | 给定系数时的 Stokes 传播、尘埃热辐射、正常及重叠 Zeeman 谱线、局域谱线激发，以及 Rayleigh 源项和传输函数。 |
| [数值设计](numerical_design.zh-CN.md) | SI 与 FP64、相对频率坐标，以及弱信号和极端光深条件下的稳定计算。 |
| [三维分子激发](nonlocal_cartesian.zh-CN.md) | 统计平衡方程、角度和频率求积、收敛、微分与求解器配置。 |
| [查表 Mueller 散射](mueller_cartesian.zh-CN.md) | 光学表约定、角积分守恒、传输方程和 Python 接口。 |
| [取向电偶极传输](aligned_dipole.zh-CN.md) | 颗粒坐标系、各向异性吸收、相位延迟和多次散射。 |
| [散射数值设计](scattering_scalability.zh-CN.md) | 残差、微弱物理响应、单元内散射俘获和路径存储。 |

[配置示例](../examples/README.zh-CN.md)提供可直接改用的算例。[教程](tutorials/README.zh-CN.md)详细解释其中部分算例的输入、假设和输出解读。[开发者基准](../benchmarks/README.zh-CN.md)收录科学对照、归档结果和复现命令。

# JAXPolRT 教程

[English](README.md) · 简体中文

每篇教程从输入数据和物理假设讲到输出数组及其解读，并运行 `examples/` 中对应的配置。更多配置和运行命令可在示例目录中查找。[示例目录](../../examples/README.zh-CN.md)

| 我想做什么 | 实操指南 |
| --- | --- |
| 使用仓库附带的 MHD 裁剪块 | [从两个视角计算 CATS 分子云的尘埃偏振和 OH Zeeman 三重线](cats-cloud.zh-CN.md) |
| 读取 CoreFinder 云核 | [设置物理单位并生成尘埃偏振图与 OH 磁场图](corefinder-cloud.zh-CN.md) |
| 求解非局域分子激发 | [生成合成 CO 云、比较两个视角、检查收敛并对丰度求导](nonlocal-3d.zh-CN.md) |
| 从三维激发计算偏振谱 | [改变视线外的气体密度，比较两次正演的 OH Zeeman 光谱](oh-nonlocal.zh-CN.md) |
| 检查真实 MHD 云块的空间和频谱采样 | [生成 CATS 三视角 CO 图并在固定孔径内加密](cats-co.zh-CN.md) |
| 提供角度相关的尘埃光学表 | [加入恒星、计算双频段偏振散射并细化角度求积](tabulated-mueller.zh-CN.md) |
| 模拟取向尘埃颗粒 | [计算颗粒坐标系扭转的云并对出射偏振求导](aligned-dipole.zh-CN.md) |

正向计算参考说明 TOML 结构、文件输入、相机约定和归档元数据。传输参考说明底层 Python 函数。独立数值对照和重现命令见基准记录。[正向计算参考](../forward.zh-CN.md) · [传输参考](../transport.zh-CN.md) · [基准](../../benchmarks/README.zh-CN.md)

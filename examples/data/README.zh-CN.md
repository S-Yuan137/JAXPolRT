# 示例数据

[English](README.md) · 简体中文

本目录存放从仓库检出后使用的示例数据。Python 分发包提供求解器代码。

JAXPolRT 的 MIT 许可适用于软件。示例数据沿用各自来源的使用条款和引用要求。

## CATS Cho-ENO 裁剪块

该 $16^3$ 数据块取自天体物理湍流模拟目录（CATS）的 `MHD/256/b1p.1/t_900` 快照。原始模拟在 $256^3$ 周期网格上计算受驱动的等温 MHD 湍流。按上游说明，`b1p.1` 模型的声速马赫数约为 2，阿尔芬马赫数约为 0.7。[裁剪数据 NPZ](cats_cho_b1p.1_t900_16.npz) · [Cho-ENO 目录](https://www.mhdturbulence.com/cho) · [原始 FITS 文件](https://users.flatironinstitute.org/~bburkhart/data/CATS/MHD/256/b1p.1/t_900/) · [上游 README](https://www.mhdturbulence.com/_files/ugd/91f447_5c54280d86ed4b3ead65ce901c2a838a.pdf)

裁剪取各轴零基索引 `[120:136]` 的单元，数组 `density`、`velocity` 和 `magnetic_field` 保留原始无量纲代码单位。空间轴为 `(x, y, z)`，速度和磁场的末轴为 XYZ 分量。示例自行指定物理单位换算。[裁剪脚本与 FITS 校验和](../../benchmarks/fetch_cats.py) · [示例物理尺度](../cats_data.py)

此裁剪文件的 SHA‑256 为 `b3c8aeac52580f10adf88be3a766fbffa3988efae6954237a212c7e1d13ffca8`。

上游 README 允许在正确引用的前提下免费使用这些模拟。请引用 CATS 发布论文及 Cho-ENO 目录列出的文献。[Burkhart 等（2020），CATS 发布](https://doi.org/10.3847/1538-4357/abc484) · [Cho 与 Lazarian（2003）](https://doi.org/10.1046/j.1365-8711.2003.06941.x) · [Burkhart 等（2009）](https://doi.org/10.1088/0004-637X/693/1/250) · [Portillo 等（2018）](https://doi.org/10.3847/1538-4357/aacb80) · [Bialy 与 Burkhart（2020）](https://doi.org/10.3847/2041-8213/ab8a32)

## CoreFinder 快照

将固定版本的 CoreFinder 快照 `core_snap042id001.pickle` 下载到本目录。前向示例通过相对于 TOML 文件的路径读取它，并计算尘埃偏振和 OH Zeeman 光谱。下载和校验命令见教程。[CoreFinder 快照](https://github.com/S-Yuan137/CoreFinder/blob/e28ef77c03b624b548e5e9427e202e055755042a/tests/core_snap042id001.pickle) · [运行 CoreFinder 示例](../../docs/forward.zh-CN.md#run-the-corefinder-example)

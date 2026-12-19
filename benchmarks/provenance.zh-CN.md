# 基准算例的来源与适用范围

[English](provenance.md) · 简体中文

引用对照结果时，请注明物理输入的来源、参考算法或外部程序，以及包含驱动脚本的 JAXPolRT 版本。谱线目录提供分子数据。只有明确标出运行了外部程序的算例才能用于求解器间的比较。[公式与文献](../docs/references/README.zh-CN.md) · [结果索引](results/README.zh-CN.md)

## 核对输入

| 输入 | 来源与复现要点 |
| --- | --- |
| CATS Cho-ENO | [Burkhart 等（2020）](https://doi.org/10.3847/1538-4357/abc484) · [模拟所需引用](../examples/data/README.zh-CN.md) · [原始 FITS](https://users.flatironinstitute.org/~bburkhart/data/CATS/MHD/256/b1p.1/t_900/)。[fetch_cats.py](fetch_cats.py) 核验七个文件的哈希，将 FITS 图像数组转为 XYZ 顺序后，在每个轴上截取中心的 `[120:136]` 或 `[96:160]`。16³ 示例恰为 64³ 数据中心的 `[24:40]`。温度、物理尺度、丰度与不透明度倍率由各算例设定。 |
| CoreFinder | [固定版本快照](https://github.com/S-Yuan137/CoreFinder/blob/e28ef77c03b624b548e5e9427e202e055755042a/tests/core_snap042id001.pickle) · [下载、校验与气体和尘埃参数](../docs/tutorials/corefinder-cloud.zh-CN.md)。385 道 OH 拟合与尘埃图均使用这一云核。模拟中的质量加权磁场和从光谱拟合得到的有效磁场对应不同的物理量。[验证结果](results/corefinder-validation.zh-CN.md) |
| RADMC-3D 示例中的 CO | [固定版本 molecule_co.inp](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp) 的 SHA-256 前缀为 `dff14afbae7e`。仲氢与正氢碰撞表注明采用 [Flower（2001）](https://doi.org/10.1088/0953-4075/34/13/315) 和 [Wernli 等（2006）](https://doi.org/10.1051/0004-6361:20053919) 的结果并做了外推。归档的[局域 CO](results/co_nonlte_report.json)、[平板](results/nonlocal_co_report.json)、[三维 CO](results/nonlocal_cartesian_report.json) 和早期 LOC 算例使用这一版本。 |
| 公开 LAMDA CO | [Schöier 等（2005）](https://doi.org/10.1051/0004-6361:20041729) · [CO 下载页](https://home.strw.leidenuniv.nl/~moldata/CO.html)。[LOC 参考端检查](results/loc_reference_checks_report.json) 所用文件的 SHA-256 前缀为 `04911ae0eda8`，碰撞速率来自 [Yang 等（2010）](https://doi.org/10.1088/0004-637X/718/2/1062)。[同步相机报告](results/loc_synchronized_camera_report.json) 记录了两份目录的完整哈希。对照布居前需核对文件哈希及碰撞伙伴比例。 |
| OH、H I 和 CN | [POLARIS 的气体和 Zeeman 目录](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas)，文件名分别以 `oh@hfs`、`h1` 和 `cn` 开头。[OH 照明](results/nonlte_oh_illumination_report.json) 与 [CN 重叠线](results/anomalous_cn_report.json) 报告列出气体和分裂文件的哈希。[H I 审计](results/polaris_hi_catalog_report.json) 分别记录目录给出的统计权重与物理权重。 |

CATS [64³ 报告](results/cats_multiview_report.json) 的 `crop_sha256` 对整个 NPZ 文件计算哈希。[里程碑记录](milestones.zh-CN.md) 还按 C 顺序、小端 float32 依次拼接密度、速度与磁场数组后计算哈希。重新打包可能改变文件哈希，三个数组仍可逐元素一致。

## 文献算例与外部程序

| 参考来源 | 归档对照验证的内容 |
| --- | --- |
| [Yang 与 Wang（2026）](https://doi.org/10.1093/mnras/stag2002) · [Kratos-polrad 预印本 v2](https://arxiv.org/abs/2512.01283v2) | [传输](kratos_reference.py) 采用附录 A、式 14–15 的弱耦合扭转场和式 16 的等温平板。[散射](kratos_scattering.py) 采用源自 [Yang 等（2016）](https://doi.org/10.1093/mnras/stv2633) 的式 13。两份脚本均在本地计算文献公式。[高斯柱体](results/gaussian_cylinder_report.json) 借鉴第 3.1 节，改用真空边界和理想 Rayleigh 光学性质，外部对照运行 RADMC-3D。 |
| [RADMC-3D，Dullemond 等](https://www.ita.uni-heidelberg.de/~dullemond/software/radmc-3d/) · [版本 669afb6](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5) | [CATS 原型](results/prototype_report.json) 核验取向尘埃的相机传输。[Rayleigh 平板](results/radmc_rayleigh_slab_report.json) 和柱体各用三个蒙特卡罗随机种子。解读差异时需同时查看种子间离散度和分辨率变化。[尘埃辐射平衡报告](results/dust_equilibrium_report.json) 保留了固定温度相机原始误差超出容差的记录及常数和不透明度查表的影响。 |
| [POLARIS，Reissl 等（2016）](https://doi.org/10.1051/0004-6361/201424930) · [Zeeman，Brauer 等（2017）](https://doi.org/10.1051/0004-6361/201629001) · [版本 03280f5](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24) | 早期的 [H I](results/polaris_zeeman_report.json) 与 [OH](results/polaris_oh_report.json) 结果应结合[同柱密度归一化与色散审计](polaris_normalization.zh-CN.md) 解读。匹配外部程序的约定可单独检验传播误差。原始 OH 分裂线不透明度的两倍差异仍保留在报告中。 |
| [LOC，Juvela（2020）](https://doi.org/10.1051/0004-6361/202039456) · [版本 4fec8e7](https://github.com/mjuvela/LOC/tree/4fec8e76f0545ad14ec7760c4c1494e27e20d948) | [历史运行](results/loc_comparison_report.json) 读取了较早的布居检查点。相机验证应查阅[最终布居重放](results/loc_synchronized_camera_report.json)和[谱道加密](results/loc_camera_refinement_report.json)报告。[24 格审计](scientific_review.zh-CN.md#co-loc-reference-audit) 记录碰撞伙伴比例读取问题及未通过的全盒热平衡判据。三维激发采用独立构造的 [SciPy 参考解](nonlocal_cartesian.py)验证。 |

## 项目自定义算例

下表中几何、参数范围和容差均由 JAXPolRT 设定。文献为对照算法提供依据，各驱动脚本给出具体输入。

| 算例 | 独立参考与适用范围 |
| --- | --- |
| 有限光深谱线与投影 | [Zeeman 光深](zeeman_depth.py) 用 SciPy 对选定射线积分。[斜视](oblique_forward.py) 检验体素交长。[耦合传输](coupled_forward.py) 在 CATS 子块上依次应用矩阵指数。[64³ 工作流](forward_workflow.py) 核对软件包入口和基准脚本实现的一致性。 |
| 散射与导数 | [Rayleigh 平板](rayleigh_slab.py)、[Mueller](mueller_cartesian.py) 与[取向偶极](aligned_cartesian.py) 对照连续平板解或稠密离散解。[压力测试](scientific_stress.py) 采用解析极限、SciPy 线型及固定求积下的 [76 位 Decimal 对照](scattering_decimal_audit.py)。两项历史差异仍按[原判据](scientific_review.zh-CN.md#压力测试范围与保留的差异)记录。 |
| 历史观测算子 | 测量方程见 [Smirnov（2011）](https://doi.org/10.1051/0004-6361/201016082)。[高斯和相位测试](analytic_observation.py)及 [CATS 对照](observation_reference.py) 单独验证本征传输之后的可选算子。 |
| 性能 | [首份归档](results/extreme_initial_report.json) 对照 v0.1.1。[体积传输](results/extreme_volume_report.json)、[吞吐量](results/extreme_throughput_report.json)、[相机](results/extreme_camera_report.json)、[CN](results/extreme_cn_report.json)、[Voigt 验证](results/extreme_voigt_report.json)、[CN 分组](results/extreme_cn_blocks_report.json)和[三维 CO](results/extreme_co_transport_report.json) 各自记录基准提交。报告各算例的倍率时需注明精度、操作、硬件、编译器临时缓冲估算和进程内存实测。[计时约定](extreme.zh-CN.md) |

验证使用 [JAX 0.12.1](https://github.com/jax-ml/jax/releases/tag/jax-v0.12.1)、[NumPy](https://doi.org/10.1038/s41586-020-2649-2)、[SciPy](https://doi.org/10.1038/s41592-019-0686-2) 和读取 FITS 的 [Astropy](https://doi.org/10.3847/1538-4357/ac7c74)。部分早期 JSON 缺少外部程序提交号、依赖版本或输入哈希。复跑时应一并记录实际源码版本、完整的输入哈希、已安装依赖版本、所用随机种子和对参考端的补丁。[运行说明](README.zh-CN.md)

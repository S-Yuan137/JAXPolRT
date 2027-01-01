# 基准结果归档

[English](README.md) · 简体中文

这里保存特定验证运行所报告的输入信息和比较指标。JSON 报告记录被检验的配置，PNG 图展示代表性算例。报告同时保留尚未解决的差异、未通过的判据，以及原始和约定匹配后的对照。复跑方法见[基准运行说明](../README.zh-CN.md)，证据范围见[科学审计](../scientific_review.zh-CN.md)。

| 算例 | 报告及图 |
| --- | --- |
| [斜向和轴向散射扫描](../extreme_sweeps.zh-CN.md) | [斜向](extreme_sweep_report.json) · [轴向](extreme_axial_report.json) |
| 三维散射内存 | [源迭代](extreme_source_iteration_report.json) · [显式路径求导](extreme_paths_report.json) · [实验设计](../extreme_paths.zh-CN.md) |
| 有限光深 CATS 原型及多视角 | [原型报告](prototype_report.json) · [原型图](prototype_diagnostics.png) · [多视角报告](cats_multiview_report.json) · [多视角图](cats_multiview_diagnostics.png) |
| 统一正向工作流、斜视投影与线尘耦合传输 | [工作流](forward_workflow_report.json) · [斜视投影](oblique_forward_report.json) · [耦合传输](coupled_forward_report.json) |
| CoreFinder 连续谱和 OH 图 | [算例与验证范围](corefinder-validation.zh-CN.md) · [指标](corefinder_maps_report.json) · [尘埃图](corefinder_dust_polarization.png) · [Zeeman 图](corefinder_zeeman.png) |
| 不同光深的 Zeeman 传输及 OH 分子线 | [光深报告](zeeman_depth_report.json) · [光深图](zeeman_depth_diagnostics.png) · [OH 报告](oh_observation_report.json) · [OH 图](oh_diagnostics.png) · [局域非 LTE 照明下的 OH](nonlte_oh_illumination_report.json) |
| 重叠的 CN 反常 Zeeman 线 | [报告](anomalous_cn_report.json) · [图](anomalous_cn_diagnostics.png) |
| POLARIS OH 归一化和色散 | [历史原始与匹配对照](polaris_oh_report.json) · [同柱密度不透明度审计](polaris_normalization_report.json) · [斜磁场色散审计](polaris_dispersion_report.json) |
| POLARIS H I Zeeman | [历史传播报告](polaris_zeeman_report.json) · [历史图](polaris_zeeman_diagnostics.png) · [同柱密度统计权重审计](polaris_hi_catalog_report.json) |
| 局域和非局域 CO 激发 | [局域报告](co_nonlte_report.json) · [局域图](co_nonlte_diagnostics.png) · [非局域平板](nonlocal_co_report.json) · [独立笛卡尔激发对照](nonlocal_cartesian_report.json) |
| [非局域 OH 激发与 Zeeman 传输](../milestones.zh-CN.md#m22-oh) | [平衡、光谱与视线外响应](oh_nonlocal_report.json) · [光谱和对照图](oh_nonlocal.png) · [角度加密](oh_nonlocal_angles.json) |
| [CATS CO 分辨率](../milestones.zh-CN.md#m23-co) | [独立解](cats_co_reference.json) · [加密与响应](cats_co_report.json) · [能级](cats_co_levels.png) · [空间网格](cats_co_spatial_cats.png) · [局域逃逸](cats_co_closure_cats.png) |
| [CO 空间细分诊断](../cats_co_spatial.zh-CN.md) | [各项贡献](cats_co_spatial.json) · [强度与丰度响应](cats_co_spatial.png) |
| [CO 体素求积与表层细分](../cats_co_p0.zh-CN.md) | [精度、导数和成本](cats_co_p0.json) · [四种方案](cats_co_p0.png) |
| LOC CO 相机 | [历史对照](loc_comparison_report.json) · [同步后的固定布居对照](loc_synchronized_camera_report.json) · [固定布居谱道加密](loc_camera_refinement_report.json) |
| LOC CO 参考检查 | [碰撞输入与全盒热平衡判据](loc_reference_checks_report.json) · [JAXPolRT 同输入热平衡检查](loc_jax_thermal_report.json) |
| Rayleigh 平行平板与笛卡尔平板 | [独立平板报告](rayleigh_slab_report.json) · [平板图](rayleigh_slab_diagnostics.png) · [RADMC-3D 平板报告](radmc_rayleigh_slab_report.json) · [笛卡尔平板](cartesian_rayleigh_slab_report.json) |
| 三维高斯尘埃圆柱 | [RADMC-3D 对照报告](gaussian_cylinder_report.json) · [图](gaussian_cylinder_diagnostics.png) |
| 表格和定向颗粒散射 | [笛卡尔 Mueller](mueller_cartesian_report.json) · [笛卡尔定向偶极](aligned_cartesian_report.json) · [定向颗粒云体扩展性](aligned_cloud_scaling_report.json) · [几何分块](scattering_streaming_report.json) |
| 尘埃辐射平衡 | [固定温度相机及 RADMC-3D 对照](dust_equilibrium_report.json) · [空间加密](dust_equilibrium_spatial_report.json) |
| 科学压力与计算资源 | [FP64 压力报告](scientific_stress_report.json) · [散射验证与扩展性](scattering-validation.zh-CN.md) · [Rayleigh 高精度审计](scattering_decimal_report.json) · [Rayleigh CPU 资源](rayleigh_resources_cpu.json) · [求解器 CPU 资源](solver_resources_cpu.json) · [传输性能](transport_performance_report.json) |
| Extreme 分支与 v0.1.1 对照 | [几何、CO 与取向颗粒散射报告](extreme_initial_report.json) · [测量范围与复现方法](../extreme.zh-CN.md) · [体积散射与光谱分块](extreme_volume_report.json) · [散射求解器、星源和轴向 CO](extreme_throughput_report.json) |
| Extreme 相机正向与反向传输 | [CATS 耦合与标量 CO 资源报告](extreme_camera_report.json) · [GPU 接手指南](../cuda_handoff.md) |
| Extreme CN 弱场与混合场相机 | [CPU 资源与独立传输验证](extreme_cn_report.json) · [Voigt 内存与导数](extreme_voigt_report.json) · [复现方法](../extreme.zh-CN.md#弱场-cn-相机) |
| 分组线型与三维 CO | [CN 资源和光谱](extreme_cn_blocks_report.json) · [三维 CO 传输与梯度](extreme_co_transport_report.json) · [测量与复现](../extreme.zh-CN.md#cn-线型分组) |
| 散射、谱道分块与多能级 CO | [GMRES 工作内存与独立解](extreme_krylov_report.json) · [相机编译与边界导数](extreme_channel_report.json) · [多能级激发](extreme_multiline_report.json) · [复现方法](../extreme.zh-CN.md#散射求解工作内存) |
| 强场 CN 与 OH、CN 分量审计 | [强场光谱与梯度](extreme_resolved_report.json) · [分量权重和同柱密度 POLARIS 对照](polaris_branch_report.json) · [物理解释](../polaris_normalization.zh-CN.md#cn-和-oh-分支强度审计) |
| 历史观测算子验证 | [解析报告](analytic_observation_report.json) · [CATS 报告](observation_report.json) · [CATS 图](observation_diagnostics.png) |

新运行写入 Git 忽略的 `benchmarks/results/local/` 或临时目录。归档结果时记录比较范围、数据来源、适用的外部版本、精度、离散设置、误差指标和判定。归档约定匹配结果时，继续保留原始对照和未通过的判据。CI 每次运行的临时报告通过工作流的 Artifacts 发布。 [数值回归工作流](../../.github/workflows/numerical-regression.yml)

# 科学基准

[English](README.md) · 简体中文

这里的脚本用于将 JAXPolRT 的正向观测量和导数与解析解、独立数值计算及外部软件对照。[结果索引](results/README.zh-CN.md)按科学算例列出归档的 JSON 报告和 PNG 诊断图。配置与使用可查看[正向计算指南](../docs/forward.zh-CN.md)、[教程](../docs/tutorials/README.zh-CN.md)及[示例配置](../examples/README.zh-CN.md)。[输入数据、参考程序与文献算例](provenance.zh-CN.md)

改动传输、求解器或输入输出前，可按[回归测试备忘](regressions.zh-CN.md)选择算例。先运行 `python -m pytest -q -m smoke`，再运行完整测试。

## 从仓库检出目录运行

使用 Python 3.12 或更新版本，以及软件包锁定的 JAX 0.12.1。以下脚本启用 FP64。`prototype` 可选依赖提供 SciPy 和 Matplotlib。读取 FITS 的外部对照需要 `benchmark` 可选依赖，例如 POLARIS 对照。

```sh
python -m pip install -e '.[test,prototype,benchmark]'
python benchmarks/rayleigh_slab.py \
  --output-dir benchmarks/results/local/rayleigh-slab \
  --plot benchmarks/results/local/rayleigh-slab/diagnostics.png
python benchmarks/scientific_stress.py --strict \
  --report benchmarks/results/local/scientific_stress_report.json
```

平板脚本使用连续偏振转移解作为参考。压力测试用独立参考校验正向解、切线导数和投影伴随。把本地复跑结果写到 Git 忽略的 `benchmarks/results/local/` 目录或临时目录。外部对照每次使用新的工作目录，以便保留输入和来源信息。比较复核后，可选择有代表性的报告和图归档到版本库。[压力测试范围与保留的失败项](scientific_review.zh-CN.md#压力测试范围与保留的差异)

[Extreme 分支基准与复现命令](extreme.zh-CN.md) · [源迭代](extreme.zh-CN.md#源迭代) · [显式路径求导](extreme_paths.zh-CN.md) · [斜向和轴向散射扫描](extreme_sweeps.zh-CN.md) · [Mueller 高光深与内存](extreme_mueller.zh-CN.md)

最新结果包括[散射求解工作内存](extreme.zh-CN.md#散射求解工作内存)、[谱道分块和多能级 CO 激发](extreme.zh-CN.md#谱道分块和多能级激发)与[强场 CN](extreme_resolved.zh-CN.md)。[OH 和 CN 分量核验](polaris_normalization.zh-CN.md#cn-和-oh-分支强度审计)保留了对同一气体柱的原始 POLARIS 测量，分别检验谱线分量权重和有限光深下的偏振。

分模块查看 [CN 线型分组](extreme.zh-CN.md#cn-线型分组)和[三维 CO 流式传输](extreme.zh-CN.md#三维-co-流式传输)。后者含独立的激发核验，以及可直接生成布居、光谱和梯度 NPZ 的[规模测试脚本](nonlocal_cartesian_scaling.py)。

[M22 非局域 OH](milestones.zh-CN.md#m22-oh) 用独立 SciPy 解核验布居和 IQUV。通过扰动视线外的密度，检查三维辐射交换能否影响目标像素的 Zeeman V 谱。

[M23 CATS CO](milestones.zh-CN.md#m23-co) 固定视场，检验三视角积分强度及其丰度响应对能级数、角度、频谱和空间分辨率的敏感性。 · [规模、科学精度与硬件开销](cats_co_scale.zh-CN.md)

[对齐颗粒单星照明细化实验](aligned_refinement.md)利用均匀介质的独立 FFT 参考解，区分原生偏振图及其导数的角度与空间误差。 [双星遮蔽和内嵌点源的能量检验](aligned_shadow.md)

## 外部软件对照

| 参考软件 | 运行方式 | 对照范围 |
| --- | --- | --- |
| RADMC-3D | 使用固定版本的可执行文件，运行 `python -m benchmarks.radmc_rayleigh_slab --radmc3d /path/to/radmc3d --output-dir benchmarks/results/local/radmc-rayleigh`。 | 对比平行平板 Rayleigh 散射的出射 Stokes 与多个随机种子的蒙特卡洛图像。 [算例及采样](milestones.zh-CN.md#self-consistent-rayleigh-slab) · [报告](results/radmc_rayleigh_slab_report.json) · [光学薄 CATS 对照](milestones.zh-CN.md#thin-cats-dust-and-zeeman-reference) |
| POLARIS | 使用固定版本的可执行文件及其标量和 Zeeman OH 谱线目录，运行 `python benchmarks/polaris_normalization_audit.py`。审计页列有完整命令和目录文件名。 | 将同一 OH 柱密度下的原始积分不透明度与 Einstein A 计算对照。报告保留分裂线原始不透明度的差异。 [审计与复跑](polaris_normalization.zh-CN.md#同柱密度下的可执行审计) · [报告](results/polaris_normalization_report.json) |
| LOC | 使用固定版本的原始 `LOC_OT.py`、公开的双碰撞伙伴 LAMDA CO 数据，以及带 PyOpenCL 和 CPU OpenCL 平台的 Python 环境。分别运行 `python benchmarks/nonlocal_loc.py` 对照相机和 `python benchmarks/loc_reference_checks.py` 检查碰撞输入及热平衡。 | 同步后的相机对照使用固定的最终布居。另一个全盒热平衡检查保留了参考程序未通过的判据。 [命令及适用范围](scientific_review.zh-CN.md#co-loc-reference-audit) · [相机](results/loc_synchronized_camera_report.json) · [参考检查](results/loc_reference_checks_report.json) |

[外部软件版本](scientific_review.zh-CN.md#可复现性与资源)、[里程碑](milestones.zh-CN.md)和[导数审计](audit_derivatives.zh-CN.md)记录完整的对照范围及尚未解决的差异。

## 持续集成

推送到 `extreme` 时执行 Ruff 检查，并分别在 JAX 关闭和启用 x64 时验证 FP32。指向 `main` 的拉取请求自动运行 CPU 回归和完整的 `--strict` 科学压力测试。推送到 `main` 时运行 CPU 回归。手动启动 **Numerical regression** 时默认运行 CPU 回归，启用 `strict_stress` 可单独运行压力测试。可从 **Artifacts** 下载对应的 `cpu-benchmark-reports` 和 `scientific-stress-report`。 [工作流](../.github/workflows/numerical-regression.yml)

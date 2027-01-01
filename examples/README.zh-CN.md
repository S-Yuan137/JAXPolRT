# JAXPolRT 示例

[English](README.md) · 简体中文

按数据来源、物理模型和所需产物选择配置。[安装 JAXPolRT 并获取配套示例](../README.zh-CN.md#快速上手)后，在仓库根目录运行下列命令。可直接运行的工作流将生成的输入和产物放在 `build/` 下。

| 场景 | 准备输入 | 运行或改用配置 | 详细教程 |
| --- | --- | --- | --- |
| CATS 裁剪块的有限光深 850 μm 尘埃和 OH Zeeman 三重线，两个视角 | `python -m examples.cats_scene` | `jaxpolrt forward --config examples/cats_forward.toml` · [TOML](cats_forward.toml) | [CATS 分子云](../docs/tutorials/cats-cloud.zh-CN.md) |
| CATS 裁剪块的斜视尘埃图与守恒柱密度图 | `python -m examples.cats_scene` | `jaxpolrt forward --config examples/cats_oblique_dust.toml` · [TOML](cats_oblique_dust.toml) | [斜视相机选项](../docs/forward.zh-CN.md#oblique-orthographic-camera) |
| CoreFinder 云核的 450 和 850 μm 尘埃及 LTE OH Zeeman | 下载固定版本的 [CoreFinder 快照](data/README.zh-CN.md#corefinder-快照)。 | `jaxpolrt forward --config examples/corefinder_forward.toml` · [TOML](corefinder_forward.toml) | [CoreFinder 云核](../docs/tutorials/corefinder-cloud.zh-CN.md) |
| 三维非局域 CO 激发，两个理想相机视角 | `python examples/nonlocal_cartesian_scene.py` 生成云模型与教学用的小型 CO 目录。 | `jaxpolrt forward --config examples/nonlocal_cartesian.toml` · [TOML](nonlocal_cartesian.toml) | [三维非 LTE](../docs/tutorials/nonlocal-3d.zh-CN.md) |
| 非局域 OH 激发、倾斜磁场与 Zeeman IQUV | `python examples/oh_nonlocal_scene.py` 生成云模型和两份教学用谱表。 | `jaxpolrt forward --config examples/oh_nonlocal.toml` · [TOML](oh_nonlocal.toml) | [视线外密度响应](../docs/tutorials/oh-nonlocal.zh-CN.md) |
| 固定孔径的 CATS CO 双谱线 | 运行 `python -m examples.cats_co_scene --fetch-catalog` 并[核对 CO 表](../docs/tutorials/cats-co.zh-CN.md)。 | `jaxpolrt forward --config examples/cats_co.toml` · [TOML](cats_co.toml) | [三视角 CO 图与加密](../docs/tutorials/cats-co.zh-CN.md) |
| 含恒星光源的双频段 Mueller 查表散射 | `python examples/mueller_scattering_scene.py` 生成云模型与光学表。 | `jaxpolrt forward --config examples/mueller_scattering.toml` · [TOML](mueller_scattering.toml) | [Mueller 查表散射](../docs/tutorials/tabulated-mueller.zh-CN.md) |
| 定向颗粒散射和恒星光透射 | `python examples/aligned_dipole_scene.py` 生成云模型、颗粒坐标系和光学表。 | `jaxpolrt forward --config examples/aligned_dipole.toml` · [TOML](aligned_dipole.toml) | [定向颗粒](../docs/tutorials/aligned-dipole.zh-CN.md) |
| 从用户提供的同一份 SI 云模型计算 CO、OH 和 CN | 提供 `cloud_si.npz` 和 TOML 所列的谱线目录文件，或用 `--set` 覆盖路径。 | `jaxpolrt forward --config examples/multiline_forward.toml --print-config` · [TOML 模板](multiline_forward.toml) | [谱线目录和模型选项](../docs/forward.zh-CN.md#catalog-backed-models-and-receiver-products) |
| 光学薄极限下用 Python 数组计算和求导 | 脚本在内存中生成小网格。 | `JAX_ENABLE_X64=1 python examples/molecular_cloud.py` · [Python 示例](molecular_cloud.py) | [原生数组输入](../docs/forward.zh-CN.md#native-array-inputs) |

## 用 CLI 调整模型和视角

复用生成的 CATS 输入，反转深度方向并单独计算谱线。命令中的路径相对于示例 TOML。

```sh
python -m examples.cats_scene
jaxpolrt forward --config examples/cats_forward.toml \
  --set 'dust=false' \
  --set 'observation.los_axes=false' \
  --set 'observation.los_axis="-z"' \
  --set 'run.output="../build/cats/zeeman_mz.npz"'
```

加 `--print-config` 可在运行前检查解析后的配置。修改 `run.output` 可另存产物，设置 `run.overwrite=true` 则可覆盖已有文件。[观测方向约定](../docs/forward.zh-CN.md#observer-convention) · [数据来源和引用](data/README.zh-CN.md) · [详细教程](../docs/tutorials/README.zh-CN.md) · [验证结果](../benchmarks/results/README.zh-CN.md)

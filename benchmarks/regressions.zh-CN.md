# JAXPolRT 回归测试备忘

[English](regressions.md) · 简体中文

修改代码前，按下表找到可能被改变的物理量。每行链接到可运行的测试。外部软件的已知差异另列，保留原始失败记录和适用范围。

## 从仓库根目录运行

使用 Python 3.12 或更新版本和项目锁定的 JAX 0.12.1。以下命令适用于开发检出目录。

```sh
python -m pip install -e '.[test,prototype]'
python -m pytest -q --strict-markers -m smoke
PYTHONPATH=. JAX_ENABLE_X64=0 python tests/test_single_precision.py
python -m pytest -q --strict-markers -m 'not smoke'
python benchmarks/scientific_stress.py --strict --report benchmarks/results/local/stress.json
```

- 用 `python -m pytest --collect-only -q -m smoke` 查看快速组，按症状定位时可用 `python -m pytest -q -k 'narrow_channels or opposite_views'`。
- 普通 `python -m pytest -q` 包含两组。pytest 会打开 x64，单独启动的 FP32 进程可以发现隐式双精度依赖。两种环境都要核对输出和梯度的 dtype。
- [CI](../.github/workflows/numerical-regression.yml) 在面向 main 的 PR 中先后运行两组 CPU 测试，纯 FP32 和科学压力测试各有独立任务。直接推送 main 时压力任务按设计跳过。手动运行时可选 `strict_stress` 单跑压力测试。

## 辐射、坐标和频率

| 症状 | 要保护的物理关系 | 回归入口 |
| --- | --- | --- |
| 反向观察时速度、V 或偏振角符号错误 | 视线单位向量 n 从观测者指向云内，速度和磁场分别点乘 n，远离为正。光子沿 −n 传播。翻转视角还要变换天空基底和近远层顺序。用非等温双层圆偏振模、降频网格和有符号弱场拟合检查。 | [相反视角](../tests/test_forward_workflow.py) · [不对易层与旋转](../tests/test_stokes.py) |
| FP32 中细谱线退化为阶梯 | OH 1667 MHz 的绝对频率间隔为 128 Hz，14.4 μG 单侧分裂约 14.1 Hz。直接从速度差求局部频差，保留 SI。65 道解析例在有限光深下检验 V、速度切向和伴随。 | [窄线及几何精度](../tests/test_single_precision.py) · [数值设计](../docs/numerical_design.zh-CN.md) |
| 总强度接近，偏振分裂或线强却不对 | 固定上下能级数密度，用 Einstein A 独立计算含受激发射的消光积分和自发发射积分。各倾角下 I 面积相同，Q/U/V 面积为零。再检验 V 一阶矩及 Q/U 二阶矩，防止全部分裂消失也通过。 | [六分量解析例](../tests/test_zeeman_normalization.py) · [弱场两侧的分量校验](../tests/test_pattern_validation.py) |
| 亮背景下弱对比度消失，或冷前景使绝对强度变成零 | 独立传输绝对辐射度和直接对比度。强分裂、极厚高斯三重线要保留弱圆偏振模，按该分量自身尺度检查导数。另测重叠线与色散。 | [绝对辐射度](../tests/test_native_radiance.py) · [圆偏振模](../tests/test_zeeman.py) · [复杂线型](../tests/test_pattern_transport.py) |
| 斜视总质量正确，局部柱密度或边缘有偏差 | 沿 (1,0,1) 看均匀立方体，将投影宽度三等分，面积积分给出质量占比 [2,5,2]/9。只保留中间像素仍为 5/9，禁止重新归一化。单条中心射线给出 6/9。有限光深发射按各子射线有序求解，再平均 Stokes。 | [面积、弦长和反向导数](../tests/test_oblique_columns.py) · [CATS 实例](results/oblique_forward_report.json) |

[CoreFinder 实测](results/corefinder-validation.zh-CN.md)中，固定 49 道，改用原生频差后 V 的最大误差由 FP64 峰值的 19.4% 降到峰值的 3.58×10⁻⁶。385 道的弱场拟合与质量加权磁场仍相差 0.64 μG（绝对差中位数）。后两者测量的量不同，不能强制相等。

## 可微性与收敛

| 症状 | 验收方法 | 回归入口 |
| --- | --- | --- |
| 掩掉无偏振像素后梯度仍有 NaN | 在 hypot、atan2、sqrt 之前保护无效输入。零偏振的角度未定义，零范数选用零次梯度。固定非零取向效率的尘埃在零磁场没有唯一方向，Zeeman V 则有可检验的弱场斜率。 | [掩码与无残差拟合](../tests/test_dust_diagnostic_gradients.py) · [导数约定](audit_derivatives.zh-CN.md) |
| 真空体素被锁死，或零净吸收处响应减半 | 在一个空体素上**加**微小密度。乘法扰动始终为零。零净吸收取吸收侧导数，避免 maximum 在相等处平分导数。暗 Λ 系统用级联和碰撞选取极限布居，仍不唯一时报告失败。 | [速率边界](../tests/test_rate_limits.py) · [暗态真空](../tests/test_dark_vacuum.py) |
| 正向图像正常，反向响应失真 | 分别检验原方程、切向方程和转置方程的真实残差。故意限制迭代预算，检验正向已收敛但线性解失败时梯度无效。正向解失败时，诊断和谱线都要反映失败。 | [布居](../tests/test_population_integrity.py) · [散射](../tests/test_scattering_integrity.py) |
| 极厚网格残差很小却不满足热平衡 | 纯散射单格中心到面光深 36 时，测试中的离散算子无法分辨逃逸，须拒绝结果。吸收尘埃的独立辐射浴算例在光深 24、36、600 时应有 T 等于浴温、斜率为 1，在 800 时拒绝下溢。它们只限定各自的算例。 | [散射假收敛](../tests/test_thick_scattering.py) · [厚尘埃](../tests/test_dust_equilibrium_thick.py) |
| 温度远离初猜时隐式梯度失败 | 在收敛温度计算热响应和预条件所用斜率，用 5–500 K 的独立普朗克斜率检查。三维非局域分子激发还要检查全盒热平衡，局域逃逸概率不能替代这项验证。 | [温度响应](../tests/test_dust_diagnostic_gradients.py) · [三维全盒](../tests/test_nonlocal_cartesian_workflow.py) |
| 视线外激发改变，目标 V 谱却不变 | 核对世界到相机的镜像关系。扰动相邻列一个体素的密度，重新求解整盒布居。用独立解分别核对有限变化和切向响应。固定逃逸长度的局域模型中，两者都应为零。 | [非局域 OH 与 CLI 拒绝输出](../tests/test_oh_nonlocal.py) · [适用范围](milestones.zh-CN.md#m22-oh) |
| CO 激发已收敛，但积分图随加密改变 | 固定孔径，检查质量、动量、各轴速度二阶矩，再对照三个视角的热平衡解析谱。独立核验非均匀云的激发，并分别检查积分强度和丰度响应的加密误差。 | [离线回归](../tests/test_cats_co.py) · [分辨率研究](milestones.zh-CN.md#m23-co) |

## 输入、输出与性能

| 风险 | 开发约束与可复现实例 |
| --- | --- |
| 单位、掩码或数组轴悄然改变 | [CoreFinder 合成快照](../tests/test_corefinder_input.py)使用示例 TOML，检查跨周期边界的裁剪、ROI 与阈值掩码交集、pc/Myr 与太阳质量单位。示例标定为 5.044982 个磁场单位对应 14.4 μG，不能由气体单位推导。掩码只清零密度，保留有符号的场。只读取可信的 pickle。 |
| CLI 与 Python 路径不一致 | 连续物理量走 [PyTree](../tests/test_forward_parameters.py)，几何和离散选择保持静态。检查[光源文件](../tests/test_illumination_workflow.py)、[保留名 illumination、配置往返、NPZ 轴和单位](../tests/test_forward_workflow.py)。[失败的计算](../tests/test_aligned_workflow.py)不能写出貌似有效的结果。 |
| 输入被静默修正 | 负能级索引可能回绕，过大索引可能被丢弃。测试常规调用和 JIT 两条路径。[散射校验](../tests/test_scattering_inputs.py)还要区分合法填充与非法几何、负系数、重复节点及表外外推。 |
| 分块后最后几道光谱或导数错误 | 用不能整除批量的[谱窗](../tests/test_molecular.py)和[斜视图像](../tests/test_oblique_spectra.py)。填充项不能贡献梯度，各像素使用的入射谱影响各自的传输，但公共边界输出只计一次。 |
| 输出图像正确，显存却暴涨 | A 个方向、N³ 个体素、每条射线 O(N) 段，显式体积路径表占 O(AN⁴)，完整 Stokes 角场另有 4AN³ 个标量。[Mueller 教程测试](../tests/test_mueller_workflow.py)禁止流式和扫描路径调用显式体积建表函数。[稀疏和低秩测试](../tests/test_scattering_integrity.py)检查零散射体素重新激活的导数和偏振。 |
| 归档版本和实际源码不同 | [CLI 归档测试](../tests/test_forward_workflow.py)直接读 pyproject.toml 核对版本并检查源码指纹。旧的本地 egg-info 能遮蔽新版安装。排查安装路径，在干净检出目录重装后复测。[发布流程](../docs/releasing.zh-CN.md)还要检查打包后 README 的版本链接，仓库内保留相对路径。 |

测性能时固定物理输入、精度、设备、残差要求和批大小。同步等待计算完成，分开记录编译、预热后执行、反向传播、XLA 临时区估计、进程峰值 RSS 与设备峰值。禁止用 CPU 秒数充当通用 CI 门槛。[历史 20³ CPU 梯度例](extreme_mueller.zh-CN.md)从 restricted 切到 camera 后，临时区从 159.29 降到 35.78 MB，执行时间却从 7.20 增到 9.99 秒。该例 V 为零，偏振仍需双星算例。路径测试只拦截已知的建表回退，无法测量显存峰值。

```sh
python -m benchmarks.mueller_cartesian --restricted --camera-only --oblique-sweep --report benchmarks/results/local/camera.json
python benchmarks/mueller_thick.py --strict --report benchmarks/results/local/thick.json
```

在已配置的 [CUDA 环境](../docs/cuda.zh-CN.md)运行 `bash benchmarks/cuda_followup.sh large`，脚本只测本地 HEAD。核对提交号，并单独检查 FP32 矩阵收缩精度，CPU 通过不能证明 GPU 的数值或性能。

## 对照软件及仍保留的差异

下列数值来自链接中的固定版本和特定算例。保留同输入的原始误差，再另列对齐常数、离散方法或符号约定后的结果。不要通过调整丰度、柱密度或容差消除差异。

- **POLARIS 03280f5** 在相同柱密度下，OH 主线分裂相机的积分消光为标量的 2 倍。CN 13、16、17 的比值沿场为 2，横场为 3。参见[逐分支审计](polaris_normalization.zh-CN.md)。六分量解析测试只验证本库的归一化与谱矩。
- **LOC 4fec8e7** 的[合成快照测试](../tests/test_loc_snapshot.py)拒绝将第 24 步周期存档当成第 25 步相机输入，并核对轴序与绝对数密度。[历史 121 道复跑](results/loc_synchronized_camera_report.json)的相机在第 25 或 27 步。旧布居的影响至多为峰值的 0.00924%。同步后连续位移差 1.39–1.59%，对齐取整、线宽表和截断后约 0.0022%。取整仅限[对照脚本](loc_camera.py)。[谱道加密](results/loc_camera_refinement_report.json)并不单调。
- **三维激发** 另查[逐格碰撞伙伴和全盒热平衡](results/loc_reference_checks_report.json)。锁定的 LOC 设备端读取存在字节偏移问题。用无真空的主机端算例交叉核对，排除调试模式 nside 0。该算例的 nside 16 最大偏差 1.96 mK，仍超过 1 mK。非均匀三维激发使用[独立稠密参考](results/nonlocal_cartesian_report.json)，不能靠相机复算验收。
- **RADMC-3D 669afb6** 的[固定温度相机](results/dust_equilibrium_report.json)原始误差 3.66×10⁻⁴ 超过 10⁻⁵。考虑普朗克常数取值与不透明度查表后，未解释项至多为峰值的 1.64×10⁻¹³。温度平衡和蒙特卡洛种子散差要另查。[Kratos-polrad 文献算例](provenance.zh-CN.md)在本地求值论文公式。
- **历史压力测试** 用 `--strict-historical` 替换 `--strict` 可复现两项失败。真空的有限步长单侧探针误差为 3.22×10⁻⁵，超过 3×10⁻⁵，需另查步长收敛。极厚散射弱响应的旧 FP64 参考与 [76 位参考](scattering_decimal_audit.py)相差 70.7%。[原始失败与独立验证](scientific_review.zh-CN.md)同时保留。

## 下一次修复的验收步骤

1. 用一个最小物理场景复现故障，写清单位、符号、公式出处和可观察的错误。优先走公开 API，避免用被测函数算期望值。
2. 在旧版或隔离副本中恢复错误，确认断言因预期原因失败，并保留正常对照。修复后同时检查正向量、相关切向和伴随。零值设有单位的绝对误差界，弱非零量按自身尺度比较。
3. 将快速又能区分错误的案例标记为 `@pytest.mark.smoke`。大型运行保留输入、版本、失败项和原始报告，先写到 `benchmarks/results/local/`。更新这里的中英文索引，说明验证边界。

# 科学审查与数值加固

[English](scientific_review.md) · 简体中文

本文记录已发布前向模型及其导数在 JAX 0.12.1、CPU FP64 下的审计结果，涵盖 M16、M17 以及后续传输模块。验收依据包括前向物理、残差、导数方程和可复现的出射辐射。理想相机按方向、位置和频率采样出射辐射。

## 收敛与导数

局域激发、平板非局域激发和尘埃平衡均保留非线性收敛诊断。布居解或能量解未达到相应判据时，物理结果为 NaN。隐式切线和伴随求解分别检验各自的原始线性方程。即使非线性残差很小，线性求解仍须独立通过。对配置中命名的局域激发模型，若存在失败的体素，CLI 会在写出归档前拒绝该结果。瑞利散射分别检查未预条件化的原始、切线和转置方程残差。无效的相干矩会使相机的 Stokes 输出无效。[布居测试](../tests/test_population_integrity.py) · [散射测试](../tests/test_scattering_integrity.py)

这些测试会人为限制非线性迭代次数、令导数求解失败，也包含原始解收敛但线性化无效的情形。对有效的解，测试使用独立构建的平衡矩阵、有限差分和转置方程进行比较。收敛掩码和迭代次数是诊断量，没有物理导数。[导数审计](audit_derivatives.zh-CN.md)

残差达标表明按浮点数表示的方程达到求解要求。散射压力审计另外检查，在构建算子和切线右端项时发生抵消的情况下，极弱响应能否保留。

在光学厚且接近保守散射的笛卡尔体素中，Rayleigh 和 aligned dipole 求解器还检查工作精度能否分辨逃逸和吸收对局部散射反馈的影响。检查失败时返回无效的散射矩和梯度。CLI 拒绝保存含非有限值的产物，也包括体积求解成功后相机计算失败的情况。严格科学审计分别检查每项前向、切线和伴随误差的有限性及容差。[厚散射回归](../tests/test_thick_scattering.py) · [CLI 回归](../tests/test_aligned_workflow.py) · [严格压力测试](scientific_stress.py)

均匀的厚吸收体素置于黑体辐射浴中，有精确的平衡温度及其导数。LTE 相机在请求直接对比度时，也保留透射和发射得到的绝对 Stokes 强度。回归采用明亮背景前的冷吸收层。[温度回归](../tests/test_dust_equilibrium_thick.py) · [原生辐射回归](../tests/test_native_radiance.py)

表格化 Mueller 散射还会检查 Stokes 矢量是否处在物理容许锥内，以及局域强度反馈。独立审计中，归一化的前向散射瓣在六个角度节点下可以产生负强度，同时残差仅为 $1.11\times10^{-16}$。回归测试覆盖有入射光和无入射光两种情形，均拒绝该结果。仍需独立进行角分辨率加密检查。[回归测试](../tests/test_mueller_workflow.py) · [表格化散射求解器参考](../docs/mueller_cartesian.zh-CN.md)

## 可微输入

前向接口接受一个装有连续参数的 PyTree，包括不透明度、取向、丰度、背景温度、局域逃逸长度和受支持的波束、通道参数。追踪时固定谱学数据的选择、网格拓扑、预构建的光线几何、数组形状和核的支撑范围。场景数组中的覆盖值优先于参数默认值。参数须保持在物理允许的范围内，包括有序的接收通道边界和被动介质的不透明度。[API 示例](../docs/forward.zh-CN.md#continuous-forward-parameters) · [PyTree 梯度测试](../tests/test_forward_parameters.py)

测试比较通过 PyTree 传参和通过常规配置传参的结果，并检验一个物理方向导数及其伴随，覆盖完整前向计算和仪器响应。审计也涵盖单体素的加性扰动、零磁场和真空。通过扰动在真空体素中引入物质，与乘性密度变化下保持该体素为真空，是两种不同的情况。[压力测试脚本](scientific_stress.py)

对于命名的局域激发模型，空体素的发射和消光响应取决于密度从正侧趋于零时的布居分数。求解器根据有向辐射跃迁识别闭合类。即使同一个 Λ 系统有多个暗态，也可通过辐射级联的终态概率和一阶碰撞交换确定其相对布居。极限唯一时，真空诊断显示零分数，物理系数先使用极限分数再乘数密度。若该阶仍无法确定唯一布居，或输入无效，则标记为未收敛，布居和相应谱线保留 NaN。[暗态真空测试](../tests/test_dark_vacuum.py) · [布居与导数测试](../tests/test_population_integrity.py)

## 独立的不透明度归一化核查

在固定的 POLARIS 版本中，原始 OH 标量不透明度与 Einstein A 系数一致。在相同柱密度下，分裂相机计算的频率积分 Stokes I 不透明度是标量值的两倍，零磁场亦如此。理论推导和可执行程序对照将这个额外因子定位在偶极投影系数中。因此，历史约定匹配图验证的是在不透明度和约定匹配后的传输。同柱密度的物理不透明度比较仍存在上述差异。原始和约定匹配的历史报告均保留。[归一化推导与可执行对照](polaris_normalization.zh-CN.md) · [原始审计报告](results/polaris_normalization_report.json)

双层斜磁场 OH 审计使用成对的偏振背景来分离传播矩阵的作用。分子柱密度相同时，按源代码推导的 POLARIS 系数重现透射偏振差分，误差为相应 Stokes 峰值的 $3.30\times10^{-6}$，包括虚部线型因子和色散符号。JAX 的实际计算采用经独立投影的完整复 Voigt 线型。单层磁场的加性扰动 JVP 与 SciPy 参考的差约为峰值的 $2.03\times10^{-10}$。[色散审计](polaris_normalization.zh-CN.md#斜磁场色散与-stokes-约定) · [完整报告](results/polaris_dispersion_report.json)

对于 H I，固定版本的目录给两个能级都赋予统计权重 3。物理超精细能级的权重分别为 1 和 3。在相同柱密度和 80 K 条件下，测得 POLARIS 标量和分裂模式的积分不透明度分别为物理值的 0.666525 和 1.333050。两个结果均与目录权重、相机系数所预测的值一致，相对误差在 $2.14\times10^{-10}$ 内。[推导](polaris_normalization.zh-CN.md#固定柱密度下的-h-i-统计权重) · [H I 报告](results/polaris_hi_catalog_report.json)

<a id="co-loc-reference-audit"></a>

## CO–LOC 参考核查

M17 对照脚本原来读取 LOC 的周期性布居检查点，并把重算标为「相同布居」。归档日志显示，检查点来自第 24 步，相机光谱来自第 25 或 27 步。核查在锁定版本的 LOC 即将计算相机光谱时保存所用布居，记录其来源，并在固定布居下比较连续谱线传播与 LOC 相机的离散方案。这一对照验证相机传播。非均匀三维云内的耦合激发仍由 M20 的独立稠密参考验证。[LOC 保存和提前停止逻辑](https://github.com/mjuvela/LOC/blob/4fec8e76f0545ad14ec7760c4c1494e27e20d948/LOC_OT.py#L3653-L3669) · [M17 归档报告](results/loc_comparison_report.json) · [M20 独立参考](results/nonlocal_cartesian_report.json)

在两组历史 121 谱道算例中，旧布居造成的谱差最多为 LOC 对比度峰值的 0.00924%。核验并固定最终布居后，连续多普勒位移与 LOC 的谱差为峰值的 1.39–1.59%。仅匹配谱道取整就降到 0.10–0.16%。在精确体素段长上匹配 LOC 的线宽查表和截断后，差异约为 0.0022%。再匹配 LOC 的轴向射线步进，历史设置及 CPU 布居复跑的最大差异为峰值的 $2.02\times10^{-7}$。LOC 规则仅用于对照脚本，JAXPolRT 相机继续使用连续频差。[同步相机报告](results/loc_synchronized_camera_report.json) · [离散相机对照实现](loc_camera.py)

谱道加密使用 $33\times33\times9$ 网格第 27 步的同一份布居，在 121、241、481 和 961 个谱道上重算相机，每次都核验布居逐字节一致，不再迭代布居。最大速度取整差从 9.17 降至 1.30 m/s。CO(2–1) 相对连续传播的最大峰值差从 121 道的 1.58% 降至 481 道的 0.91%，再在 961 道回升到 1.08%。匹配全部相机离散规则后的最大差在四种网格上都低于峰值的 $2.53\times10^{-7}$。加密只改变相机谱道，激发和几何固定。[固定布居的谱道加密报告](results/loc_camera_refinement_report.json)

新的谱道加密需要原始算例目录及其来源报告。脚本通过已记录的哈希核验分子目录、参考源码和内核、相机输入、最终布居与原始光谱。它先按原谱道数重算整幅相机，再测试更细的网格。对于早于哈希记录的旧算例，用 `benchmarks/nonlocal_loc.py` 重建基准对照。[加密脚本](loc_camera_refinement.py)

LOC 的笛卡尔 `clsolve 1` 路径用以元素数计的偏移定位 float32 碰撞伙伴比例。M17 每格使用同一对正仲 H₂ 比例，归档算例各批次的起点也保持了比例对的顺序。空间变化的比例需要先验证读取。`clsolve 0` 可用于全盒都有气体和 CO 的验证。该路径在比例文件读取前跳过低密度或低丰度体素，因此以后用比例文件做含真空的验证时，需要另行检查读取。`nside 0` 是六方向调试路径，其黑体平衡试验用于展示失效。物理对照用正的 NSIDE，并检查全盒。[LOC 碰撞比例读取](https://github.com/mjuvela/LOC/blob/4fec8e76f0545ad14ec7760c4c1494e27e20d948/LOC_OT.py#L2678-L2691) · [CPU 布居读取](https://github.com/mjuvela/LOC/blob/4fec8e76f0545ad14ec7760c4c1494e27e20d948/LOC_OT.py#L2424-L2431) · [边界权重](https://github.com/mjuvela/LOC/blob/4fec8e76f0545ad14ec7760c4c1494e27e20d948/LOC_OT.py#L1090-L1102)

在使用公开 LAMDA 目录和空间变化碰撞比例的独立 24 格算例中，在 LOC 临时副本上修正设备端字节偏移后，设备与主机求解的全盒最大 CO(1–0) 激发温度差从 3.03 K 降到约 17 μK。另一组气体和背景均为 2.725 K 的 24 格算例，在 NSIDE 0、2、4、8、16 上的全盒最大 CO(1–0) 偏差约为 200、20.3、3.93、1.93、1.96 mK。各算例均满足 LOC 的布居更新停止条件。最细角网格仍未达到该算例的 1 mK 热平衡门槛，因此该算例暂不能作为非均匀三维激发的已验证 LOC 基准。这些偏差与物理输入和角度求积相关。[碰撞比例与全盒报告](results/loc_reference_checks_report.json) · [公开 CO 数据](https://home.strw.leidenuniv.nl/~moldata/CO.html)

JAXPolRT 也使用这一热平衡算例的原始气体和碰撞伙伴数组、同一谱学目录以及 48 个 JAX 求积方向进行计算。CO(1–0) 和 CO(2–1) 的全盒最大热平衡误差分别为 0.023 和 0.118 μK，最大相对速率平衡残差为 $2.91\times10^{-13}$。两边分别与解析热平衡解比较。[JAX 同输入核查报告](results/loc_jax_thermal_report.json)

谱道加密以 `benchmarks/nonlocal_loc.py` 生成的算例目录为输入。全盒核查即使未通过热平衡门槛也会保存 JSON 报告。两条命令均需要配置 PyOpenCL 和 CPU OpenCL 平台的 Python 环境。

```sh
python benchmarks/loc_camera_refinement.py --loc /path/to/LOC_OT.py \
  --loc-python /path/to/python-with-opencl --case /tmp/jaxpolrt-loc/w33_n2_c121 \
  --workdir /tmp/jaxpolrt-loc-camera
python benchmarks/loc_reference_checks.py --loc /path/to/LOC_OT.py \
  --loc-python /path/to/python-with-opencl --catalog /path/to/co.dat \
  --workdir /tmp/jaxpolrt-loc-reference-checks
```

## 压力测试范围与保留的差异

压力测试用固定阈值检验前向值、JVP 和投影 VJP，并与独立参考比较。测试覆盖零磁场和磁场加性扰动、真空不透明度、偏移达 150 倍线宽的速度、强磁分裂、跨多个数量级的 Voigt 阻尼、大角度法拉第旋转和光学厚的偏振本征模。`--strict` 要求前向与导数检查通过。`--strict-historical` 另外要求归档的有限步长探测与参考比较通过。两种模式都报告原始差异。[脚本](scientific_stress.py) · [导数审计](audit_derivatives.zh-CN.md)

审计修复了普通高斯三重线近透明本征模的处理。现在用正值线型因式分解构造小的吸收本征值，避免相减两个已经舍入的大系数。在名义光深 $10^6$ 和 $10^{10}$ 下，利用三重线结构的求解器及其直接对比度前向路径均通过原有圆偏振本征模检查，包括 JVP 和 VJP。在这些极端参数下，该因式分解的验证范围限于相应线模型和边界条件。一般的尘埃混合传播矩阵和任意偏振入射背景需要独立验证。

瑞利平板的光深为 $10^5$、反照率为 $1-10^{-10}$ 时，源矩通量形式能保留微弱的加性散射响应。76 位精度参考给出的响应范数为 $4.95\times10^{-13}$。相对 JVP 误差和投影 VJP 相对误差分别为 $2.94\times10^{-6}$ 和 $2.86\times10^{-11}$，均低于原有的 $3\times10^{-5}$ 阈值。原稠密 FP64 参考响应与 Decimal 高精度结果相差 70.7%，历史比较仍未通过。响应对所选角度求积敏感。[高精度复现](scattering_decimal_audit.py) · [通量平衡与条件数](../docs/scattering_scalability.zh-CN.md#方程收敛之外的精度)

对于真空中的加性密度扰动，保留的固定步长探测与解析零密度极限相差 $3.22\times10^{-5}$，仍超过原有的 $3\times10^{-5}$ 阈值。单侧 Richardson 外推去除主要有限步长误差后，与同一解析极限的相对差为 $6.48\times10^{-10}$。JVP 和 VJP 与之相符，相对误差为 $2.00\times10^{-12}$。原有限步长测试的失败仍可复现。[完整压力测试报告](results/scientific_stress_report.json)

## 散射内存

在 $N^3$ 网格上，固定角度数为 $A$，每条光线含 $O(N)$ 个分段。若保存每个角度、每个目标体素的填充路径，则需要 $O(AN^4)$ 的内存。对 int32 体素索引和 FP64 路径长度，内存的保守上界是 $12AN^3(3N-2)$ 字节。在 $N=64$、$A=128$ 时，仅这些数组就约有 76.5 GB，系数和自动微分工作区另计。

取向电偶极求解器按方向或恒星源及目标体素块生成、使用路径，保留分段常量光线积分。现有基准覆盖 16 个方向的有限光深 $12^3$ 云体。表格化 Mueller 求解器和笛卡尔瑞利求解器仍使用填充的路径数组。[扩展性测量与限制](../docs/scattering_scalability.zh-CN.md) · [取向云体扩展性报告](results/aligned_cloud_scaling_report.json)

## 物理范围与外部指定量

| 过程 | 当前物理范围 | 外部输入或缺少的耦合 |
| --- | --- | --- |
| 尘埃发射与二向色吸收 | 按层顺序求解有限光深 IQUV，支持谱线窗口内的尘埃耦合 | 颗粒光学性质与取向由用户指定 |
| 尘埃平衡 | 笛卡尔网格上的非灰吸收和热再发射，支持随方向变化的开放边界照明 | 加热方程的范围限于吸收与热再发射。散射、随机加热及自洽取向需要其他模型 |
| 正常与反常塞曼效应 | 母能级的 LTE 和非 LTE 布居、磁子能级的统计布居、重叠的反常塞曼分量和可选色散 | 磁子能级的取向、相干和激射饱和超出模型范围 |
| 局域分子激发 | 有限局域逃逸概率闭合，包含碰撞和黑体背景、外部给定平均强度或传输后的连续谱 | 分子谱线之间的空间辐射交换由独立的非局域求解器处理 |
| 非局域分子激发 | 平板或开放边界笛卡尔几何的标量多能级激发，包含分辨速度的体素间谱线辐射交换，并检验隐式导数 | 笛卡尔激发使用黑体边界、高斯线型和独立跃迁窗口。偏振形式解使用由此得到的母能级布居 |
| 瑞利散射 | 平板和笛卡尔几何中的自洽偏振相干矩。笛卡尔几何支持非偏振方向性边界和受衰减的直达点源光 | 标量消光、外部给定的尘埃性质、瑞利相函数 |
| 表格化 Mueller 散射 | 针对依赖散射角且镜像对称的相矩阵，自洽求解笛卡尔 IQUV 传输，包含恒星直达光束和经过检查的隐式导数 | 随机颗粒取向、标量消光、外部给定的光学性质及热源。须对所给相矩阵检验角度求积 |
| 取向偶极散射 | 笛卡尔自洽连续谱，包含互易光学张量的投影、偏振热发射、二向色消光、双折射和多次散射。每体素存储九个相干分量，按块处理体积路径 | 颗粒坐标系、温度和张量由用户给定。电偶极散射适用于小颗粒近似 |
| 斜视角观测 | 精确的体素光线分段和守恒的有限像素柱积分 | 固定几何下的物质参数导数。子像素 Stokes 需要进行求积收敛检查 |
| 仪器响应 | 高斯波束、有限谱通道和采用标量主波束的复 Stokes 可见度 | 完整天线 Jones 定标及噪声似然超出模型范围 |

非局域平板解可以为含尘埃的相机计算提供布居。在相机传输期间布居固定，尘埃的反馈不进入激发方程。

## 可复现性与资源

常规 CPU 回归在 GitHub Actions 上运行，使用 Python 3.12 和包固定的 JAX 0.12.1。回归包含采用 76 位高精度参考的严格散射比较。针对 `main` 的拉取请求自动运行压力测试，也可手动启动。任务失败时仍会保留 JSON。外部求解器比较使用固定的参考版本。根据源代码推导的外部程序常数和查表约定，与原始差异一起报告。[CPU 回归工作流](../.github/workflows/numerical-regression.yml)

资源测试脚本分别报告追踪及降低、编译、首次执行和同步热执行的时间。Linux 的峰值 RSS 是进程累计驻留内存峰值，包含导入和运行时。编译器缓冲区大小是估计值。仅在设备提供分配器计数时才报告这些计数。本审计环境仅提供 CPU。GPU 数值正确性、执行时间和设备峰值内存尚无测量结果。[资源测试脚本](solver_resources.py) · [CPU 测量](results/solver_resources_cpu.json)

```sh
python -m pytest -q
python benchmarks/scientific_stress.py --strict --report /tmp/stress.json
python benchmarks/solver_resources.py --co-catalog /path/to/molecule_co.inp \
  --platform cpu --report /tmp/cpu-resources.json
python benchmarks/solver_resources.py --fixture rayleigh \
  --platform cpu --report /tmp/rayleigh-resources.json
```

严格压力测试通过。资源测试脚本在有兼容 JAX 设备的机器上接受 `--platform gpu`。

在 M16 固定温度相机测试中，使用固定版本的 Planck 常数和不透明度查表规则，可通过独立的闭式光线积分预测 SI 计算与 RADMC-3D 逐像素的带符号差异。未解释的差异最多为对比度峰值的 $1.64\times10^{-13}$。原始误差 $3.66\times10^{-4}$ 仍超过最初的 $10^{-5}$ 阈值，可用 `--strict-raw-camera` 执行原阈值的验收。原有 RADMC 温度、图像和不透明度均已保留。[M16 报告](results/dust_equilibrium_report.json)

| 参考程序 | 固定版本 |
| --- | --- |
| RADMC-3D | `669afb6063f8052c9d0f8a95e590a96afc3563a5` |
| POLARIS | `03280f5a555952bd5c6c3dcd7c881454ed637c24` |
| LOC | `4fec8e76f0545ad14ec7760c4c1494e27e20d948` |

M16 和 M17 均附有外部比较和独立比较的记录。报告分别给出局域残差、全局能量平衡、网格收敛、蒙特卡洛方差和闭合误差。[里程碑证据](milestones.zh-CN.md#dust-radiative-equilibrium)

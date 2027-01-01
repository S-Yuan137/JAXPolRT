# 塞曼传输与谱线数据

[English](zeeman.md) · 简体中文

## 磁场极性与圆偏振

观测视线 $\hat n$ 从观测者指向云内，$B_{\rm los}=\mathbf B\cdot\hat n$ 和 $v_{\rm los}=\mathbf v\cdot\hat n$ 均以远离观测者为正。右手相机基的 $z$ 轴沿光子传播方向，因此 $B_{z,\rm cam}=-B_{\rm los}$。采用 $e^{i(kz-\omega t)}$ 时，偶极参考解定义 $V=-2\,\mathrm{Im}(E_x E_y^*)$。跨程序比较时需同时核对这些约定。[观测方向](../forward.zh-CN.md) · [Crutcher 等 2010](https://doi.org/10.1088/0004-637X/725/1/466) · [偶极参考解](../../benchmarks/anomalous_reference.py)

在光学薄、弱分裂且源函数固定的极限，令两支圆偏振谱为 $I_\pm(\nu)=I_0(\nu\pm C_Z B_{\rm los})/2$。取和与差得到 $I\simeq I_0$ 和 $V\simeq C_Z B_{\rm los}\,\partial_\nu I_0$。若表中 $Z$ 是单位磁场下的双支总间距，则单侧系数的绝对值为 $|C_Z|=|Z|/2$。OH 1667.359 MHz 示例中 $C_Z=9.8110\times10^9$ Hz/T，$14.4\,\mu{\rm G}$ 对应单侧位移 14.13 Hz。即使谱道按退行速度递增排列，公式中也应对频率求导。[Lankhaar 与 Teague 2023，式 2](https://doi.org/10.1051/0004-6361/202345840) · [Crutcher 与 Kemball 2019，图 2 与表 1](https://doi.org/10.3389/fspas.2019.00066) · [OH 配置](../../examples/corefinder_forward.toml)

| 入口 | 磁场和系数 |
| --- | --- |
| `weak_zeeman_emissivity` 与 `weak_zeeman_fit` | 两者都使用 $B_{\rm los}$ 和 $C_Z$。拟合允许额外的正比于 $I$ 的模板。光深、速度结构和磁场反向都可能使估计偏离实际磁场。[诊断函数](../../jaxpolrt/diagnostics.py) |
| `[zeeman]` 与 `zeeman_triplet_coefficients` | TOML 中填写 $C_Z$。正向入口把 $-C_Z$ 传给使用 $B_{z,\rm cam}$ 的高斯相机核。此核保留有限分裂，忽略色散。[正向入口](../../jaxpolrt/forward.py) · [计算核](../../jaxpolrt/zeeman.py) |
| `[lines.<name>]` | 两能级朗德因子相等时，谱表三重线在相机系使用 $-g\mu_B/h$。多分量模式直接读取带符号的子能级位移。[谱表预处理](../../jaxpolrt/line_model.py) |

## 分量归一化与弱场展开

分组顺序为 $q=m_u-m_l=0,+1,-1$。POLARIS 的两支圆偏振标签使用相反的磁量子数差。JAXPolRT 重排分量，并逐组归一化强度，$\sum_i p_{qi}=1$。假设各磁子能级按统计权重布居，单位特斯拉下的位移为 $d_{qi}=(\mu_B/h)(g_u m_u-g_l m_l)$，这里的 $g$ 表示朗德因子。令 $\Delta=\sqrt{2}\sigma_\nu$、$x=(\nu-\nu_c+i\gamma)/\Delta$，$\gamma$ 为洛伦兹半高半宽。[Lankhaar 与 Teague 2023，式 1 与附录 A](https://doi.org/10.1051/0004-6361/202345840) · [`_read_components`](../../jaxpolrt/catalogs.py)

$$
\Phi_q=\frac{1}{\sqrt{\pi}\Delta}\sum_i p_{qi}\,
 w\left(x-\frac{d_{qi}|\mathbf B|}{\Delta}\right),\qquad
A=\frac{\Phi_{+}+\Phi_{-}}{2}.
$$

令 $\mu=B_{z,\rm cam}/|\mathbf B|$，磁场方位角 $\chi$ 从相机 $+x$ 轴朝 $+y$ 轴量取。投影复线型为

$$
\begin{aligned}
P_I &= A+\tfrac12(\Phi_0-A)(1-\mu^2),\\
(P_Q,P_U)&=\tfrac12(\Phi_0-A)(1-\mu^2)(\cos 2\chi,\sin 2\chi),\\
P_V&=\tfrac12(\Phi_{+}-\Phi_{-})\mu .
\end{aligned}
$$

标量积分消光系数乘以 $\operatorname{Re}P$ 得到 $\eta$。由 $\int\operatorname{Re}\Phi_q\,d\nu=1$ 可知，Stokes I 消光的频率积分与倾角无关。偏振分量的虚部乘以相同的消光系数得到 $\rho$，其中 $K_{QU}=+\rho_V$。重叠谱线在每个体素内先叠加系数，再求解传输。[`_project_profile`](../../jaxpolrt/anomalous.py) · [矩阵符号](../../jaxpolrt/stokes.py) · [爱因斯坦 A 系数推导](../../benchmarks/polaris_normalization.zh-CN.md)

为处理零场极限，令 $d_*=\max |d_{qi}|$、$s=d_*|\mathbf B|/\Delta$、$M_{qk}=\sum_i p_{qi}(d_{qi}/d_*)^k$。所有位移为零时，三组线型重合。其余情形使用泰勒展开

$$
\sqrt{\pi}\Delta\,\Phi_q \simeq
\sum_{k=0}^4 \frac{(-s)^k}{k!} M_{qk}\,w^{(k)}(x).
$$

对称的 $\pi$ 组和互为镜像的 $\sigma$ 组使 $\Phi_0-A=O(s^2)$、$\Phi_{+}-\Phi_{-}=O(s)$。实现中先解析消去角度分母对应的幂次，再计算笛卡尔磁场分量的乘积。偶次项保留至四阶、奇次项保留至三阶、切换条件 `split_sq < 1e-5` 和整块跳过分裂计算均为 JAXPolRT 的数值设计。[文献中的二阶展开，式 A.4–A.9](https://doi.org/10.1051/0004-6361/202345840) · [弱场与混合场验证](../../benchmarks/extreme.zh-CN.md#弱场-cn-相机)

当频率维共享同一判据，且线型数组末端与至少 64 个体素和谱线组合的掩码形状匹配时，相机按前缀计数将两类样本排入八个块。最多只有一个块需要两套表达式。沿深度传播前恢复体素和谱线的原始顺序。实际能跳过多少工作受批处理方式影响，尤其是在 `vmap` 下。自动微分沿原本逐样本选择的表达式计算，恰在分支切换处不保证严格可微。

在纵向磁场中，$I\pm V$ 各自以光深 $\tau_I\pm\tau_V$ 传播。线偏振 $Q+iU$ 乘以因子 $\exp(-\tau_I+i\int \rho_V\,ds)$。[等温回归算例](../../tests/test_pattern_transport.py) 用这组解析解核对四个 Stokes 分量和每个体素的纵向磁场导数，覆盖正负磁场、零场极限与切换点两侧。[分块实测](../../benchmarks/extreme.zh-CN.md#cn-线型分组)

## 各算例的验证范围

CATS 子块的选取、双层混合线、设定光深和入射谱均为项目自建测试。谱线参数校验与外部程序审计各有其参考输入。[CATS 来源](../../examples/data/README.zh-CN.md) · [固定版本 POLARIS 数据](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas) · [Reissl 等 2016](https://doi.org/10.1051/0004-6361/201424930) · [Brauer 等 2017](https://doi.org/10.1051/0004-6361/201629001)

- **高斯三重线与 OH。** CATS 有限光深算例用 DOP853 独立积分。冷前景验证分别按正序与倒序解析传播双层介质中的两种圆偏振本征模。OH 1665/1667 MHz 的 LTE 算例另用对称矩阵本征分解。相同 OH 柱密度下，固定版本的 POLARIS 分裂相机给出的积分消光是标量路径的两倍，零场时亦然。审计将差异定位到角向乘子。[光深算例](../../benchmarks/zeeman_depth.py) · [OH 参考解](../../benchmarks/oh_reference.py) · [同柱密度审计](../../benchmarks/polaris_normalization.zh-CN.md)
- **H I 21 cm。** 下、上能级 $F=0,1$ 对应的简并度 $2F+1$ 分别为 1 和 3。固定版本的气体谱表存为 3 和 3。对可执行程序的审计同时计入了此差异和相机归一化差异。[Furlanetto 等 2006，式 11](https://doi.org/10.1016/j.physrep.2006.08.002) · [谱表](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/h1.dat) · [审计程序](../../benchmarks/polaris_zeeman.py) · [结果](../../benchmarks/results/polaris_hi_catalog_report.json)
- **CN。** 跃迁 14 和 15 的圆偏振组质心间距与文献中的 2.17 和 0.56 Hz/µG 核对。跃迁 15 的二阶矩参考值为 $\bar Q=4.27$ 与 $\Delta Q=-0.53$。独立谱线验证与相机共用同一谱表，以偶极投影、SciPy `wofz` 和 DOP853 积分求解。[Vlemmings 等 2019，表 A.1](https://doi.org/10.1051/0004-6361/201935459) · [Lankhaar 与 Teague 2023，表 1 与式 5](https://doi.org/10.1051/0004-6361/202345840) · [CN 校验](../../benchmarks/anomalous_cn.py) · [独立求解器](../../benchmarks/anomalous_reference.py)

**CN 分支强度。** 独立角动量投影核对了七条谱线的归一化权重。固定版本 CN 谱表中，13、16、17 号跃迁的 π 组总权重为预期的两倍。固定版本 POLARIS 相机在横场下给出的这三条线的原始积分光深是标量值的三倍，另外四条线为两倍。JAXPolRT 对所有谱线统一采用组内归一化。[偶极推导与有限光深导数检查](../../benchmarks/polaris_normalization.zh-CN.md) · [结果](../../benchmarks/results/polaris_branch_report.json)

**CN 速度零点。** 固定版本谱表采用 113.488142 和 113.490985 GHz，Vlemmings 等列出 113.4881202 和 113.4909702 GHz。频差为 21.8 和 14.8 kHz，对应速度差的绝对值约为 57.6 和 39.1 m/s。比较速度质心前需统一静止频率。文献分裂系数与二阶矩校验无法约束该零点差异。[谱表跃迁 14 和 15](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/cn.dat#L440-L441) · [Vlemmings 等 2019，表 A.1](https://arxiv.org/pdf/1904.01632)

## 斜视 OH 相机的物理场导数

[原生 OH 测试](../../tests/test_nonlte_zeeman.py)使用非均匀 2 × 2 × 3 云和示例双能级碰撞数据，逐项核对 CLI 输出与 JIT 正演的 17 × 3 × 3 × 4 原生比强度，单位为 W m⁻² Hz⁻¹ sr⁻¹，未经接收机处理。视线沿 (2, −1, 3)，光子轴反向。入射场无偏振，标量激发忽略磁分裂，因此所有磁矢量同时绕光子轴主动旋转时，按 IQUV 顺序，每弧度的解析导数为 $(0,-2U,2Q,0)$。此检验独立于差分。

按 $X+s\,\Delta X$ 分别扰动世界坐标下的密度（kg m⁻³）、气体温度（K）、速度（m s⁻¹）和磁场（T）。密度同时改变碰撞伙伴与 OH 数密度，温度改变碰撞率与热展宽，速度同时改变激发和相机线型，磁场只影响偏振传输。固定几何、丰度、谱网格与角度权重，中心差分两侧分别重新求解布居。

CPU FP64 下，按各 Stokes 分量自身的导数绝对峰值归一化，最小峰值为每单位 s 的 1.49e-24（SI）。步长从 0.004 减半到 0.002，四种分布式扰动和单体素密度扰动中的最大相对误差从 3.18e-6 降至 7.95e-7。中心像素加权投影的正反向导数相对差小于 4e-12。中心像素的所有子射线都不经过 (0, 0, 2)，该体素非零的密度响应来自非局域耦合，磁场伴随导数为零。详见[逐项误差](zeeman.md#material-derivatives-in-an-oblique-oh-camera)。这些方向导数检验无法证明空间收敛。

需分别检查正演收敛标志和导数是否有限。[失败测试](../../tests/test_nonlocal_cartesian_workflow.py)分别耗尽非线性迭代和正演收敛后的单向量线性求解，两者均返回无效的切向和伴随导数。复现命令为 `python -m pytest -q tests/test_nonlte_zeeman.py tests/test_nonlocal_cartesian_workflow.py -k "oblique_oh or exhausted"`。

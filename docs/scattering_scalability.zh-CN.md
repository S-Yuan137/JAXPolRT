# 散射收敛与几何存储

[English](scattering_scalability.md) · 简体中文

瑞利平板和笛卡尔求解器求解线性矩方程，并使用隐式导数。原始、切线和转置求解的回调在返回结果前分别重新计算未预条件化方程的相对残差。求解失败时，物理输出为 NaN。原始残差仍可读取，瑞利结果也保留已有的双字段元组布局。属性 `converged` 表示物理值是否有限。笛卡尔相机图像也会拒绝无效的矩。笛卡尔表格化求解器沿用同样的隐式检查，为每个角度节点显式保存 Stokes 场，并提供角度守恒诊断量。[表格化 Mueller 散射的存储和诊断](mueller_cartesian.zh-CN.md#working-memory-and-scaling)

切线方程为 $A\,\delta x=\delta b-\delta A\,x$。伴随方程为 $A^T\lambda=\bar x$。回归测试分别求证两个方程，包括原始右端较易求解而原始解已收敛，切线与伴随右端更难求解而达到迭代上限的情形。测试也确认原始解无效时，即使切线方程更易求解也会拒绝返回有限导数。[残差和物理极限回归](../tests/test_scattering_integrity.py)

## 如何设定散射求解的工作内存

在已有的 `[illumination]` 段落中设置以下两个字段，即可调整笛卡尔网格散射的工作内存。命令行也可以用 `--set illumination.krylov_restart=8` 和 `--set 'illumination.linear_solver="gmres"'` 覆盖。

```toml
[illumination]
linear_solver = "gmres"
krylov_restart = 8
```

默认重启长度为 24。减小这个值可以节省内存，但可能需要更多次传输求值。若求解失败，先查看方程残差和物理有效性检查。设 $N$ 为体素总数，$A$ 为离散方向数。Mueller 需要求解 $n=4AN$ 个未知数，瑞利和取向颗粒分别需要 $6N$ 和 $9N$ 个。取 $m=\min(n,\texttt{krylov\_restart})$，仅 FP64 基向量就占 $8mn$ 字节。以 $14^3$ 个体素和 32 个方向的 Mueller 为例，默认基向量占 67.44 MB，重启长度改为 8 后占 22.48 MB。下一个方向、物理场、小型三角系统和传输数组还会占用额外内存。`bicgstab` 使用固定数量的向量，收敛特性也不同。

[实数 GMRES 求解器](../jaxpolrt/_krylov.py)将每个 Arnoldi 向量存成一行，做两遍经典 Gram–Schmidt 正交化以减少正交性损失。每步用 Givens 旋转更新最小二乘残差估计。达到估计阈值、无法产生新的独立方向或达到步数上限时结束本轮。未使用的行保持为零，更新解时可以直接使用整张基向量表。右预条件器将修正量映射回物理变量。每轮在原方程上重算 $b-Ax$，既用于验收，也为下一轮提供起始向量。伴随求解使用转置预条件器。恢复右端项的原始尺度后若数值溢出，结果也会被拒绝。隐式求导只依赖所求解的方程，迭代和停机判断都留在求解器内部。

[Saad 与 Schultz 1986](https://doi.org/10.1137/0907058) · [Giraud 等 2005](https://doi.org/10.1007/s00211-005-0615-4) · [CPU 实测与复现命令](../benchmarks/extreme.zh-CN.md#散射求解工作内存)

### 源迭代

如果方向场占用的工作内存成为瓶颈，可在 `[illumination]` 中设置 `linear_solver = "source_iteration"`。三种笛卡尔散射模型均可使用。按 [Mueller 教程](mueller_cartesian.zh-CN.md)准备好输入后，也可以直接运行

```sh
jaxpolrt forward --config examples/mueller_scattering.toml --set 'illumination.linear_solver="source_iteration"'
```

令 $\mathcal{A}=I-T$，其中 $T$ 传播漫散射贡献。从 $x_0=0$ 开始，依次计算 $x_{k+1}=x_k+(b-\mathcal{A}x_k)=b+Tx_k$。[求解器](../jaxpolrt/_krylov.py)每轮重算原方程残差，保存固定数量的场。切线和伴随分别隐式求解含 $\mathcal{A}$ 和 $\mathcal{A}^T$ 的方程，无需记录迭代历史。对于任意 Mueller 表，每个场仍需保存 $A$ 个方向、$N$ 个体素的 $4AN$ 个 Stokes 分量。流式几何可进一步限制路径数组的大小。

扫描次数上限为 `maxiter * krylov_restart`，默认为 $32\times24=768$。光学厚且接近保守散射的云体可能困住辐射，使收敛很慢。残差超限将使相应结果失效。解读图像前请检查 `illumination_converged` 和 `illumination_relative_residual`，必要时保持物理输入不变，改用 GMRES 或 BiCGSTAB。[单体素回归](../tests/test_mueller_workflow.py)使用均匀辐射浴中的纯各向同性散射，验证第 $k$ 次扫描的解析残差 $(1-e^{-\tau_{1/2}})^k$。

[经典与加速 Lambda 迭代，Rybicki 与 Hummer 1991](https://ui.adsabs.harvard.edu/abs/1991A%26A...245..171R/abstract) · [CPU 速度与内存对照](../benchmarks/extreme.zh-CN.md#源迭代) · [显式路径求导](../benchmarks/extreme_paths.zh-CN.md)

### Mueller 求解参数

下面的参数仅用于 `phase_function = "mueller"`，写入 `[illumination]`，也可作为同名静态参数传给 `solve_mueller_cartesian`。建议先用默认的 GMRES，再逐项调整，对照同一场景的残差、相机结果和导数。

**光学厚的散射体素。** 光子在离开体素之前需要多次散射时，可试用 `mueller_preconditioner = "isotropic"`。令 $q_a=w_a/(4\pi)$，$u_a=\sigma\Lambda_{aa}$。这里 $\Lambda_{aa}$ 是沿方向 $a$ 的光线对目标体素自身发射率的积分权重。在开放网格中，$u_a=\omega(1-e^{-\tau_a})$，其中 $\omega$ 是反照率，$\tau_a$ 是中心到体素面的光深。收敛最慢的模式常接近局域平均强度的变化。用秩一矩阵 $u q^T$ 近似这部分反馈，得到作用于残差 **I** 分量的逆算子及其转置

$$
M^{-1}r=r+u\frac{q^T r}{1-q^Tu},\qquad
M^{-T}r=r+q\frac{u^T r}{1-q^Tu}.
$$

校正保持 Q、U、V 分量不变。每次计算物理传输时仍使用用户提供的偏振相矩阵和全部方向。GMRES 和 BiCGSTAB 使用右预条件，源迭代采用 $x_{k+1}=x_k+M^{-1}(b-\mathcal A x_k)$。默认 `"diagonal"` 保留原来的同方向 Krylov 预条件和普通源迭代。隐式微分时固定数值预条件。近似分母不超过 $32\epsilon$ 时校正退回恒等映射。强前向散射仍需加密方向，此项优化可能收益很小。

**仅部分体素散射。** 仅 GMRES 支持 `mueller_active_cells = K`。先计算各频段 $\sigma=\rho\kappa_{\rm sca}$，再对非零散射体素计数。上限应覆盖各频段以及预计的模型变化。无法确定时省略此参数。设备用互不相同的零散射体素补足空位。超出上限会判定结果无效，不会按阈值舍去弱散射。上限达到或超过总体素数时使用全网格求解。

将选中体素和其余体素分别记为 $S,P$。零散射体素不贡献漫射场的散射源项，因此方程可精确分块

$$
\mathcal A=\begin{pmatrix} B&0\\ C&I\end{pmatrix},\quad
Bx_S=b_S,\quad x_P=b_P-Cx_S,\quad
\lambda_P=g_P,\quad B^T\lambda_S=g_S-C^Tg_P.
$$

所有体素仍参与吸收、发射和透射。对重启长度 $m$、方向数 $A$、总体素数 $N$，FP64 Arnoldi 基向量由 $32mAN$ 降至 $32mAK$ 字节。恢复的辐射场和部分工作数组仍覆盖全网格，额外传输和索引可能增加耗时。缩减只发生在线性求解回调内部。隐式微分用**完整算子**形成 $\delta b-\delta\mathcal A\,x$，因此保留在真空体素中新增微量散射的响应。恢复后的正向、切向和伴随解各自接受原方程残差检查。[真空回归](../tests/test_scattering_integrity.py)

[近似 Λ 算子，Olson、Auer 与 Buchler 1986](https://ui.adsabs.harvard.edu/abs/1986JQSRT..35..431O/abstract) · [Sherman 与 Morrison 1950](https://doi.org/10.1214/aoms/1177729893) · [JAX 隐式求解](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html) · [稠密对照和实测](../benchmarks/extreme_mueller.zh-CN.md)

### 稠密角度场和高光深

**迭代基占用内存较大时**，先把 `krylov_restart` 缩短到 4。如果重启次数过多，再恢复较长的重启长度，试用 `mueller_angular_rank = 9`。仅 GMRES 支持，整数 $k$ 范围为 1 到 $4A$，省略或取 $4A$ 会保留完整角度基。对选中的 $K$ 个体素（默认 $N$ 个），FP64 下 Arnoldi 向量由 $32mAK$ 字节降至 $8mkK$ 字节，实际向量数还受方程维数限制。**返回的 IQUV 场和完整残差各自仍有 $4AN$ 个分量**，所有方向都参加角度求积。

每个频段在天球基底下的加权 Mueller 算子是 $4A\times4A$ 矩阵。令 $R$ 选取相应体素，再投影到前 $k$ 个右奇异向量，记 $E=R^T$，$P=ER$。每次重启基于残差 $r=b-\mathcal A x$ 近似求解投影方程，再重建修正量

$$
B=R\mathcal A E,\quad B y\simeq Rr,\quad
\Delta x=E y+(I-P)(r-\mathcal A E y).
$$

转置问题先取 $p=(I-P)r$，求解 $B^T y\simeq R(r-\mathcal A^T p)$，再用 $p+Ey$ 修正。每个频段预先计算一次相矩阵与角度基的乘积。每次重启均检查**完整方程残差**。子空间以外的角度模式仍参与散射，因此即使投影方程已收敛也可能需要继续迭代。若不收敛，请提高 $k$ 或去掉此设置。奇异值分解的准备工作量随 $O((4A)^3)$ 增长，小问题或强各向异性场景可能更慢。奇异值接近时，不同设备选出的子空间可能不同。子空间只在数值求解中固定，隐式微分保留完整相矩阵的变化，包括从零激发新偏振分量的扰动。

**辐射在多个体素之间反复散射时**，保持重启长度与容差一致，对比 `mueller_preconditioner = "diffusion"` 和 `"isotropic"`。前者支持 GMRES 和 BiCGSTAB。用六个相邻体素的对称平均 $H$ 近似散射平均强度 $y=\omega J$ 的空间耦合，网格外的修正量为零。沿用上面的 $u,q$ 可得

$$
d=1-q^T u,\quad g=1-\frac{1-\omega}{d},\quad
(I-\operatorname{diag}(g)H)y=\frac{\omega}{d}q^T r_I,\quad
(M^{-1}r)_I=r_I+(u/\omega)y.
$$

仅数值预条件器将 $g$ 限制在 $[0,1]$，反照率为零或 $d\le32\epsilon$ 时关闭当地耦合。固定做九步切比雪夫迭代，在 $\operatorname{diag}(g)H$ 的特征值 $t$ 上，误差多项式为 $T_9(t/s)/T_9(1/s)$，其中 $s=\mathrm{sech}(2/9)$。奇数阶保证耦合为零时恢复局域修正。转置求解交换角度因子的次序，并改用 $H\operatorname{diag}(g)$。物理算子保留指定路径、各向异性、边界和所有 Stokes 分量。网格长宽比大或辐射方向性很强时收益可能有限。网格和角度采样的收敛性仍需单独检查。

以上修正与投影是本项目的数值设计，参考了[扩散加速，Larsen 1984](https://doi.org/10.1080/00411458408211656)、[切比雪夫迭代，Barrett 等 第 2.3.9 节](https://www.netlib.org/templates/templates.pdf)、[低秩逼近，Eckart & Young 1936](https://doi.org/10.1007/BF02288367) 和 [GMRES，Saad & Schultz 1986](https://doi.org/10.1137/0907058)。[操作示例](tutorials/tabulated-mueller.zh-CN.md) · [实测结果](../benchmarks/extreme_mueller.zh-CN.md)

### 局部散射与单相机求解

单个 Mueller 视角可以同时设置 `mueller_camera_only = true` 和 `mueller_active_cells = K`。使用 GMRES 和 `"diagonal"` 或 `"isotropic"` 预条件，省略 `mueller_angular_rank`。当 $K\ll N$ 且方向很多时，这种模式最有用。稠密云体、多视角以及需要漫射平均强度驱动谱线激发的模型请保留默认求解。配置阶段会拒绝不支持的组合。

把离散散射响应写为 $T=\Lambda\sigma P$，角度求积权重已包含在 $P$ 内。$b$ 包含入射边界、热辐射和直达光照明项。$R$ 提取选中体素，$E=R^T$，$Q=I-ER$。未选中体素的散射系数严格为零，因而 $TQ=0$。在给定离散下可用[分块消元](https://doi.org/10.1007/b105056)精确得到

$$
B=I-RTE,\quad By=Rb,\quad z=Q(b+TEy),\quad I_{\rm diff}=Ey+z.
$$

GMRES 向量、迭代解和右端项各有 $4AK$ 个分量。给定相机方向后，逐方向重建剩余体素的强度，累加相机散射贡献，并对全网格检查 Stokes 偏振锥。相对残差为 $\|Rb-By\|/\|Rb\|$，零右端项的零解记为 0。重建在精确算术下满足其余方程，因此该残差是完整相对残差的上界。API 返回 $4N$ 个发射率分量及诊断信息。输入边界图、显式射线路径、标量局域反馈、相矩阵和编译器工作区仍需内存。大规模开放网格建议使用流式路径或扫描。

**零散射系数也可以有非零导数。** 原先不散射的体素被扰动后，会改变抵达散射区的光。一阶变化包含第三项

$$
B\,\delta y=R\,\delta b+R\,\delta T\,E y+R\Lambda\,\delta\sigma\,P z.
$$

隐式算子保留反馈 $R T Q(h b+T E y)$，另设恒等方程 $h=1$，从而保持对 $(y,h)$ 的线性。该反馈在计算点为零，其微分给出上式最后一项。正向、切向和转置 GMRES 均只需对 $B$ 或 $B^T$ 迭代，各自检查残差。求导时每批最多重建八个入射方向，重复计算出射方向上的传播。相机源项中，未选中体素的强度与 $\sigma=0$ 相乘，因此可固定这部分强度，同时保留它与 $\delta\sigma$ 的乘积。重算可能增加求导耗时。

跨越散射区域变化的高阶导数请使用完整求解器。有限改动云体前应重新计数，实际激活一个体素可能需要提高上限。舍弃很小的正散射系数会改变物理问题。[JAX 隐式微分](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html) · [独立相机和间接照明导数对照](../benchmarks/mueller_cartesian.py) · [实测结果](../benchmarks/extreme_mueller.zh-CN.md#单视角稀疏相机)

## 方程收敛之外的精度

残差达到验收要求表明所构建线性问题的求解精度。微弱物理导数的精度还取决于构建 $\delta b-\delta A\,x$ 时的数值抵消和算子的条件数。

修订后的平板求解器在各向同性与各向异性基底中求解总热源矩和散射源矩。对于光学厚且由散射主导的体素，令 $q$ 表示这些源矩，$R$ 将源矩映射为角源函数，$P$ 将角强度投影为矩。设 $\tau_0=(\alpha+\sigma)\,\Delta s$、$\omega=\sigma/(\alpha+\sigma)$ 及 $b=(B_\nu/3,0)$。把源方程乘以 $\tau_0/\omega$ 可得通量平衡

$$
\left[\frac{\alpha\,\Delta s}{\omega}I + \tau_0(I-PR)\right]q
+ P\left[|\mu|(1-e^{-\tau_0/|\mu|})(Rq-I_{\rm enter})\right]
= \frac{\alpha\,\Delta s}{\omega}\,b .
$$

逃逸项以解析方式使用乘积 $\tau_0\beta$，其中 $\beta=(1-e^{-\tau_0/|\mu|})/(\tau_0/|\mu|)$。因此，当透射趋近于零时，主导通量项保持有限。在光学薄的体素中，使用发射系数与路径长度的乘积即可给出精确的真空极限，同时避开除以消光系数或散射系数。数值分支改变的是变量和方程缩放。切换点两边的解和导数均描述同一传输方程。现在报告的残差对应所选缩放下的源方程。

采用高斯–勒让德求积时，$I-PR$ 的各向同性分量近似为零。补偿求和和融合乘加保留所给浮点角度节点的求积缺陷。该缺陷影响固定审计案例中的极弱响应，因此也计入独立的 Decimal 高精度参考。

空间和角度加密是独立的物理精度检查。[精度验证与参考报告](../benchmarks/results/scattering-validation.zh-CN.md)

## 笛卡尔体素的局域散射俘获

笛卡尔 Rayleigh 和取向偶极求解器用单位算子减去散射响应来构造矩算子。光学厚且接近纯散射的体素可能在这一步就丢失物理逃逸项。求解器沿每条体素中心光线单独计算局域逃逸或吸收比例 $\ell=e^{-\tau}+\frac{\alpha}{\alpha+\sigma}(1-e^{-\tau})$。在 Rayleigh 模型中，$\tau$ 为光线穿过目标体素部分的光深。取向偶极模型用最小吸收本征值和最大散射本征值给出 $\ell$ 的下界。

检查将各方向的比例按角度求积投影到世界坐标的相干矩基底，并计入角度归一化缺陷。投影后局域损失矩阵的最小本征值须至少为当前浮点类型的 $\sqrt{\epsilon}$，为局域相减误差保留约一半有效位。该判据不参与微分。检查失败时残差为无穷大，相干矩、相机结果和相应导数均无效。可通过细化空间体素减少局域散射俘获。局域判据与方程残差、全局空间和角度精度检查共同使用。

表格 Mueller 求解器在任一体素**所有**采样方向均满足 $1-u_a<\sqrt{\epsilon}$ 时拒绝求解。单独检查同方向散射对角元会漏掉被俘获的角平均强度。该判据只能识别这类局域风险，无法保证任意相矩阵的整体条件数良好。

在单个纯散射体素和各向同性照明下，任意光深的解析稳态强度均等于外场强度。回归检查了逃逸或吸收可分辨时的正向、JVP 和 VJP，并确认在中心至边界光深为 36、无法分辨逃逸项时，三种笛卡尔求解器均显式报告失败。[解析平衡回归](../tests/test_thick_scattering.py)

## 填充式笛卡尔路径存储

在均匀 $N^3$ 网格上，对 $A$ 个方向，每条通过体素中心的特征线最多穿过 $3N-2$ 个体素。使用 32 位体素索引和 FP64 路径长度时，所存储的索引和长度数组最多需要

$$
12\,A\,N^3(3N-2)\quad\mathrm{bytes}
$$

几何存储为 $O(AN^4)$，另需计入物质场聚集、Krylov 向量、编译中间量和反向模式缓冲区。填充数组的实际长度由存储的最大穿越次数决定，可小于上界。

| 网格边长 | 方向数 | 索引和长度的内存上界 |
| --- | --- | --- |
| 16 | 128 | 0.289 GB |
| 32 | 128 | 4.73 GB |
| 64 | 128 | 76.5 GB |
| 128 | 128 | 1.23 TB |

表中只计显式几何数组。实际设备内存需独立测量。

## 斜向扫描

在均匀、开放边界的笛卡尔网格中，FP64 工作流可用 `illumination.volume_geometry = "sweep"` 计算 Rayleigh 或表格化 Mueller 散射。底层 Python 接口设置 `oblique_sweep=True`，给出 `cell_size_m`，省略显式 `paths`。[教程](tutorials/tabulated-mueller.zh-CN.md#4-refine-the-angles-and-compare-a-physical-model)固定相机，改变求解漫射场的传播方向。单独改变相机视角不会改变漫射场的角度求积。

对于同一光子传播方向，经过各体素中心的射线都可由同一组体素偏移平移得到，较短的光线在首次出界处截止。[扫描算法](../jaxpolrt/streamed_cartesian.py)按从远边界到目标的顺序处理各段。在第 $k$ 步，场的索引为当前线段所在体素 $p$。设 $d_k$ 是指向上游相邻体素的整数偏移，则每个分量按下式更新

$$
R_k(p)=e^{-\tau_k(p)}R_{k+1}(p+d_k)
       +s_k(p)\,\phi(\tau_k(p))\,j(p),\qquad
\phi(t)=\frac{1-e^{-t}}{t},\quad \phi(0)=1 .
$$

其中 $s_k$ 为实际弦长，$\tau_k=\chi(p)s_k$，$j$ 为局域发射系数。光线出界时上游项取零，包括同时穿越棱或角的情况，数组平移不会从对面边界引入辐射。每条光线在目标点加上各自的入射 Stokes 向量乘以总透射率。整个过程无需空间插值。沿坐标轴时，在均匀半格上做一次仿射传输可到达体素中心，再做一次相同变换即可到达出口。

设体素总数为 $C$，$L=n_x+n_y+n_z-2$，方向数为 $A$。单方向扫描携带一份全网格的传播状态，存在入射边界时再携带一份累计光深。求导时每 $\lceil\sqrt L\rceil$ 段保存一次块入口状态，每次只重建一个块的内部状态，因此当前方向的扫描历史存储量按 $O(C\sqrt L)$ 增长。射线模板占 $O(AL)$。以上计数另需加上物理场、角度源项、线性求解器、编译器临时数组与相机。

Mueller 扫描将全部方向的相矩阵与当前场做一次矩阵乘法，可能额外占用 $4AC$ 个源项数值。求解场仍保留每个方向的四个 Stokes 分量。内存紧张时建议用 `"streamed"` 对射线分块，逐方向生成源项。两种设置都对恒星路径分块。默认 `"auto"` 的选择逻辑保持不变。取向颗粒求解器采用独立的方向相关消光算子。

[网格遍历，Amanatides 与 Woo 1987](https://doi.org/10.2312/egtp.19871000) · [传输约定](references/scattering.zh-CN.md) · [JAX 检查点](https://docs.jax.dev/en/latest/gradient-checkpointing.html) · [配对实测](../benchmarks/extreme_sweeps.zh-CN.md)

## 取向颗粒求解器的流式路径

电偶极模型将漫散射归约为每个体素九个实相干分量。斜方向共用在设备上构造的一条体素中心特征线模板，每个目标块对模板作平移并在精确的出界点截断。轴向辐射沿各列传播一次。恒星路径仍按单个源和单个目标块流式生成。对于含 $B$ 个体素的块，光线索引及其长度使用 $O(BL)$ 存储，其中 $L\leq n_x+n_y+n_z-2$。物质场、矩和 Krylov 数组的存储随体素总数缩放。可选的空间边界模板存储 $O(A n_x n_y n_z)$ 个索引和权重。相机路径逐孔径预构建。[传输方程](aligned_dipole.zh-CN.md) · [有限光深扩展性测试](../benchmarks/milestones.zh-CN.md#m21b-validation-and-scaling)

JVP 和 VJP 隐式求解线性化方程。使用检查点的块扫掠和分段扫掠可以在自动微分需要时重建局部中间量。场和路径数据、编译器临时缓冲区以及进程 RSS 衡量不同的内存占用。

## 更低内存的实验

一种精确传输方法可以逐方向、逐目标体素块计算路径。使用后立即丢弃该批路径，再处理下一块。常驻路径存储随目标块大小和最大路径长度的乘积变化。该方法保留原有分段常量特征线，且省去同时存储所有路径。完整的实际求解器还须高效求解转置系统，并在自动微分中控制块中间量的存储。

开放盒上的瑞利和 Mueller 体积求解也可平移每个方向的模板，按射线块计算传播及其转置。沿坐标轴时只沿每列递推一次，逐个体素中心计算辐射。显式路径支持原有自定义几何。Mueller 仍保存每方向的全网格 Stokes 场，Krylov 工作内存随重启长度增长。分别测量主机 RSS、编译器临时缓冲区和 CUDA 分配器实际峰值。 [运行时内存的测量](../benchmarks/extreme.zh-CN.md) · [几何分块对照](../benchmarks/results/scattering-validation.zh-CN.md#几何分块对照)

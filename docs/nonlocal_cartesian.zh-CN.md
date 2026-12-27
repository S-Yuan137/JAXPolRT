# 笛卡尔网格非 LTE 分子激发技术参考

[English](nonlocal_cartesian.md) · 简体中文

M20 在规则笛卡尔网格上求解稳态多能级分子布居。每个体素沿球面采样方向发射和吸收谱线辐射。到达其他体素的辐射进入其速率方程，因此收敛后的布居场也依赖于相机视线之外的材料和速度。共享相机使用这些布居，以 `nonlocal` 模式生成标量谱线，或以 `zeeman_nonlocal` 模式生成含重叠跃迁的 Zeeman IQUV 光谱。教程提供完整场景、运行命令和结果检查示例。[三维非 LTE 教程](tutorials/nonlocal-3d.zh-CN.md) · [非局域 OH 和 Zeeman 光谱](tutorials/oh-nonlocal.zh-CN.md) · [速率方程与碰撞数据](references/excitation.zh-CN.md)

## 模型假设

- 规则笛卡尔体素内的材料分段常数。每条谱线跃迁使用独立的传输窗口。线型采用高斯分布，并在局部气体静止系中采用完全频率重分布。
- 激发计算使用每条跃迁的标量辐射和未分裂线型。`zeeman_nonlocal` 相机把求得的母能级布居传递给 Zeeman 分量模型，并对磁子能级采用统计布居。此闭合的适用范围为可由标量辐射描述的激发过程。磁子能级取向，以及 Zeeman 分裂或谱线重叠对激发的反馈，超出该范围。
- 开放边界处所有入射射线使用相同的给定黑体温度，每个窗口的光子占据数在跃迁静止频率处求值。激发模型考虑气体谱线辐射。若相机在谱线窗口中包含尘埃模型，其系数使用已收敛的气体布居与给定尘埃参数。
- 求解器假设速率稳态、含分子的体素在谱线中心有非负消光系数，且超出该被动模型的脉泽饱和另需处理。物理或数值检查失败时，相应解标记为无效。

## 坐标、单位和射线几何

数组按世界坐标 `(x, y, z)` 排列。预计算路径中的展平体素索引使用 C 顺序，`z` 变化最快。位置、速度和角度方向应采用相同世界参考系。射线追踪器的位置以网格最低坐标角为原点，在底层几何构建器中这个原点是 `(0, 0, 0)`。

对于静止频率为 $\nu_0$ 的一条跃迁，激发使用有符号的频率偏移速度坐标

$$
u = c\,\frac{\nu-\nu_0}{\nu_0}.
$$

`directions` 的每一行都是单位光子传播向量 $\hat{\boldsymbol n}$，从来光侧边界指向目标体素。在这条射线上，速度为 $\boldsymbol v$ 的体素的线型中心为 $u=\hat{\boldsymbol n}\cdot\boldsymbol v$。正 $u$ 对应较高频率。公共相机接口以从观测者指向云内的视线定义深度与正的退行方向。给定相机射线的光子方向与视线相反，因此退行气体的 $u$ 为负。相机配置的速度网格与激发角度网格分别设置。[观测者与 Stokes 约定](forward.zh-CN.md#observer-convention)

`cell_center_ray_paths(shape, cell_size, directions)` 从每个体素中心逆光追踪到来光侧边界，提供由近及远的路径。返回数组 `cell_index` 和 `length` 的形状均为 `(angle, nx*ny*nz, segment)`。长度以 m 为单位，零长度填充不贡献光学深度和发射。首段从目标体素中心到来光侧体素面，长度为中央弦长的一半，因为射线经过长方体体素的中心。

默认情况下，对每个目标和方向，求解器先从边界穿过远端线段传播辐射，直至目标体素中央弦的入口。随后在系数恒定的传输方程下，**精确积分整条中央弦上的平均强度**。每个体素、每个方向使用一条穿过中心的特征线。完整体积平均还需对平行射线的横向位置积分。对一般三维场，两种平均的差异属于空间离散误差。在横向足够宽的平行平面层中，如果所有采样射线只穿过 $z$ 向边界，中央弦和一维平行平面求解器覆盖相同的层内线段。比较两种离散时应使用一致的方向和谱求积。

### 可选体积求积

2–6 阶在入射面与出射面配对的区域上用正权 Gauss–Legendre 求积采样平行弦。体积权重按投影面积乘弦长分配，每个方向的总立体角保持不变。同一方向的弦使用相同的光子传播方向计算多普勒频移和投影方差 $n^T\Sigma n$。该选项仅改变标量激发求积，相机射线、孔径、边界温度和分片常数气体场保持不变。提高阶数无法恢复未分辨结构。空间、角度、弦阶数和谱采样需分别检验。

底层求解时，在 JIT 外的主机上构建几何，三个返回值一起传入，求解时省略 `cell_size_m`。网格、方向、权重、阶数或布局改变后需重建。

```python
from jaxpolrt import prepare_chord_quadrature, solve_nonlocal_cartesian

rays, weights, paths = prepare_chord_quadrature(
    shape, cell_size_m, directions, weights_sr, order=2, layout="grouped",
)
solution = solve_nonlocal_cartesian(
    **material_and_spectrum, directions=rays, angle_weights=weights, paths=paths,
)
```

阶数 $q$ 下每方向至多有 $7q^2$ 条弦。紧凑格式每弦只存一条上游序列，长度至多 $n_x+n_y+n_z$ 段，无需逐目标复制。分组格式按最大弦数补零权重。每个目标与弦的组合占用 `ray_batch_size` 的一个名额，每块至多并排计算四条弦。该上限不约束主机模板、全网格线型或求导工作区内存。建议先用二阶和少量方向。[几何验证](../benchmarks/cats_co_oblique.zh-CN.md)

## 线型与频率覆盖

多普勒标准差 $\sigma_{\hat n}$ 的单位为 m/s。基准线宽由热展宽和微湍流展宽确定。若提供三个对角速度方差 $s_j^2$，其沿射线的贡献为

$$
\sigma_{\hat n}^2 = \sigma_{\rm base}^2 + \sum_j \hat n_j^2 s_j^2.
$$

谱线线型写成有符号的频率偏移速度的函数。

$$
\phi_{\hat n}(u)=
\frac{\exp[-(u-\hat{\boldsymbol n}\cdot\boldsymbol v)^2/(2\sigma_{\hat n}^2)]}
     {\sqrt{2\pi}\,\sigma_{\hat n}}.
$$

对递增的激发网格 `channel_velocity_m_s`，求解器在 $u$ 上使用梯形求积。每个体素、每个方向的独立线型给出原始面积 $q=\sum_k \phi_{\hat n}(u_k)\,\Delta u_k$。用线型加权光子占据数时除以 $q$，而正式传输系数仍用每个通道中心处的连续高斯线型。进行角平均之前，角度权重除以其总和。

输出方向和目标体素上的最小、最大原始线型面积。若 `minimum_profile_coverage = p`，则允许区间为以 1 为中心的 $[p,\,2-p]$。面积偏小可能源于线翼截断或窄线欠分辨。窄线采样过少时，面积也可能大于 1。即使离散速率平衡已经收敛，线型面积检查失败也会使物理输出无效。

可以先让网格两端超出所有 $\hat{\boldsymbol n}\cdot\boldsymbol v$ 极值若干个多普勒宽度，并在最窄线型的一个标准差内布置多个采样点。检查线型面积接近 1，再分别扩大覆盖范围和提高采样精度。积分谱线观测量及其梯度应在研究所需精度内稳定。

## 辐射和统计平衡

记目标体素下、上能级的分数为 $f_l$ 和 $f_u$，统计权重比为 $r=g_u/g_l$，并令 $\Delta=r f_l-f_u$。受激发射通过 $\Delta$ 降低净光学深度。谱线传输变量为光子占据数 $n_\nu$，按跃迁静止频率换算 $I_\nu = 2h\nu_0^3 n_\nu/c^2$。在系数恒定的体素中，传输方程与线段光学深度为

$$
\frac{d n_\nu}{ds}
 = a\,\phi_{\hat n}(u)\,[f_u-\Delta n_\nu],
\qquad
a = \frac{A_{ul}}{8\pi}\left(\frac{c}{\nu_0}\right)^3 n_{\rm mol},
\qquad \tau=a\,\phi_{\hat n}(u)\,\Delta\,\ell .
$$

其中 $n_{\rm mol}$ 是分子数密度，单位 m$^{-3}$。$\ell$ 是线段长度，单位 m。用占据数单位定义积分自发发射项 $Q=a\,\phi_{\hat n}(u)\,f_u\,\ell$。若入射占据数为 $n_{\rm in}$，出射占据数与线段平均占据数为

$$
\begin{aligned}
n_{\rm out} &= e^{-\tau} n_{\rm in}+\beta(\tau)Q, \\
n_{\rm mean} &= \beta(\tau)n_{\rm in}+\gamma(\tau)Q, \\
\beta(\tau)&=\frac{1-e^{-\tau}}{\tau},
\qquad
\gamma(\tau)=\frac{1-\beta(\tau)}{\tau}.
\end{aligned}
$$

零光学深度的稳定极限为 $\beta=1$ 与 $\gamma=1/2$。发射和消光独立进入方程，因此透明线段仍可发射。边界输入为 $[\exp(h\nu_0/k_B T_{\rm bg})-1]^{-1}$，零温时采用其物理极限。

在上游传播中，求解器显式计算 $T=\exp(-\tau)$。即使 $1-T$ 舍入为 1，也能保留微弱的透射信号及其导数 $dT/d\tau=-T$。在 $0\leq\tau<1/4$ 时用 $\sum_{k=0}^{p}(-\tau)^k/(k+1)!$ 计算 $\beta$，FP64 取 $p=12$，FP32 取 $p=6$。忽略浮点舍入时，首个舍弃项给出的绝对截断误差上界分别为 $1.8\times10^{-19}$ 和 $1.6\times10^{-9}$。更大的光深用 $(1-T)/\tau$ 复用透射率。目标弦段仍联合计算 $\beta,\gamma$ 以求平均光子占据数。[形式解](references/README.zh-CN.md) · [实现](../jaxpolrt/nonlocal_transport.py)

$n_{\rm mean}$ 的高斯线型与角度平均为 $\bar n$。给定 $\bar n$ 时，向下、向上的辐射速率分别为 $A_{ul}(1+\bar n)$ 和 $A_{ul}r\,\bar n$。速率方程中的净下行贡献是 $A_{ul}(f_u-\Delta\bar n)$。对每条射线，局部线段满足 $\Delta\gamma Q=f_u(1-\beta)$。代入后，可用以下等价表达式描述同一辐射平衡。

$$
A_{ul}\left[f_u\,\langle\beta\rangle-\Delta\,\langle\beta\,n_{\rm in}\rangle\right],
$$

尖括号表示角度与线型平均。更新布居时，求解器使用 Lambda 算符的这一局部贡献。来自其他体素的入射辐射取自上一次迭代，同一体素的自发项由解析线段因子处理。收敛后，物理速率平衡按包含同一体素发射在内的完整占据数计算。

向下碰撞速率按每个分子给出，单位 s$^{-1}$。求解器按细致平衡重建向上速率 $C_{lu}=C_{ul}r\,\exp[-(E_u-E_l)/(k_B T_{\rm gas})]$。谱表工作流使用保留的 LAMDA 表项，并根据相对 H$_2$ 的丰度得到碰撞伙伴数密度。相机的 `transitions` 选择观测跃迁，保留能级之间的所有辐射跃迁都进入布居计算。

## 收敛与微分

每次全局迭代用当前布居分数计算传输，再求解归一化的局部速率矩阵。逐体素输出的诊断量为最大能级速率不平衡量除以正布居速率的总周转量，并对零周转量设置数值下限。全局验收同时要求迭代间的最大相对变化不超过 `tolerance`，每个体素的物理平衡残差和分数归一化残差不超过 `5 * tolerance`。同时检查布居分数与占据数非负、含分子的体素满足被动消光、输入有效且谱覆盖充分。试探迭代中把负消光裁剪至被动极限。在净消光为零时，传输使用被动侧的导数，最终验收仍使用原来的带符号布居差。若检查失败，求解器保留标量诊断与平衡误差，将全部布居分数和占据数数组置为 NaN。CLI 会在写入归档前报告非局域激发失败。

JVP 和 VJP 对收敛的速率方程 $F(f,\theta)=0$ 求导。JVP 求解 $F_f\,\dot f=-F_\theta\,\dot\theta$，反向计算求解转置方程。矩阵自由的 GMRES 检查原线性方程的相对残差，经由独立于非线性求解的验收。于是原值即使有效，切向或转置求解达到迭代上限时导数仍可能无效。求导时几何、角度和频率采样数量以及真空拓扑保持固定。分子数密度和向下碰撞速率均为零的体素视为空体素，约定布居分数为零，并沿零消光路径传输辐射。在这样的体素中加入会碰撞并发射谱线的分子介质时，跨越真空的导数需要单独做极限计算。

定量检验收敛及导数时使用 FP64。应用中应分别检验角度、频率、空间和迭代收敛。在解读 JVP 或 VJP 对照之前，先匹配正演观测量及其离散设置。离散平衡方程的精确解对应所选采样分辨率下的给定模型。

### 隐式求解中的局部速率矩阵

转动能级间的强耦合可能让 GMRES 反复计算开销较大的辐射传输。三维笛卡尔求解器自动构造分块对角右预条件矩阵 $P$，每个体素对应一个归一化速率矩阵。各块采用输入的碰撞速率、自发发射和黑体背景。在这一步辅助计算中，逃逸因子取一，光子占据数取背景值。空体素使用单位阵。收敛布居、两个导数算子以及残差检验均保留完整的空间和频率耦合。

记 $J=F_f$。切向计算先解 $J P^{-1} y=b$，再返回 $P^{-1}y$。伴随计算先解 $J^T P^{-T} z=g$，再返回 $P^{-T}z$。两者共用同一组带主元选取的 LU 分解，分别按原矩阵和转置矩阵求解。若某块的分解含非有限值，或归一化系统中任一主元的绝对值不超过 $\sqrt{\epsilon}$，该块退回单位阵。这个判断仅保护数值求解。密度、温度等物理量对速率的影响仍通过 $F$ 求导。预条件矩阵在精确解中相消，因此求导时固定。以单位右端项尺度检查原方程的相对残差后，若恢复物理尺度时出现非有限分量，整个导数向量将标为无效。

Python、TOML 和 CLI 均自动启用该方法。对 $N$ 个体素、$L$ 个能级，保存矩阵分解需要额外的 $O(N L^2)$ 存储，可减少 JVP 或 VJP 中反复计算全网格辐射传输的次数。仅做正演时无需分解。实际收益取决于速率的尺度差异与辐射耦合程度。[速率模型与 GMRES 参考文献](references/excitation.zh-CN.md) · [三能级和六能级 CO 独立检验](../benchmarks/results/extreme_multiline_report.json) · [转置与溢出回归测试](../tests/test_population_integrity.py)

[独立 SciPy 基准](../benchmarks/nonlocal_cartesian.py)在 $2\times2\times3$ 云块上求解完整的速率方程。`--levels 6 --streamed` 使用同一套布居计算五条 CO 谱线。其中四条的峰值光深大于一，第五条约为 0.27。逐条相对于各自参考峰值，光谱与方向导数的最大误差分别不超过 $7.59\times10^{-11}$ 和 $3.44\times10^{-9}$。另一体素的布居投影伴随结果相对误差不超过 $6.05\times10^{-10}$。两端采用相同的离散角度和谱道网格。

对微弱响应，请单独细化 `linear_tolerance`，保持非线性容差不变。右预条件会改变 GMRES 的中间迭代结果，与旧近似解的差别可能超过残差目标，尤其当观测量取决于病态模态时。应在两次计算中同时收紧线性容差，比较同一物理量的变化。[残差与梯度对照](../benchmarks/results/extreme_multiline_report.json)

### 隐式微分的内存控制

三维谱线模型可在 `[lines.co.nonlocal_excitation]` 下写入 `krylov_restart = 16`，或使用 `--set lines.co.nonlocal_excitation.krylov_restart=16`。将 `co` 替换为实际谱线名。Python 调用 `solve_nonlocal_cartesian` 时也可传入静态正整数 `krylov_restart=16`。省略时沿用 JAX 增量 GMRES，每个重启周期至多 32 步。

指定该值会启用与散射共用的[按行存储基向量的 GMRES](../jaxpolrt/_krylov.py)。每周期至多 $m$ 步，保存至多 $m$ 行基向量和下一个方向。投影使用两遍经典 Gram–Schmidt 正交化，周期内用 Givens 旋转估计残差，切向与伴随求解均在更新后核验原方程残差。减小 $m$ 可降低 $O(mNL)$ 的基向量开销，也可能增加辐射传播次数，甚至耗尽重启周期。预条件和传输仍需内存。若导数非有限，应检查收敛性，增大基向量数或周期预算后复核同一观测量。此选项不改变单独正演的迭代。见 [M23 实测](../benchmarks/cats_co_depth.zh-CN.md)。

## 底层 Python API

用 `cell_size_m` 指定固定的开放笛卡尔几何，求解器在设备上逐块生成路径。自定义射线路径也可以通过 `paths=RayPaths(...)` 传入。TOML 工作流自动采用分块路径。正向和反向计算通过 JAX 数组传入材料属性、系数和辐射场。

斜向传输采用多批次流式路径，且每批包含多个目标时，求解器按目标到上游盒边界的距离分组。长度相近的射线大致同时结束，整批都为空的尾部步骤可以跳过。角度累加前恢复体素顺序。每个方向的排列需要额外的 $O(N)$ 存储，$N$ 为体素数。射线内的传播顺序、弦长和求积规则保持不变。反向传播通过保存的入射状态重算局部衰减。[规模测试与独立核验](../benchmarks/extreme.zh-CN.md#三维-co-流式传输)

若路径由求解器生成，且固定的主机 NumPy 方向数组只包含带符号的坐标轴单位向量，每个方向、每组谱道只需沿每列传播一次，并在各层计算相同的整格平均光子占据数。此时 `ray_batch_size` 限制一块中的列数。一般角度规则和动态方向数组仍按目标射线分块。角度规则应根据激发和相机结果的收敛选择。六个坐标轴方向适合核对传输，分子云可能需要更密的角度采样。

```python
import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import solve_nonlocal_cartesian

jax.config.update("jax_enable_x64", True)
shape = (2, 2, 2)
directions = np.concatenate((np.eye(3), -np.eye(3)))
angle_weights = np.full(6, 4 * np.pi / 6)


def populations(molecule_density_m3):
    return solve_nonlocal_cartesian(
        level_energies_k=jnp.array([0.0, 5.5319]),
        level_weights=jnp.array([1.0, 3.0]),
        upper_level=jnp.array([1]),
        lower_level=jnp.array([0]),
        frequency_hz=jnp.array([115.271202e9]),
        einstein_a_s=jnp.array([7.203e-8]),
        collision_down_s=jnp.array([[0.0, 0.0], [2e-7, 0.0]]),
        molecule_density_m3=molecule_density_m3,
        sigma_velocity_m_s=120.0,
        temperature_k=14.0,
        channel_velocity_m_s=jnp.linspace(-1200, 1200, 81),
        directions=directions,
        angle_weights=angle_weights,
        cell_size_m=1e14,
    )


density = jnp.full(shape, 2e5)
solution = jax.jit(populations)(density)
if not bool(solution.converged):
    raise RuntimeError("non-local populations did not meet the acceptance checks")
print(solution.fractions.shape)
```

这个两能级示例用给定速率和粗六轴规则演示 API。实际应用应选用有物理依据的碰撞谱表和达到收敛的角度规则。在底层求解器中，`level_energies_k` 是以 K 表示的 $E/k_B$，而 `upper_level` 和 `lower_level` 是从 0 起算的数组索引。TOML 中的谱表编号从 1 起算。`collision_down_s` 的末两轴为能级 `(from, to)`，只需给定非对角的向下速率。`molecule_density_m3` 提供三维网格，其他材料字段可广播到这个网格。一般流场在 `velocity_m_s` 中提供世界 XYZ 分量。标量表示均匀的世界 $+z$ 速度分量。`velocity_variance_m2_s2` 可选，接收对角方差的 XYZ 向量。标量方差对各方向的贡献相同。`background_temperature_k` 是非负标量，默认为 2.725 K。

也可以改传世界 XYZ 坐标系下形状为 `(..., 3, 3)` 的 `velocity_covariance_m2_s2=Sigma`（m²/s²），此时省略对角方差参数。矩阵须有限、对称、半正定且对角元非负。每个单位光子方向 n 的 nᵀΣn 只加到 `sigma_velocity_m_s**2` 一次。主机输入在输运前检查，跟踪执行时无效值会使求解失效。对称性和特征值检查允许每个矩阵最大绝对元素乘以 32 倍机器精度的舍入误差。求导时在正定内部同步改变对称元素，或用 L Lᵀ 参数化。投影方差为零时位于边界。

| 结果 | 形状和用途 |
| --- | --- |
| `fractions` | `(nx, ny, nz, level)`。含分子体素中归一化的布居分数。乘以分子数密度后用于计算相机系数。 |
| `mean_photon_occupation` | `(nx, ny, nz, transition)`。按辐射跃迁数组顺序排列，经角度和线型平均得到的无量纲光子占据数。 |
| `iterations` | 全局非线性布居更新次数，标量。 |
| `relative_balance_error` | `(nx, ny, nz)`。各体素的物理速率残差。 |
| `converged` | 覆盖整个场景的收敛标志，标量。 |
| `minimum_profile_coverage`、`maximum_profile_coverage` | 归一化前原始线型面积的极值，均为标量。 |

对于命名谱线组，`prepare_nonlocal_geometry(config, fields)` 准备 `render_forward(..., nonlocal_geometry=geometry)` 所用的路径状态。通过现有辅助函数准备谱表和斜视相机。共享的 `run_forward` 与 CLI 会自动完成这些准备步骤。[配置与输出教程](tutorials/nonlocal-3d.zh-CN.md)

## 配置项

当 `mode = "nonlocal"` 或 `mode = "zeeman_nonlocal"` 时，需要 `[lines.<name>.nonlocal_excitation]` 表。把激发设置放在该表中，把相机的退行速度为正的通道设置放在谱线表或观测表中。`background_temperature_k` 和 `collider_fractions` 属于谱线表，该表还接受 `levels` 指定保留谱表最前面的若干能级。非局域计算使用体素之间真实的几何路径长度。

| `nonlocal_excitation` 中的键 | 默认值 | 含义 |
| --- | --- | --- |
| `velocity_min_m_s`、`velocity_max_m_s` | 必填 | 激发网格两个端点，以有符号的频移速度表示。 |
| `channels` | 必填 | 等间距的激发采样数，含两个端点，至少为 2。底层 Python API 也接受非均匀网格。 |
| `polar_order`、`azimuth_count` | `4`、`8` | 球面上的 Gauss–Legendre 方向余弦节点数和均匀方位角数。 |
| `directions`、`weights_sr` | 自动生成规则 | 可选的一对数组，含单位 XYZ 方向与严格为正、总和为 $4\pi$ 的立体角权重。两者一起提供时覆盖自动生成规则。 |
| `ray_batch_size` | `64` | 一次谱传输块中的目标射线数上限。 |
| `chord_order` | `1` | 整数 1–6。1 沿中央弦分块传输，更高阶在每个目标体素内对横向位置求积。 |
| `chord_layout` | `"compact"` | 默认把弦展开到角度轴。阶数 ≥ 2 时可选 `"grouped"`，同方向的弦共享线型。 |
| `spectral_batch_size` | `64` | 一次线型与传输块使用的最多激发通道数。保留完整求积网格和积分权重。 |
| `minimum_profile_coverage` | `0.995` | 线型面积允许区间的下端点。上端点为 `2 - minimum_profile_coverage`。 |
| `max_iterations` | `500` | 全局布居迭代次数上限。 |
| `tolerance` | FP64 为 `2e-10`，FP32 为 `2e-5` | 布居更新的相对收敛目标。 |
| `linear_tolerance` | `tolerance` | 隐式切向方程和转置方程求解的相对残差目标。 |
| `linear_max_iterations` | `16` | GMRES 重启周期数上限。 |
| `krylov_restart` | 省略 | 按行存储的 GMRES 每周期步数上限，取正整数。 |

如 `--set lines.co.nonlocal_excitation.channels=161` 这样的命令行覆盖项只改变布居求解器。要改变观测通道，则在对应的谱线表或观测表中另设 `line_channels`。做局部对照时，把谱线 `mode` 设为 `"escape_probability"`，通过 `--set lines.co.nonlocal_excitation=false` 清除非局域表，并提供 `escape_length_m`。[完整 TOML 示例](tutorials/nonlocal-3d.zh-CN.md)

## 工作内存与规模扩展

设 $N$ 为体素数、$A$ 为方向数、$L$ 为每条路径填充后的线段数、$C$ 为激发通道数、$T$ 为辐射跃迁数、$B$ 为每块射线数。每个开放方向的体素中心射线共用一条最长路径的几何模板。求解器存储 $O(AL)$ 个模板元素，将其平移到一个含 $B$ 个体素的块，并按目标体素的实际出界点截断，工作路径存储量为 $O(BL)$。显式 `paths` 仍需 $O(ANL)$ 存储。辐射扫描每次处理一个方向和一条跃迁，若每谱块有 $S$ 个通道，每段辐射状态规模为 $BS$，每方向一次线型规模为 $NS$。各谱块按原积分权重合并后统一归一化。布居、占据数和碰撞速率矩阵仍按全网格保存。

一次传输的开销约为 $O(TANLC)$，再加上各体素独立的稠密速率方程求解。隐式切向和伴随求解会反复应用线性化的辐射和速率算符，开销取决于条件数与线性容差。反向计算借助检查点重算传输中间量，避免保存每次非线性迭代。放大网格或增加角度时，应衡量静态路径存储、编译与实际峰值内存。对更大的云体，应在与独立参考相同的角度和频率精度下量化性能。[教程与收敛工作流](tutorials/nonlocal-3d.zh-CN.md)

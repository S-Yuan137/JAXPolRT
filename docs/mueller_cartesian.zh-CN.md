# 笛卡尔网格的 Mueller 表散射参考

[English](mueller_cartesian.md) · 简体中文

求解器在笛卡尔云体中传播 Stokes IQUV，用户提供尘埃吸收、散射、温度和相矩阵。相矩阵表可描述随机取向、镜像对称的颗粒集合，其响应随散射角和频率变化。可选的 `[illumination]` 模式与解析 Rayleigh 模式共用数据文件、光源、相机和归档格式。[可运行教程](tutorials/tabulated-mueller.zh-CN.md) · [照明工作流](forward.zh-CN.md#illumination-from-toml-and-model-files) · [相矩阵文献](references/scattering.zh-CN.md)

<a id="optical-coefficients-and-phase-file"></a>

## 光学系数与相矩阵文件

在 `[illumination]` 中选择 `phase_function = "mueller"`，并通过相对于场景 TOML 的路径指定 `optical_model`。默认的 `phase_function = "rayleigh"` 选择解析 Rayleigh 求解器。Mueller 散射光学模型使用 NumPy `.npz` 归档，内含以下数组。

| 数组 | 形状 | 含义 |
| --- | --- | --- |
| `frequency_hz` | `(n_frequency,)` | 正值、严格递增的表格频率，单位 Hz。必须覆盖请求的辐照频段。 |
| `kappa_abs_m2_kg` | `(n_frequency,)` | 非负的质量**吸收**不透明度。 |
| `kappa_sca_m2_kg` | `(n_frequency,)` | 非负的总质量**散射**不透明度。角度依赖单独给出。 |
| `scattering_cosine` | `(n_mu,)` | 严格递增的 $\mu=\hat{k}_{\rm in}\cdot\hat{k}_{\rm out}$，须包含 $-1$ 和 $+1$ 两个端点。所有频段共用此网格。 |
| `mueller_matrix` | `(n_frequency, n_mu, 4, 4)` | 有符号、实值、无量纲的相矩阵。行对应出射 IQUV，列对应入射 IQUV，二者均使用下文的散射平面基底。 |

两个不透明度均采用输入密度的质量基准。传输方程中的系数为 $\alpha_\nu=\rho\kappa_{\rm abs}$ 和 $\sigma_\nu=\rho\kappa_{\rm sca}$，单位均为 m$^{-1}$。消光为标量和 $\chi_\nu=\alpha_\nu+\sigma_\nu$。热发射率在 Stokes I 上为 $\alpha_\nu B_\nu(T)$。通过已有辐照设置或数组输入提供尘埃温度。颗粒成分、尺寸分布以及它们对光学表的影响由用户提供的模型决定。

相矩阵采用这样的归一化，使微分散射算子为每球面度 $\sigma_\nu P_\nu/(4\pi)$。对于单束无偏振入射光，其总散射功率满足

$$
\frac{1}{4\pi}\int_{4\pi}P_{11}\,\mathrm d\Omega_{\rm out}
=\frac12\int_{-1}^{1}P_{11}(\mu)\,\mathrm d\mu=1.
$$

若表格来自微分散射截面，乘以 $4\pi$ 再除以相应的总散射截面，即可转换为无量纲相矩阵。对于已给出相对角分布的表，在保存前，将每个频段的**所有矩阵元素**除以梯形积分 $\frac12\sum_i (\mu_{i+1}-\mu_i)(P_{11,i}+P_{11,i+1})/2$。此操作只调整相矩阵的归一化，总质量散射不透明度仍由独立数组指定。对于表中的 Rayleigh 多项式，求解器采用分段线性插值，所得归一化可与解析归一化略有差别。

主机端函数 `validate_mueller_table` 以 $10^{-6}$ 的绝对容差检查每个频段的积分，并保留提供的数值。频率线性插值限定在表格覆盖范围内。角度线性插值对矩阵的所有元素使用相同的夹逼节点。所得插值均为输入矩阵的凸组合，因此在输入舍入误差范围内保持物理可实现性与连续归一化。窄前向峰需要同时在表格采样和独立的角度求积中分辨。若相邻余弦节点在 FP32 中重合，请用 `[run] precision = "float64"`。

原生场景可直接提供 `illumination_scattering_cosine` 和 `illumination_mueller_matrix` 字段。可以提供单张形状为 `(n_mu, 4, 4)` 的表、长度为一的频率轴，或按配置频段顺序逐频段提供。省略 `optical_model` 时，请通过配置或原生不透明度数组提供两种不透明度。对固定的设置调用一次 `prepare_forward_illumination(config, fields)`，然后在后续调用 `render_forward` 时以 `illumination=` 传入。预处理后的余弦网格保持固定。矩阵值、不透明度、温度、恒星光度和边界强度可在这些调用中连续变化。在 JAX 跟踪前验证替换用的矩阵表，或将其参数化为多张已验证矩阵表的凸组合。修改余弦网格或光线几何后需重新预处理。[连续正向参数](forward.zh-CN.md#continuous-forward-parameters)

<a id="supported-matrix-family"></a>

### 支持的矩阵类型

每个角度采样点均使用如下镜像对称结构。式中各符号为矩阵元素。

$$
P(\mu)=\begin{pmatrix}
a & b & 0 & 0\\
b & c & 0 & 0\\
0 & 0 & d & e\\
0 & 0 & -e & f
\end{pmatrix}.
$$

输入验证会逐频率、逐角度检查块结构、$P_{11}\geq0$ 以及散射的物理可实现性。从相干性角度看，由多种 Jones 映射构成的物理混合，其 Cloude 或 Choi 矩阵为半正定。对这一矩阵类型，两个块的最小本征值在忽略正归一化常数时为

$$
\lambda_1=\frac{a+c}{2}-\sqrt{b^2+\left(\frac{d+f}{2}\right)^2+e^2},
\qquad
\lambda_2=\frac{a-c-|d-f|}{2}.
$$

求解器在浮点容差内检查两者非负。块结构、端点和物理可实现性检查均采用相对于各矩阵尺度的 $5\times10^{-7}$ 容差，允许 FP32 光学表的舍入误差。这些检查覆盖已采样的矩阵。需要做分辨率检验，才能评估插值对底层颗粒模型的逼近精度。

精确前向或后向散射时，散射平面无唯一定义。端点需要对任意散射平面给出相同的两天空基底之间的算子。两端均须满足 $b=e=0$。在 $\mu=+1$ 时要求 $c=d$，在 $\mu=-1$ 时要求 $c=-d$。后者源于两个横向基底绕各自光子方向反向旋转。加载时也会检查这些条件。这个仅依赖散射角的模型适用于上述随机取向粒子。方向或偏振相关消光的取向颗粒、一般的独立入射和出射方位角以及频率再分布，均超出其物理范围。[取向电偶极模型](aligned_dipole.zh-CN.md)

<a id="photon-directions-and-stokes-bases"></a>

## 光子方向与 Stokes 基底

入射与出射方向均为世界 XYZ 中沿光子传播方向的单位向量。路径计算从目标出发，沿光子传播方向的反向追溯上游。如果参考天空轴 $\hat{x}$ 垂直于光子向量 $\hat{k}$，则 $\hat{y}=\hat{k}\times\hat{x}$。正 Q 表示沿 $\hat{x}$ 的线偏振，正 U 表示从 $\hat{x}$ 向 $\hat{y}$ 旋转 $45^\circ$ 的线偏振。相干矩阵约定为 $2J_{12}=U-iV$。若光学表采用相反的 V 符号，应同时转换输入与输出轴，其做法是在矩阵两侧乘以 $\operatorname{diag}(1,1,1,-1)$。

相矩阵表的入射和出射基底均采用**垂直于散射平面的正 Q**。两侧的第一轴均为单位化的 $\hat{k}_{\rm in}\times\hat{k}_{\rm out}$，第二轴按各自的光子方向构造。若外部表只有正 Q 平行于散射平面这一处差异，在矩阵两侧分别乘以 $\operatorname{diag}(1,-1,-1,1)$ 即可转换。采用上述块结构时，有符号系数 $e=P_{34}$ 通过 $+e V_{\rm in}$ 对 $U_{\rm out}$ 作贡献，通过 $-e U_{\rm in}$ 对 $V_{\rm out}$ 作贡献。转换外部表格的符号约定时请保留这些符号关系。

当第一天空轴被动地朝第二天空轴旋转 $\psi$ 时，$Q+iU$ 乘以 $e^{-2i\psi}$，I 和 V 不变。设 $R(\psi)$ 为这一 Stokes 旋转，$\psi_{\rm in}$ 与 $\psi_{\rm out}$ 分别是从各自天空基底旋转至散射平面基底的角度。两天空基底之间的离散算子为

$$
P_{\rm sky}(\hat{k}_{\rm out},\hat{k}_{\rm in})
= R(-\psi_{\rm out})\,P(\mu)\,R(\psi_{\rm in}).
$$

`mueller_phase_matrix(incoming_direction, outgoing_direction, scattering_cosine, mueller_matrix, *, incoming_sky_x=None, outgoing_sky_x=None)` 在单频段表上计算此算子。向量的前导轴可以广播，末轴为 XYZ。返回值在广播轴后附加 `(4, 4)`。默认天空参考轴为世界 $+x$ 在垂直于光子方向的平面上的投影，平行时改用世界 $+y$。用户提供的天球参考轴也会投影，因此其横向分量必须非零。当入射和出射方向共线时，代码以横向参考轴选定散射平面轴。端点约束使物理结果与这一选择无关。`mueller_unpolarized_phase` 仅计算直达无偏振星光所需的第一列。[正向相机基底](forward.zh-CN.md#observer-convention)

<a id="discrete-transfer-and-source-bookkeeping"></a>

## 离散传输和源项

设一个体素中沿方向 $i$ 的漫射 Stokes 比强度为 $S_i$。用 $F_s$ 表示点源 $s$ 到达该单元的衰减后单色通量，用 $k_s$ 表示其光子方向。向量 $e_I=(1,0,0,0)^\mathsf{T}$ 选出无偏振状态。单位长度上的分段常数发射与散射源项为

$$
j_i=\alpha B_\nu(T)e_I
  + \frac{\sigma}{4\pi}\sum_j w_j P^{\rm sky}_{ij} S_j
  + \frac{\sigma}{4\pi}\sum_s F_s P^{\rm sky}(k_i,k_s)e_I.
$$

这里，$w_j$ 是正值漫射立体角权重，单位 sr，且总和为 $4\pi$。对直达星光，$F_s$ 已在未分辨的光束上积分，无需再乘漫射场的求积权重。未经散射的路径采用完整消光 $\alpha+\sigma$。点源项提供首次散射的注入，后续散射由漫射场求解处理。若恒星位于相机视场内，配置工作流会单独加入其经衰减的未分辨像。漫射相机图包含散射光、热发射和透射的漫射边界光。无偏振边界照明可以用配置中的各表面地图提供。若给定偏振边界光，请直接向 Python 求解器与渲染器传递 IQUV。

上游路径使用 C 顺序展平的 XYZ 体素索引和由近及远的段长，从体素中心或相机入射点开始。长度为 $\ell$ 的均匀路径段，其光学深度为 $\tau=\chi\ell$。光线按下式传播该段的源项贡献。

$$
S_{\rm exit}=e^{-\tau}S_{\rm entry}
         +j\,\ell\frac{1-e^{-\tau}}{\tau}.
$$

当光学深度趋于零时，乘在 $j\,\ell$ 上的因子趋于一。相机可用衰减差 $\operatorname{expm1}(-\tau_{\rm total})S_{\rm boundary}$ 计算相对于自身未衰减入射 Stokes 矢量的对比度，从而在低光深下保留微弱信号。漫射场求解在各体素中心采样。空间上采用分段常数模型，因此空间加密和角度加密均会影响物理准确性。

用连续谱照明计算局部分子跃迁速率平衡时，总角平均 Stokes I 由加权漫射 Stokes I 和直达贡献 $\sum_s F_s/(4\pi)$ 组成。相机输出在指定观测方向及其天空基底上计算源项。[点源几何与文件工作流](forward.zh-CN.md#illumination-sources)

<a id="angular-conservation-and-solver-residual"></a>

## 角度守恒与求解残差

文件给出的积分决定**连续**散射归一化。另一诊断量衡量两天空基底间的矩阵在离散角度网格上的求积精度。对每个离散入射方向 $j$，计算

$$
a_{j\beta}=\frac{1}{4\pi}\sum_i w_i P^{\rm sky}_{ij,I\beta}
                -\delta_{I\beta},
\qquad
\epsilon_\Omega=\max_{j,\beta}|a_{j\beta}|.
$$

目标出射功率行为 $(1,0,0,0)$。第一分量衡量无偏振光的积分功率，其余分量衡量离散规则造成的虚假偏振依赖。求解器直接使用输入的相矩阵和权重归一化。无量纲 `angular_conservation_error` 只衡量漫射场的角度求积。归档中会逐频率存为 `illumination_angular_conservation_error`。加密离散方向的数量或调整其布局时，请同时检查这一误差与观测量。集中的前向散射可能需要比默认六个笛卡尔方向多得多的采样。光学厚、高反照率云体中的微小单次散射功率误差可能在多次散射中累积。当吸收比例 $\alpha/(\alpha+\sigma)$ 与求积误差相当时，角度加密尤其重要。

给定材料时，离散传输方程为 $A S=b$，其中 $A=I-\Lambda\mathcal{S}$。形式传输算子 $\Lambda$ 包含路径段的衰减和几何因子，$\mathcal{S}$ 为局部角度散射算子。源向量 $b$ 包含边界、热发射及直达星光散射贡献。GMRES 默认使用由同一离散方向、同一体素内的耦合构建的对角预条件器，求解漫射场的线性方程。`relative_residual` 衡量原始正向方程的误差，独立于预条件器和角度守恒。小残差表示离散传输方程达到了请求的求解精度。物理云体模型的准确性也取决于空间分辨率、光学与光谱插值和角度求积。

若 Stokes 场违反 $I\geq\sqrt{Q^2+U^2+V^2}$，且偏差超过由已求强度和线性求解精度设定的容差，求解器会拒绝该场。若同一角度、同一体素的强度反馈达到或超过 1，求解器也会拒绝结果，即使整个场景没有光源。归一化正确但角度采样严重不足的前向峰可能触发后一条件。物理检查保留方程残差，并将相应 Stokes 场标记为无效。物理可接受的正解仍需验证角度收敛性。[无效传输回归测试](../tests/test_mueller_workflow.py)

隐式切线导数求解 $A\,\dot S=\dot b-\dot A\,S$，VJP 则针对选定观测量求解转置系统。两者分别检查各自在原线性方程中的相对残差。求解失败会使对应的值或导数变为非有限值。残差、角度诊断量和预条件器都排除在微分之外。原问题保留残差，并报告收敛标志。CLI 在写归档前会检查收敛情况。使用底层 API 时，请先检查 `converged` 再使用物理值。求导时应固定光线拓扑结构、离散方向与采样数。变化的光学或相矩阵参数须保持在物理允许的范围内，例如使用已验证相矩阵表的归一化混合。

<a id="low-level-python-api"></a>

## 底层 Python API

底层 API 每次求解一个频率。`absorption`、`scattering` 和 `thermal_intensity` 必须能够共同广播到材料网格 `(nx, ny, nz)`。热源比强度为无偏振量，单位 W m$^{-2}$ Hz$^{-1}$ sr$^{-1}$，求解器随后将其乘以吸收系数。`directions` 形状为 `(n_angle, 3)`，`weights` 形状为 `(n_angle,)`。在 JIT 之外调用 `cell_center_ray_paths(shape, cell_size_m, directions)` 构建 `paths`。路径数组的轴顺序为 `(angle, flat_cell, segment)`。传入预先验证过的单频段相矩阵表。

```python
import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import cell_center_ray_paths, solve_mueller_cartesian

jax.config.update("jax_enable_x64", True)
shape = (2, 2, 2)
directions = np.concatenate((np.eye(3), -np.eye(3)))
weights = np.full(6, 4 * np.pi / 6)
paths = cell_center_ray_paths(shape, 1e14, directions)

# Isotropic depolarizing phase for an API smoke test.
cosines = jnp.array([-1.0, 1.0])
phase = jnp.zeros((2, 4, 4)).at[:, 0, 0].set(1.0)
absorption = jnp.full(shape, 2e-15)


@jax.jit
def solve(scattering):
    return solve_mueller_cartesian(
        absorption, scattering, 1e-16, directions, weights, paths,
        cosines, phase,
    )


solution = solve(3e-15)
if not bool(solution.converged):
    raise RuntimeError("scattering transport did not converge")
print(solution.intensity.shape, solution.angular_conservation_error)
```

| 可选求解器输入 | 形状与用法 |
| --- | --- |
| `incident_stokes` | 可广播到 `(n_angle, flat_cell, 4)`。对随角度变化但空间均匀的边界值，传入 `(n_angle, 4)` 或 `(n_angle, 1, 4)`。每个角度都采用相应的标准天空轴。Stokes 比强度须满足 $I\ge\sqrt{Q^2+U^2+V^2}$。默认为真空边界。 |
| `direct_flux`、`direct_directions` | 一一对应的无偏振点源通量 `(n_source, nx, ny, nz)` 和单位方向 `(n_source, nx, ny, nz, 3)`。使用 `point_source_flux` 在该频率计算出的衰减后通量。 |
| `tol`、`maxiter` | 相对残差容差（FP64 默认 $10^{-10}$、FP32 默认 $10^{-6}$）与 GMRES 最大重启次数（默认 32）。JAX 跟踪时将两者视为静态参数。 |
| `linear_solver`、`krylov_restart` | 默认 `"gmres"` 每轮最多保存 24 个基向量。缩短重启长度或选择 `"bicgstab"`、[`"source_iteration"`](scattering_scalability.zh-CN.md#源迭代) 可以节省内存。源迭代用重启长度乘以最大轮数确定扫描次数上限。 |
| `mueller_preconditioner` | 默认 `"diagonal"`。局域俘获试 `"isotropic"`，跨体素耦合试 `"diffusion"`（GMRES 或 BiCGSTAB）。 |
| `mueller_active_cells` | 各频段非零散射体素数的上限，仅 GMRES 可用。默认不限。 [Mueller 求解参数](scattering_scalability.zh-CN.md#mueller-求解参数) |
| `mueller_angular_rank` | 可选，每个体素的 GMRES 角度基秩，1 到方向数的 4 倍。保留完整辐射场和残差。 |

结果包含标准天空基底上形状为 `(n_angle, nx, ny, nz, 4)` 的 `intensity`，以及 `relative_residual`、`angular_conservation_error` 和 `converged`。漫射角向场不含未经散射的点源光束本身。渲染平行射线相机时，调用 `render_mueller_cartesian` 并传入材料场、角向解、离散方向和权重、相机方向和路径，以及单频段相矩阵表。`sky_x` 指定相机的正 Q 参考轴。直达光源字段应与漫射场求解所用字段一致。相机的可选 `incident_stokes` 在各相机光线及其天空基底上计算。`return_contrast=True` 返回 `(absolute, contrast)`。

将大量相机光线分块时，可对每个观测方向只计算一次 `mueller_cartesian_emissivity`。它将漫射场、热源、相矩阵表和可选直达光束合成为末轴为 IQUV 的体素发射率。将此发射率、标量消光及相机路径块传给 `render_mueller_emissivity`，可避免在每个图像块重复计算角度散射。配置工作流负责频段循环与相机预处理。

<a id="working-memory-and-scaling"></a>

### 不保存完整方向场的相机发射率

单相机可用 `solve_mueller_camera`，材料、方向求积、传播路径和照明输入与完整求解器相同。`direction` 为**朝向观测者**的光子传播方向。`sky_x` 为正 Q 参考轴。`capacity` 必须覆盖 `sigma` 非零的全部体素。下列片段假设系数数组位于相同 XYZ 网格，且已准备相机射线。

```python
from jaxpolrt import render_mueller_emissivity, solve_mueller_camera

source = solve_mueller_camera(
    alpha, sigma, thermal, directions, weights, paths, cosine, table,
    direction=photon, sky_x=sky_x, mueller_active_cells=capacity,
)
if not bool(source.converged):
    raise RuntimeError("Invalid Mueller camera solution")
image = render_mueller_emissivity(alpha + sigma, source.emissivity, camera_paths)
```

`source.emissivity` 形状为 `(nx, ny, nz, 4)`，同一视角所有相机分块可复用。漫射入射场传给求解器，相机边界传给渲染函数，直达星光图单独相加。配置运行时启用 `illumination.mueller_camera_only = true` 并填写 `illumination.mueller_active_cells`。[适用条件、求导范围及残差](scattering_scalability.zh-CN.md#局部散射与单相机求解)

## 工作内存和规模

对于 $N$ 个体素、$A$ 个漫射方向和每条体素中心射线 $L$ 个线段，显式路径表需要 $O(ANL)$ 的索引和长度。开放规则网格可给定 `cell_size_m`，用 `ray_batch_size` 控制分块路径。轴向传输工作量约为 $O(AN)$，任意斜方向的全传输工作量约为 $O(ANL)$。漫射状态仍含 $4AN$ 个强度值，Krylov 向量的数量由 `krylov_restart` 控制。角度散射源计算约需 $O(NA^2)$，默认逐方向重用求解数组。设置 `oblique_sweep=True` 和 `cell_size_m` 时，改用一次矩阵乘法构造全部方向的源项。空间均匀的入射边界每个方向只保存一份。[传播方法与内存限制](scattering_scalability.zh-CN.md#斜向扫描) [照明内存控制](forward.zh-CN.md#illumination-memory-controls)

独立基准采用有限光深笛卡尔立方体、一个恒星光源和偏振边界照明，比较完整角向场、相机的绝对 Stokes 量和对比度，以及五个物理控制参数的导数。[基准与复现命令](../benchmarks/milestones.zh-CN.md#m21a-validation-for-tabulated-polarized-scattering) · [数值与资源报告](../benchmarks/results/mueller_cartesian_report.json)

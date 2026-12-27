# 取向电偶极颗粒的偏振传输

[English](aligned_dipole.md) · 简体中文

取向电偶极连续谱模型在笛卡尔网格上处理给定的各向异性颗粒吸收、双折射相位延迟和弹性多次散射。求解器沿每条光线传播完整的 Stokes 矢量。每个体素可以有各自的颗粒坐标系和光学系数。尘埃温度和颗粒取向由材料数据提供。[可运行教程](tutorials/aligned-dipole.zh-CN.md) · [偶极归一化与出处](references/scattering.zh-CN.md)

<a id="optical-model-and-grain-frame"></a>

## 光学模型和颗粒坐标系

在 `[illumination]` 中设置 `phase_function = "aligned_dipole"`。光学模型采用 NumPy NPZ 文件，包含下列实值数组。`F` 为文件里的频率数，`C` 为散射通道数。

| 键 | 形状 | 含义 |
| --- | --- | --- |
| `frequency_hz` | `(F,)` | 正值、严格递增，覆盖配置中的所有频段。 |
| `absorption_tensor_m2_kg` | `(F,3,3)` | 颗粒坐标系中对称半正定的质量吸收张量，单位 m² kg⁻¹。 |
| `scattering_jones_real_sqrt_m2_kg` | `(F,C,3,3)` | 各通道按质量归一化的电偶极振幅实部，单位 m kg⁻¹ᐟ²。 |
| `scattering_jones_imag_sqrt_m2_kg` | `(F,C,3,3)` | 可选。各通道电偶极振幅的虚部，默认全零。 |
| `retardance_tensor_rad_m2_kg` | `(F,3,3)` | 可选。按质量归一化的对称相位生成张量，单位 rad m² kg⁻¹。元素可以取正值或负值，默认为零。 |

`density` 和所有光学系数应采用相同的质量基准。若输入为气体与尘埃的总质量密度，质量不透明度也应以气体与尘埃的总质量为分母。散射损失由电偶极振幅决定。可用一个全零通道表示无散射。每个复 Jones 张量对称，所有通道共同满足 $\sum_c T_c^\dagger T_c=\sum_c T_c T_c^\dagger$，以保证各向同性黑体平衡。读取器以 $5\times10^{-7}$ 的相对容差检查对称性和平衡关系。考虑到微弱的负不透明度本征模可能在很厚的层中产生增长，吸收半正定性检查的容差为张量尺度乘以 64 倍 FP64 机器精度。

各系数在文件覆盖范围内按频率线性插值。各频点应采用相同的通道顺序与复相位约定。逐频点改变整体相位会保持节点上的散射功率，却可能改变节点之间的振幅插值。读取器也会检查请求频率处的通道平衡。若插值后的振幅违反平衡条件，请在文件中显式提供所需频率的数据。

场景 NPZ 或 Python 字段映射中的 `illumination_grain_frame` 支持 `(3,3)` 或 `(nx,ny,nz,3,3)`。矩阵各列是颗粒坐标轴在世界笛卡尔坐标中的单位向量。请提供正交归一、右手取向的基底，默认使用单位矩阵。旋转矩阵 $R$ 将颗粒本体坐标中的张量 $T$ 变为 $R T R^\mathsf{T}$。双轴颗粒需要给定三个物理轴。轴对称颗粒可以从给定方向提取对称轴，并选取任意正交归一的横向基底。例如，本体对称轴为 +z 且 `axis` 是按 XYZ 排列的单位方向数组时，可用下列代码构造右手基底。

```python
import numpy as np

hint = np.where((np.abs(axis[..., 0]) < 0.8)[..., None], [1, 0, 0], [0, 1, 0])
first = hint - np.sum(axis * hint, axis=-1, keepdims=True) * axis
first /= np.linalg.norm(first, axis=-1, keepdims=True)
frame = np.stack((first, np.cross(axis, first), axis), axis=-1)
```

对缺少给定方向的体素，请明确指定物理模型，例如各向同性系数或自定义的备用取向。

原生字段沿用光学模型的键名并加上 `illumination_` 前缀。张量末尾必须为 `(3,3)`，Jones 张量末尾必须为 `(C,3,3)`。前导形状可为空，或为 `(band,)`、`(nx,ny,nz)`、`(band,nx,ny,nz)`。长度为 1 的维度可以广播。频段轴按照配置中的频率顺序排列。这些数组可以提供完整模型，也可以覆盖模型文件中的系数。实部和虚部的通道数必须一致。[统一配置](forward.zh-CN.md#illumination-from-toml-and-model-files)

<a id="transfer-and-sign-conventions"></a>

## 传输方程与符号约定

对单位光子传播方向 $\hat{k}$，构造横向基底 $E=[e_x,e_y]$，其中 $e_y=\hat{k}\times e_x$。相机采用自身的 $+x$ 作为 $e_x$。求解器各离散方向默认采用投影后的世界 $+x$，平行入射时改用世界 $+y$。正 Q 表示沿 $e_x$ 的线偏振，正 U 表示从 $e_x$ 向 $e_y$ 旋转 $45^\circ$ 的线偏振。$2\times2$ 相干矩阵 $C$ 的定义如下。

$$
C=\frac12
\begin{pmatrix}
I+Q & U-iV\\
U+iV & I-Q
\end{pmatrix}.
$$

横向投影为 $P_{\hat{k}}=EE^\mathsf{T}=\mathbb{1}-\hat{k}\hat{k}^\mathsf{T}$。旋转至世界坐标后，以 $A$ 表示吸收张量、$H$ 表示相位生成张量，$T_c$ 表示通道 $c$ 的 Jones 振幅。对于质量密度 $\rho$，相应损失矩阵与相位矩阵如下。

$$
D_{\rm abs}=\rho E^\mathsf{T} A E,\qquad
D_{\rm sca}=\rho E^\mathsf{T}\left(\sum_c T_c^\dagger T_c\right)E,\qquad
R_{\rm phase}=\rho E^\mathsf{T}H E.
$$

传播生成元为 $G=-\tfrac12(D_{\rm abs}+D_{\rm sca})+iR_{\rm phase}$。局部传输方程为

$$
\frac{d C}{ds}=G C+C G^\dagger+j_{\rm th}+j_{\rm sca},\qquad
j_{\rm th}=\frac{B_\nu(T)}{2}D_{\rm abs}.
$$

吸收张量同时决定热发射率和二向色衰减。相位项改变偏振态，并保持相干矩阵的迹不变。在系数固定的主轴基底下，$iR_{\rm phase}$ 项沿射线将 Jones 振幅的相位推进 $+\rho H\,ds$ 弧度。$H$ 的各向同性部分只引入公共相位，在 Stokes 量中消去。计算会在张量旋转和横向投影前移除这一部分。读取光学文件时，也会在频率插值或转换至工作精度前用 FP64 移除公共相位。

散射算子对世界坐标中的入射相干矩阵作角积分。以 $w_i$ 表示单位为 sr 的角度权重，$C_i$ 表示离散方向 $i$ 上的局部漫射比强度相干矩阵，定义

$$
\overline C=\frac{1}{4\pi}\sum_i w_i E_i C_i E_i^\mathsf{T}
             +\frac{1}{4\pi}\sum_s E_s C^{\rm flux}_s E_s^\mathsf{T}.
$$

第二个求和计入未散射的恒星光束。局部通量相干矩阵 $C^{\rm flux}_s$ 已包含几何稀释与前景偏振衰减，单位为 W m⁻² Hz⁻¹。出射横向基底为 $E_o$ 时，

$$
j_{\rm sca}(E_o)=\frac32\,\rho E_o^\mathsf{T}
                 \left(\sum_c T_c\,\overline C\,T_c^\dagger\right)E_o.
$$

单个入射相干矩阵对应的微分因子为每球面度 $3/(8\pi)$。积分利用 $\int P_{\hat{k}}\,d\Omega = (8\pi/3)\,\mathbb{1}$，得到与上文一致的损失算子 $D_{\rm sca}$。因此对任意物理允许的入射偏振态，角积分得到的散射能量等于散射移走的能量。各通道以非相干方式相加。同一通道内的相对相位可以在 U 与 V 之间转换。各向同性单通道极限 $T=\sqrt{\kappa_{\rm sca}}\,\mathbb{1}$ 对应 Rayleigh 电偶极核，其散射消光为标量 $\rho\kappa_{\rm sca}$。

上述方程对每一散射通道采用电偶极形式，适用于电偶极区间内的光学模型，以及经过外部验证的有效电偶极近似。对于小介质颗粒，通常要求尺寸参数 $2\pi a/\lambda$ 与穿过颗粒的相位变化均较小。涉及高阶电磁多极矩、非偶极窄前向峰或任意独立入射和出射角节点的光学响应，超出此接口的适用范围。另一个随角度变化的 Mueller 表接口可表示随机取向颗粒集合。[随机取向颗粒传输](mueller_cartesian.zh-CN.md)

<a id="iteration-angular-quadrature-and-diagnostics"></a>

## 迭代、角度求积和诊断

当材料、温度和边界数据给定时，漫射问题为线性问题。对每个离散方向，从上游边界经精确的体素路径段积分偏振传输至体素中心。每次扫掠为每个单元构造世界坐标中 Hermitian 相干矩阵的九个实自由度。收敛后的相干矩阵用于计算散射源，可省去完整角向 Stokes 场的存储。相机光线在自身方向上计算散射源，并穿过整个前景。恒星相机光线经过图像像素内实际光源位置的前景。恒星直达光起初无偏振，出射时可以具有偏振。

立体角求积采用光子传播方向的单位向量和总和为 $4\pi$ 的正权重。电偶极散射严格满足离散能量平衡的条件为 $\tfrac32\sum_i w_i P_{\hat k_i}/(4\pi)=\mathbb{1}$。归档文件的 `illumination_angular_conservation_error` 记录左端矩阵减去单位矩阵后各元素绝对值的最大值。求解要求该误差不超过 $10^{-6}$ 与 32 倍机器精度中的较大者。六轴求积可以精确积分这一投影矩，但只沿六个方向采样云体内的传输。即使守恒诊断量已接近浮点舍入误差，也应加密角度并比较 I、Q、U、V 图。

`illumination_relative_residual` 衡量在给定网格和离散方向下体积方程的求解误差。原问题、切线问题与转置问题分别检查自身的残差。求出的全局相干矩阵还须在数值容差内满足半正定性。`illumination_converged` 检查体积求解，`illumination_camera_valid` 检查所选视角的原生 Stokes 量是否为有限值。两者都是按频率索引的布尔数组。配置多个视角时，相机诊断与对应图像使用相同的键前缀。任一检查失败时，CLI 都会拒绝写出归档。对于窄边界光束，角网格需覆盖其角度支撑域。物理准确性也取决于空间分辨率和系数模型的有效范围。

光学厚且接近纯散射的体素可能在构造矩算子时丢失逃逸项。求解器在接受方程残差前检查局域逃逸与吸收总量的下界。若下界低于机器精度的平方根，残差为无穷大，物理结果与其导数无效。可细化空间网格以分辨这些体素的逃逸项。[局域散射俘获判据](scattering_scalability.zh-CN.md#笛卡尔体素的局域散射俘获)

`illumination.ray_batch_size` 控制斜方向一次遍历的体素数。每个斜方向只生成一次体素中心路径模板，再按体素块平移并在出界点截断。沿坐标轴时，求解器沿每列扫描一次，在每个体素中心计算辐射，并将全段传输到下一体素。半段传输及发射积分用于两半体素。物质场和相干矩仍占用全网格存储。[散射规模分析](scattering_scalability.zh-CN.md)

<a id="native-python-use"></a>

## 原生 Python 用法

对固定几何只需调用一次 `prepare_forward_illumination(config, fields)`，之后以 `illumination=` 传给 `render_forward`。可以通过原生数组改变光学系数、温度、密度、辐照通量和预设的颗粒坐标系参数。若要对颗粒坐标系求导，请使用连续变化的保向旋转，例如由连续角度参数生成的旋转。单次 JAX 跟踪期间，光线路径、相机、光源位置、角度求积和数组形状保持固定。

复用预计算的照明几何时，网格尺寸和恒星位置必须保持不变。更改任一项后请重新构建几何。直接调用时如有不匹配会报错。若几何输入经 JIT 追踪，不匹配时照明有效标志为假，Stokes 和物质参数导数返回非有限值。此检查不提供射线几何导数。颗粒坐标系可连续旋转，但零矩阵或镜像反射会使输运失效。零旋转角对应单位矩阵。零磁场不能定义取向，模型也不会从磁场强度推导对齐程度。

单频底层 API 接受由 `prepare_aligned_material(density, absorption, retardance, jones, grain_frame=None)` 构建的世界坐标 `AlignedMaterial`。然后调用 `solve_aligned_cartesian(material, thermal_intensity, directions, weights, cell_size, ...)`。返回值的 `.moments` 按 `(nx,ny,nz,3,3)` 存储复值全局平均相干矩阵，并包含已提供的直达光相干矩。可选的入射边界 Stokes 值使用求解器的标准横向基底。`aligned_cartesian_sources(material, thermal_intensity, moments, direction, sky_x=...)` 返回指定出射相机基底的传播矩阵与发射率。将这些数组及由近及远的路径传给 `render_aligned_rays`。[Python 微分示例](tutorials/aligned-dipole.zh-CN.md#对物理参数求导)

<a id="reproduce-the-independent-comparison"></a>

## 复现独立对照

独立验证比较出射 Stokes、内部辐射场、物理导数与保守散射平衡。 [算例与复现命令](../benchmarks/milestones.zh-CN.md#m21b-validation-and-scaling)

[单星照明回归](../tests/test_aligned_star.py)使用世界坐标系中的相干矩阵指数和九元线性方程，分别核对斜视角直达光与多次散射光的 IQUV，以及取向角、琼斯振幅和恒星光度的导数。[网格与角度细化结果](aligned_dipole.md#a-cold-cloud-lit-by-a-single-star)显示，在 8³ 网格上从 14 个方向增加到 26 个方向，散射光 I 的变化小于 0.1%，但 V 的变化达 10.8%。固定 14 个方向，从 8³ 细化至 16³ 后，散射光 I 对取向角的导数变化了 9.7%。这些变化均相对于前一组数值。离散能量守恒不能单独证明偏振及其导数已经收敛。

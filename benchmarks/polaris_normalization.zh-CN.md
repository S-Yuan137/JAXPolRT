# POLARIS 塞曼归一化审计

[English](polaris_normalization.md) · 简体中文

在相同分子柱密度下，OH 1665 和 1667 MHz 谱线揭示了 POLARIS 固定版本 `03280f5a555952bd5c6c3dcd7c881454ed637c24` 的 LTE 相机归一化差异。其标量路径与标量 Einstein A 不透明度一致。提供塞曼目录后，Stokes I 光深的频率积分值加倍。该现象在零磁场、有限斜磁场、光学薄柱和光学厚柱中均成立。[审计脚本](polaris_normalization_audit.py) · [固定版本的 POLARIS 源代码](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24)

## Einstein A 与偶极归一化

设 $I_\nu$ 为总 Stokes I，$J_\nu=(4\pi)^{-1}\int I_\nu\,d\Omega$。按与 $J_\nu$ 对应的 Einstein B 约定，有 $A_{ul}/B_{ul}=2h\nu_0^3/c^2$ 和 $g_l B_{lu}=g_u B_{ul}$。频率线型满足 $\int\phi_\nu d\nu=1$ 时，发射系数为 $(h\nu_0/4\pi)n_u A_{ul}\phi_\nu$，积分吸收系数为

$$
K_0=\frac{h\nu_0}{4\pi}(n_l B_{lu}-n_u B_{ul})
   =\frac{A_{ul}\lambda_0^2}{8\pi}\left(\frac{g_u}{g_l}n_l-n_u\right).
$$

磁子能级按统计权重布居时，分量 $q=m_u-m_l$ 的偶极强度正比于 $|\langle J_l m_l;1q\mid J_um_u\rangle|^2/g_u$。固定 $m_u$ 时，对 $m_l,q$ 求和得到 $1/g_u$。对磁子能级取各向同性迹，得到 $q=0,+1,-1$ 的总强度均为 $1/3$。因此所有分量相加恢复总 Einstein A。由于 $n_{u,m_u}=n_u/g_u$ 且 $n_{l,m_l}=n_l/g_l$，吸收也使用相同的分量权重。

对于角动量相同的 OH 主线 $J_u=J_l=J$，归一化分量强度在 $q=0$ 时为 $m_u^2/[g_u J(J+1)]$，在 $q=\pm1$ 时为 $[J(J+1)-m_u m_l]/[2g_u J(J+1)]$。转换目录的存储约定后，直接计算与固定版本的 OH 权重一致。该存储约定中，$\pi$ 分支之和为 1，每个 $\sigma$ 分支之和为 $1/2$。分别将存储值乘以 $1/3$ 和 $2/3$，即可恢复归一化的偶极强度。[固定版本的 OH 塞曼目录](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs_zeeman.dat)

将偶极投影到天球平面上，$\pi$ 的强度权重为 $1-\mu^2$，两个圆偶极各为 $(1+\mu^2)/2$，其中 $\mu=\cos\theta$。两者在立体角上的均值均为 $2/3$。乘以 $3/2$ 后，方向权重的立体角均值为 1。设 $\Phi_q$ 为分组 $q$ 内平均的频率线型，各组都满足 $\int\Phi_q d\nu=1$。物理 Stokes I 吸收为

$$
K_{II}(\nu)=K_0\left[\tfrac{1}{2}(1-\mu^2)\Phi_0+
          \tfrac{1}{4}(1+\mu^2)(\Phi_{+1}+\Phi_{-1})\right].
$$

任意倾角下的积分均为 $K_0$。无分裂时，三个线型重合，偏振相消。沿磁场方向，两个圆偏振本征模的吸收系数为 $K_0\Phi_{+1}$ 和 $K_0\Phi_{-1}$。按路径长度展开到一阶，两者的算术均值作用于无偏振入射 Stokes I。上述恒等式使用 Stokes 约定 $I=I_R+I_L$。[JAXPolRT 标量系数](../jaxpolrt/molecular.py) · [JAXPolRT 塞曼投影](../jaxpolrt/anomalous.py)

## 因子 2 的来源

1. POLARIS 标量路径从气体目录读取 $A$，构造 $B_{ul}=Ac^2/(2h\nu_0^3)$ 和 $B_{lu}=(g_u/g_l)B_{ul}$。由于 $\phi_\nu=(c/\nu_0)\phi_v$，按速度归一化的高斯线型与因子 $hc/(4\pi)$ 等价于按频率归一化的线型与因子 $h\nu_0/(4\pi)$。[Einstein 系数](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1316-L1338) · [标量传输](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L994-L1014) · [标量线型](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L2399-L2425)
2. 在分裂路径中，目录转换得到各分支之和 $(1/3,1/3,1/3)$。把 Einstein 系数重新分配给分辨出的上、下磁子能级时使用的乘子，与这些 OH 跃迁在 LTE 下等分布居所带来的因子相消。[目录转换与磁子能级 Einstein 系数](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1724-L1773) · [LTE 布居](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L60-L84)
3. 分裂相机在乘以 $1-\mu^2$ 和 $1+\mu^2$ 前，分别给 $\pi$ 消光与发射矩阵乘以 $3$，给任一 $\sigma$ 矩阵乘以 $3/2$。方向因子由此为 $3(1-\mu^2)$ 和 $(3/2)(1+\mu^2)$，立体角均值均为 **2**。分量重合时，分组加权和为 $(1-\mu^2)+(1+\mu^2)=2$。即使阻尼有限，Voigt 线型实部的积分仍为 1。因此，源代码预测无分裂 LTE 极限的 $K_{II}$ 和 $j_I$ 都是标量值的两倍。丰度和分子柱密度相同。[分裂传输乘子](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1083-L1147) · [角向传播矩阵](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/MathFunctions.cpp#L1182-L1250)

固定版本中，用于激发的 POLARIS 辐射场累加已使用立体角均值为 1 的因子 $3/2$ 和 $3/4$。这将额外的因子定位在相机的消光与发射路径中。激发速率需另行审计。[辐射场加权](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1877-L1893)

## 同柱密度下的可执行审计

审计采用两个均匀的 10 K 柱，长度分别为 $10^{14}$ 和 $10^{18}$ m。两柱均取 $n_{\rm H_2}=10^8\,\mathrm{m^{-3}}$、OH 丰度 $3\times10^{-7}$、微湍流高斯标准差 70 m/s、覆盖 $\pm1600$ m/s 的 65 个通道和 2.725 K 背景。用程序原始的标量和塞曼路径渲染每个柱，其中分裂传输分别测试零磁场和 $\mathbf B=(3,2,2)\times10^{-8}\,\mathrm{T}$。JAXPolRT 使用相同的分子柱密度和标准 Einstein A 传输系数。所有比较中，外部程序的存储丰度均为 float32 精度。[审计脚本](polaris_normalization_audit.py)

| 谱线 | 光学薄柱的 POLARIS 标量峰值 $\tau$ | 光学厚柱的 POLARIS 标量峰值 $\tau$ | 光学厚柱的 POLARIS 分裂峰值 $\tau$，零磁场 | 分裂与标量的积分比相对于 2 的最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| OH 1665 MHz | $2.9774\times10^{-4}$ | 2.9774 | 5.9548 | $8.51\times10^{-12}$ |
| OH 1667 MHz | $5.3583\times10^{-4}$ | 5.3583 | 10.7165 | $1.89\times10^{-11}$ |

使用外部程序目录中用于 Boltzmann 因子的能级差进行独立 Einstein A 计算，原始标量积分面积与其相符，相对误差为 $5.45\times10^{-11}$。JAXPolRT 的积分面积计算在受激发射项中使用静止频率，直接与按目录能级差计算的标量面积相比，相对差最高为 $8.63\times10^{-4}$。这一较小的独立差异来自表中舍入后的能级差。原始 POLARIS 塞曼同柱密度比较未通过物理绝对不透明度的一致性检查。在入射强度和源函数相同的均匀零磁场平板中，将 $\tau$ 加倍后，出射对比度之比为 $1+e^{-\tau}$。因此，饱和可能掩盖明亮通道中的差异。

```sh
python benchmarks/polaris_normalization_audit.py \
  --polaris /path/to/polaris \
  --gas '/path/to/POLARIS/input/gas/oh@hfs.dat' \
  --zeeman '/path/to/POLARIS/input/gas/oh@hfs_zeeman.dat' \
  --workdir /tmp/jaxpolrt-normalization
```

## CN 和 OH 分支强度审计

[分支强度审计](polaris_branch_audit.py)覆盖 OH 两条主线和固定版本 [CN 塞曼谱表](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/cn_zeeman.dat)中的全部七条跃迁。用角动量耦合独立计算强度，在直积基 $|F_l m_l\rangle |1q\rangle$ 中构造 $\mathbf F=\mathbf F_l+\mathbf S$，其中 $\mathbf S$ 为自旋 1 的角动量。投影到 $F_u$ 的算符为

$$
P_{F_u}=\prod_{F\ne F_u}
\frac{\mathbf F^2-F(F+1)\mathbb I}{F_u(F_u+1)-F(F+1)} .
$$

允许的 $F$ 从 $|F_l-1|$ 到 $F_l+1$。投影算符的每个对角元除以 $2F_u+1$ 给出相应分量的绝对强度份额。再乘以三可得与 JAXPolRT 核对的组内权重。计算仅使用谱表给出的简并度和磁子能级统计布居假设，无需输入谱表强度。[DLMF §34.1](https://dlmf.nist.gov/34.1) · [Lankhaar 与 Teague 2023，附录 A](https://doi.org/10.1051/0004-6361/202345840)

令 $p$ 为原始 $\pi$ 组强度之和，$s$ 为两个原始 $\sigma$ 组强度的总和。磁场在相机 $xz$ 平面内时，根据固定版本的分裂相机源码可以推得频率积分相对于 Einstein 标量值的比值

$$
R_{K_I}=R_{j_I}=p(1-\mu^2)+s(1+\mu^2),\qquad
R_{j_Q}=(p-s)(1-\mu^2).
$$

$R_{j_Q}$ 的分母取标量 $j_I$。当磁场严格为零时，[计算夹角的函数](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/Vector3D.cpp#L410-L429)返回零倾角，故 $\mu^2=1$。

| 谱线 | 原始 $(p,s)$ | 纵场 $R_{K_I}$ | $\mu=0.8$ 斜场 $R_{K_I}$ | 横场 $R_{K_I}$ | 横场 $R_{j_Q}/R_{j_I}$ |
| --- | --- | --- | --- | --- | --- |
| OH 2、3 和 CN 11、12、14、15 | $(1,1)$ | 2 | 2 | 2 | 0 |
| CN 13、16、17 | $(2,1)$ | 2 | 2.36 | 3 | $1/3$ |

CN 13、16、17 号跃迁在 $B_x=10^{-13}$ T 时仍显示上表的横场偏振发射比值，到严格零场才降为零。对所有谱线统一缩放光深会保留这一偏振和角度依赖。同柱密度原始比较未通过。JAXPolRT 分别归一化各组，九条谱线的组内权重与独立投影算符之差均在 $6.67\times10^{-16}$ 内。此次审计保留了原始谱表和物理柱密度。

### 输入与有限光深检查

均匀 10 K 平板采用零入射背景、70 m/s 的湍流速度标准差和覆盖 $\pm1600$ m/s 的 65 个谱道。H₂ 数密度（m⁻³）与分子丰度这对参数，OH 取 $(10^8,3\times10^{-7})$，CN 取 $(10^9,10^{-8})$。在磁子能级统计布居假设下逐条独立计算谱线，未验证磁子能级对齐和谱线重叠。两套求解均按谱表能级差计算布居，使用各自的物理常数和八叉树实际存储的丰度。斜场预测用八叉树以 FP32 存储的磁场分量，因而相对理想比值 2.36 有约 $1.4\times10^{-8}$ 的绝对偏差。这里验证给定布居的接口。上文采用静止频率的 LTE 对照保留了原有的能级差偏差。

* **积分系数。** 在 POLARIS 中取 $L=10^{12}$ m 和 $2L$ 两种柱长，用出射 Stokes 向量 $S$ 构造 $2S(L)/L-S(2L)/(2L)$，消去一阶衰减修正以估算发射系数。消光系数用 $2L$ 时输出的光深计算。在零场、横场、纵场及斜场下，与源码预测的最大偏差为 $2.53\times10^{-9}$，按相应标量值归一化。在同样的频率网格上，JAXPolRT 对 $K$ 首行及发射向量作积分后，与各自的 Einstein 标量值乘以 $(1,0,0,0)$ 的归一化偏差至多为 $1.01\times10^{-12}$。沿 $(6,0,8)$ nT 的方向导数至多为 $2.05\times10^{-17}$。
* **POLARIS 有限光深传输。** 柱长 $10^{18}$ m 时，各线标量峰值光深从 2.98 到 40.41。横场趋于零时，线偏振本征模 $I+Q$ 和 $I-Q$ 的光深分别为 $2p\tau$ 与 $2s\tau$，$\tau$ 为标量实测光深。出射强度分别正比于 $1-e^{-2p\tau}$ 与 $1-e^{-2s\tau}$。在 $10^{-13}$ T 下，$\tau\ge0.01$ 的谱道内 $Q/I$ 最大绝对误差为 $2.62\times10^{-8}$。此阈值仅用于避免在线翼极低强度下求比值，积分检查使用全部谱道。由于饱和效应，CN 13、16、17 号跃迁线心的 $Q/I$ 也降到 $3.3\times10^{-11}$ 以下，仅检查线心可能掩盖此偏差。
* **JAXPolRT 有限光深传输。** 柱长相同，两种圆偏振本征模的解析出射解为 $(j_0/K_0)(1-e^{-\tau_\pm})$。线型用独立推导的权重、谱表朗德因子及 SciPy [wofz](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.wofz.html) 计算。解析导数使用 $w'(z)=-2zw(z)+2i/\sqrt{\pi}$ 和 $\partial_B(1-e^{-\tau})=e^{-\tau}\partial_B\tau$。相机磁场 $B_z=-B_{\rm los}$ 取零值以及正负两个方向，OH 为 30 nT，CN 为 3 µT。Stokes、$\partial V/\partial B_z$ 和对解析响应投影的伴随梯度最大误差依次为 $9.69\times10^{-12}$、$3.56\times10^{-11}$ 和 $9.97\times10^{-13}$。光谱误差按各线对应分量的峰值归一化，恒为零的 Q 和 U 用峰值 I。导数误差按各线在各场强下的导数峰值归一化。伴随投影逐个场强汇总全部谱线和谱道。[DLMF §7.10](https://dlmf.nist.gov/7.10)

请使用固定版本的源码目录和由该版本构建的可执行文件。脚本逐一核对四个输入谱表与对应提交，记录谱表和可执行文件的哈希值，在指定目录写入[报告](results/polaris_branch_report.json)，并保留 28 次 POLARIS 运行的输入和输出。选项 `--strict` 核对 JAXPolRT 与物理解的符合程度及 POLARIS 与源码预测的符合程度。报告另行记录 `raw_split_matches_scalar_area` 为假。

```sh
python benchmarks/polaris_branch_audit.py --strict \
  --source /path/to/POLARIS --polaris /path/to/polaris \
  --workdir benchmarks/results/local/polaris-branches
```

## 纵向比较的适用范围

历史 OH 报告保留了同柱密度的绝对值比较及其失败结果。约定匹配图将光深系数加倍，并对齐目录能级差、源项及符号约定，以重现固定版本相机。历史 H I 报告在两次强度比较中都向 JAXPolRT 提供了目录未分裂不透明度的两倍，其中一次标为 “raw”。该比较衡量给定该系数时的分裂线型和传输。[历史 OH 原始与约定匹配计算](polaris_oh_reference.py) · [历史 H I 外部给定不透明度](polaris_zeeman.py)

## 固定柱密度下的 H I 统计权重

超精细能级 $F_l=0$ 和 $F_u=1$ 的物理统计权重由 $g=2F+1$ 给出，即 $(g_l,g_u)=(1,3)$。固定版本的气体目录规定 $(3,3)$，塞曼目录则分辨一个下磁子能级和三个上磁子能级。令 $r=e^{-\Delta E/(kT)}$。Einstein 不透明度中的物理布居因子为 $3(1-r)/(1+3r)$，标量目录给出 $(1-r)/(1+r)$。固定版本的分裂 LTE 求解中，下能级只有一个磁子能级，因此保留目录权重 3。其布居为 $3/Z$，每个上磁子能级的布居为 $r/Z$，其中 $Z=3+3r$。每个分辨出的跃迁均有 $B_{lu}=B_{ul}^{\rm major}/3$ 和 $B_{ul}=B_{ul}^{\rm major}$，净占据因子为 $(1-r)/Z$。三个分支和相机因子 2 给出积分分裂不透明度因子 $2(1-r)/(1+r)$。取共同能级差时，外部程序的分裂积分与物理积分之比为 $2(1+3r)/[3(1+r)]$。[H I 气体目录](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/h1.dat) · [H I 分裂目录](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/h1_zeeman.dat) · [LTE 布居权重](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L60-L82) · [分裂 Einstein 系数](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1724-L1773)

在 80 K、柱密度 $8\times10^{24}\,\mathrm{m^{-2}}$ 时，计入目录能级差与静止频率对应的能级差之间的小差异，固定版本可执行程序的标量积分不透明度是物理值的 0.666525 倍，零磁场和有限磁场的分裂结果均为 1.333050 倍。每项测得的积分与源码预测的相对差都在 $2.14\times10^{-10}$ 内。采用同柱密度的物理不透明度时，JAXPolRT 的 Stokes I 和 V 与原始 POLARIS 谱线的差异分别为对应峰值的 10.2% 和 11.7%。这一权重 3 已出现在 2018 年仓库迁移后的首个公开目录快照中，其最初依据仍待核实。[首个公开目录快照](https://github.com/polaris-MCRT/POLARIS/blob/e82fec04a48c2799f89c894138981e0e337402f1/input/gas/h1.dat) · [H I 目录审计代码](polaris_zeeman.py) · [H I 目录报告](results/polaris_hi_catalog_report.json)

```bash
python benchmarks/polaris_zeeman.py \
  --polaris /path/to/polaris \
  --gas /path/to/POLARIS/input/gas/h1.dat \
  --zeeman /path/to/POLARIS/input/gas/h1_zeeman.dat \
  --workdir /tmp/jaxpolrt-polaris-hi-catalog --catalog-audit
```

## 斜磁场色散与 Stokes 约定

在正频场约定 $e^{i(kz-\omega t)}$ 下，投影球基偶极的相干矩来定义物理复线型。含阻尼的正频极化率正比于 $1/(\omega_0-\omega-i\gamma)$。将其写作 $i$ 乘以复 Lorentz 线型，再对高斯速度分布取平均，得到 $i$ 乘以复 Voigt 线型。Voigt 线型实部决定吸收，虚部经 Jones 传播决定相位。记 $\eta$ 为实四矢量，$\rho$ 为虚部对应的偏振三矢量，且 $K_{QU}=+\rho_V$。正的 $\rho_V$ 沿光线将 Q 向 U 旋转。[独立的偶极投影](anomalous_reference.py) · [物理 Stokes 传输](../jaxpolrt/dispersive.py)

在 $(Q,U,V)$ 上令 $D=\operatorname{diag}(1,1,-1)$。在比较中对齐目录能量、线宽和常数后，固定版本相机的原始对称系数为 $2(\eta_I,D\boldsymbol\eta_P)$。按相机 y 方向量取方位角，并应用其方向乘子，恢复相同的 Q 和 U 吸收符号。其分支频偏和圆偏振投影给出相反的 V 符号。在反对称块中，B 族矩阵相对于 A 族矩阵反转横向分量的符号，分裂路径还将线型虚部除以 2。因此原始 $\rho$ 为 $-\rho_{\rm physical}$。将外部程序输出转换为共同的 V 约定时，反对称旋转矢量按 $\det(D)D=-D$ 变换。在共同基底下，外部程序的不透明度为 $2\eta$，色散为 $(\rho_Q,\rho_U,-\rho_V)$。因子 2 作用于吸收，在共同 V 约定下圆偏振色散的符号仍然相反。[固定版本的方位角](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GridBasic.cpp#L4729-L4738) · [固定版本的复线型参数和因子](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1069-L1090) · [固定版本的对称和反对称投影块](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/MathFunctions.cpp#L1182-L1264)

可执行审计使用两个有顺序的传输层，温度不同，磁场为斜向，并以同一入射强度分别输入两种相反偏振。两次输出平均得到无偏振入射时的出射谱。半差分离偏振传输矩阵的作用并消去热发射。峰值标量光深为 3.80 和 10.48。SciPy Voigt 线型和稠密矩阵指数重现相机的带符号 IQUV，误差在无偏振入射时为相应对比度峰值的 $3.91\times10^{-7}$，在偏振入射时为相应半差峰值的 $3.30\times10^{-6}$。在保持外部程序不透明度相同的情况下，仅改变圆偏振色散符号，每条谱线至少一个 QUV 分量的变化达到其半差峰值的 28% 或更高。独立的物理计算使用统一归一化的 Einstein A 不透明度和完整复 Voigt 线型。其全 Stokes 对比度与 JAXPolRT 相符，误差为峰值的 $2.87\times10^{-15}$。对单层磁场加性扰动计算中心有限差分，与 JAX JVP 的差约为峰值的 $2.03\times10^{-10}$。非 LTE 磁子能级取向及固定版本之后的变化仍待研究。[斜磁场审计脚本](polaris_dispersion_audit.py) · [数值报告](results/polaris_dispersion_report.json)

```bash
python benchmarks/polaris_dispersion_audit.py \
  --polaris /path/to/polaris \
  --gas '/path/to/POLARIS/input/gas/oh@hfs.dat' \
  --zeeman '/path/to/POLARIS/input/gas/oh@hfs_zeeman.dat' \
  --workdir /tmp/jaxpolrt-polaris-dispersion --strict
```

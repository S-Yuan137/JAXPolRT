# 科学文献与实现说明

[English](README.md) · 简体中文

以下各节将文献中的物理假设对应到 JAXPolRT 的公式、单位和符号约定。基准索引记录输入数据来源和参考光谱的求解方法。引用计算结果时，请同时注明采用的物理模型、数据来源及软件版本。[基准算例出处](../../benchmarks/provenance.zh-CN.md) · [用户指南](../README.zh-CN.md)

| 科学问题 | 公式与实现 |
| --- | --- |
| Stokes 向量如何穿过有序的介质层？ | [形式解、线型、投影和导数](#逐层传输) |
| 密度和温度如何决定分子线系数？ | [LTE、局域逃逸、非局域激发和碰撞速率表](excitation.zh-CN.md) |
| 磁场正负、磁分裂和子能级布居如何影响 Stokes V？ | [Zeeman 约定、H I、OH 和反常 CN](zeeman.zh-CN.md) |
| 尘埃发射率、颗粒温度和入射场由什么决定？ | [连续谱与照明](continuum.zh-CN.md) |
| 偏振辐射如何在各方向之间重新分配？ | [Rayleigh、Mueller 表格和取向偶极](scattering.zh-CN.md) |

## 逐层传输

令 $S=(I,Q,U,V)^\mathsf T$。对系数恒定的一段光程，传输方程为 $dS/ds=j-KS$。记 $G=-K\Delta s$，将源项沿光程积分可得

$$
S_{\rm out}=e^G S_{\rm in}+\Delta s\,\varphi_1(G)j,\qquad
\varphi_1(G)=\int_0^1 e^{uG}\,du=\sum_{k=0}^\infty \frac{G^k}{(k+1)!}.
$$

$K$ 奇异时该式仍成立。`propagate_cell` 从增广矩阵指数的最后一列得到源项。耦合相机的 `_segment_response` 复用同一对矩阵，分别计算绝对辐射和相对背景的对比度，后者的源项为 $j-KS_{\rm bg}$。将积分区间等分可得 $\varphi_1(2G)=(1+e^G)\varphi_1(G)/2$，其中 1 表示单位矩阵。11 次多项式、范数目标 $1/4$、缩放步数上限和反向重算策略均由本项目选定。各层传播矩阵可能不对易，因此要保持传播顺序。[Higham 2008，第 10 章](https://doi.org/10.1137/1.9780898717778.ch10) · [Al-Mohy 与 Higham 2011，增广指数](https://doi.org/10.1137/100788860) · [Stokes 求解器](../../jaxpolrt/stokes.py) · [耦合验证](../../benchmarks/coupled_forward.py)

偏振 LTE 路径使用相干矩阵 $C=(I\mathbf 1+\mathbf P\cdot\boldsymbol\sigma)/2$，其中 $\mathbf P=(Q,U,V)$，Pauli 矩阵按 $(\sigma_z,\sigma_x,\sigma_y)$ 排列。记 $\tau=\eta_I\Delta s$、$a=-(\boldsymbol\eta_P+i\boldsymbol\rho)\Delta s/2$。由 $(a\cdot\boldsymbol\sigma)^2=(a\cdot a)\mathbf 1$，得到 Jones 传播算子和热辐射解

$$
E=e^{-\tau/2}\left[\cosh(r)\mathbf 1+
\frac{\sinh(r)}{r}a\cdot\boldsymbol\sigma\right],\quad
r^2=a\cdot a,\qquad
C_{\rm out}=EC_{\rm in}E^\dagger+\tfrac12 B_\nu(\mathbf 1-EE^\dagger).
$$

点积不取复共轭。在两种模式重合的极限，按 $r^2$ 展开。令 $\boldsymbol\rho=0$，两种强度本征模的光深为 $\tau\pm|\boldsymbol\eta_P|\Delta s$。只有正的 $\rho_V$ 时，Q 向 U 旋转。以上给出了 Jones 表述到本项目 Stokes 约定的具体转换。[Jones 1948，微分矩阵](https://doi.org/10.1364/JOSA.38.000671) · [色散求解器](../../jaxpolrt/dispersive.py) · [独立平板本征模与旋转主轴](../../benchmarks/kratos_reference.py) · [Yang 与 Wang 2026，附录 A](https://doi.org/10.1093/mnras/stag2002)

## 线型及其导数

`complex_voigt` 在 $\mathrm{Im}(z)\geq0$ 上计算 $w(z)=e^{-z^2}\mathrm{erfc}(-iz)$。令 $z=(\delta\nu+i\gamma)/(\sqrt{2}\sigma_\nu)$，将 $w$ 除以 $\sqrt{2\pi}\sigma_\nu$ 后，实部吸收线型对频率的积分为 1。线心采用 Weideman 有理近似，远翼采用下式的渐近展开。由定义求导可得递推式。[Weideman 1994](https://doi.org/10.1137/0731077) · [DLMF §7.2](https://dlmf.nist.gov/7.2) · [DLMF §7.10](https://dlmf.nist.gov/7.10) · [DLMF §7.12](https://dlmf.nist.gov/7.12)

$$
w'(z)=2i/\sqrt{\pi}-2zw(z),\quad
w^{(n+1)}=-2(zw^{(n)}+nw^{(n-1)}),\quad
w(z)\sim\frac{i}{\sqrt{\pi}z}\sum_{k\geq0}\frac{(1/2)_k}{z^{2k}}.
$$

远翼对逆幂级数逐项求导，避免递推中的相消。线心 40 个系数、远翼 24 项、$|z|=6.5$ 切换点和 $\mathrm{Im}(z)\leq10^{-6}$ 的近实轴高斯修正均为本项目的数值选择。对各自的多项式自变量，按幂次模 4 将多项式写成 $\sum_{r=0}^3 z^r P_r(z^4)$，各组用 Goertzel 递推。令 $v=z^4$，由 $v^2=2\operatorname{Re}(v)v-|v|^2$ 可知，在 $a v+b$ 上用实系数 $c$ 做一步 Horner 递推，等价于 $(a,b)\leftarrow(2\operatorname{Re}(v)a+b,c-|v|^2 a)$。各组内部由此只需实数运算。分组由本项目选定，保留原有系数，舍入顺序会变化。[Goertzel 1958，原始递推](https://doi.org/10.2307/2310304) · [Higham 2002，第 5 章](https://doi.org/10.1137/1.9780898718027.ch5) · [系数、导数和分支](../../jaxpolrt/voigt.py)

弱场展开用到四阶导数，自定义 JVP 使用解析恒等式 $D w^{(k)}(z)[\delta z]=w^{(k+1)}(z)\delta z$，其中 $k=0,\ldots,4$。仅求导时计算五阶导数，可省去多项式递推的反向传播。该规则以整函数的导数为目标，精度受各阶导数的数值近似限制。压力测试用 SciPy `wofz` 在每个采样点周围的圆上求值，再用离散傅里叶系数独立计算 $w^{(k)}(z)=k!\,\widehat w_k/R^k$。本项目选择 $R=\max(1,|z|/3)$，比较 64 和 128 个节点的结果，同时核对切线和投影伴随。独立 CN 光谱对照由投影偶极构造系数，使用 SciPy DOP853 逐层积分 Stokes 微分方程。[Bornemann 2011](https://doi.org/10.1007/s10208-010-9075-z) · [Hairer、Nørsett 与 Wanner，常微分方程 I](https://doi.org/10.1007/978-3-540-78862-1) · [压力测试](../../benchmarks/scientific_stress.py) · [CN 参考解](../../benchmarks/anomalous_reference.py)

## 斜视射线与像素平均

射线按顺序推进到下一个网格面，同时穿过棱或顶点时合并相交事件。体素内常量场 $f_i$ 的像素柱积分为 $\sum_i f_i V_{ip}/A_p$，其中 $V_{ip}$ 是体素 $i$ 与像素棱柱 $p$ 的交叠体积。JAXPolRT 用像素边界裁剪每个有向面，在所得曲面上积分 $z\,n_z$。由 $\nabla\cdot(z\hat z)=1$ 和散度定理得到交叠体积，棱柱侧面的贡献为零。完整视场由此保持体积分守恒。有限光深 Stokes 传输按深度顺序求解，再对子像素射线取平均，需要单独检查角度和空间加密的收敛性。对物性参数求导时相机几何固定。[Amanatides 与 Woo 1987](https://doi.org/10.2312/egtp.19871000) · [Sutherland 与 Hodgman 1974](https://doi.org/10.1145/360767.360802) · [网格遍历](../../jaxpolrt/cartesian_rays.py) · [裁剪与体积](../../jaxpolrt/projection.py) · [斜视验证](../../benchmarks/oblique_forward.py)

## 隐式求导

已收敛状态满足 $F(x,p)=0$，切线满足 $F_x\dot x=-F_p\dot p$。对标量损失 $L$，先求解 $F_x^\mathsf T\lambda=L_x^\mathsf T$，再返回 $L_p-\lambda^\mathsf T F_p$。散射系统 $Ax=b$ 的切线右端为 $\dot b-\dot A x$。代码在右预条件求解后检查原方程残差，反向传播还会检查转置方程。重启 GMRES 与短递推 BiCGSTAB 的工作空间和收敛表现各异。对于病态的物理响应，单独检查残差不足以给出误差界。[Griewank 与 Walther 2008](https://doi.org/10.1137/1.9780898717761) · [Saad 与 Schultz 1986](https://doi.org/10.1137/0907058) · [van der Vorst 1992](https://doi.org/10.1137/0913035) · [JAX 线性求解](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html) · [导数审计](../../benchmarks/audit_derivatives.zh-CN.md) · [病态问题](../scattering_scalability.zh-CN.md)

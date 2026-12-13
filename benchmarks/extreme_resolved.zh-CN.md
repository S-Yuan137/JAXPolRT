# CN 显式分量线型与导数

[English](extreme_resolved.md) · 简体中文

[测量、输入及精度检查](results/extreme_resolved_report.json) · [Zeeman 约定](../docs/references/zeeman.zh-CN.md) · [线型内核](../jaxpolrt/voigt.py)

## 改动原理

异常 Zeeman 传输在弱场展开范围以外需要逐一计算位移后的复线型。当每个网格都要计算显式分量时，这部分开销尤其明显。[Weideman 近似](https://doi.org/10.1137/0731077)中有三处除法使用同一分母。设 $z=x+i y$ 且 $y\ge0$，则

$$
D=(L+y)^2+x^2,\qquad
\frac{1}{L-iz}=\frac{L+y+ix}{D},\qquad
\frac{L+iz}{L-iz}=\frac{(L-y)(L+y)-x^2+2iLx}{D}.
$$

线心区 $|z|<R=6.5$ 满足 $L^2\le D<(L+R)^2$，所以多项式的自变量和后续两次除法可以共用一次实数倒数运算。通过比较 $\min(|x|,R)^2+\min(|y|,R)^2$ 和 $R^2$ 选择分支，限幅只影响比较过程。远翼令 $z=s(u+iv)$，其中 $s=\max(|x|,|y|)$，用 $(1/s)(u-iv)/(u^2+v^2)$ 计算倒数。即使频偏的有限值很大，缩放后的模平方也在 $[1,2]$ 内。系数、近实轴的高斯修正和解析导数规则均保持原样，切换点附近的舍入结果可能略有变化。[公式与来源](../docs/references/README.zh-CN.md)

## 测量范围

CATS 算例采用 CN 第 14 和 15 号跃迁，共有 16 条视线，每条穿过 16 层，两个谱窗共 258 个谱道。密度为 [CATS 裁切数据](../examples/data/README.zh-CN.md)的 100 倍，致密场景的基准磁场为原始磁场的 10 倍。下表中的倍率均相对于致密场景的磁场。倍率 100 是人为构造的压力测试，全部 512 个网格与跃迁组合都显式计算位移分量。倍率 1 时有 80.1% 的组合使用弱场展开，倍率 0.1 时全部使用弱场展开。每次执行都返回完整的四个 Stokes 分量，梯度包含报告所列的八个参数。

| 相对磁场倍率与计算 | 编译时间（秒） | 预热后中位数（毫秒） | 临时内存估计（MB） | 进程峰值 RSS（MB） |
| --- | --- | --- | --- | --- |
| 100× 正向，第 1 组 | 5.03 → 4.99 | 336.0 → 205.6 | 17.45 → 17.45 | 421.0 → 428.0 |
| 100× 正向，第 2 组 | 5.15 → 4.60 | 297.5 → 193.8 | 17.45 → 17.45 | 421.8 → 411.7 |
| 100× 值与梯度，第 1 组 | 13.62 → 14.84 | 549.2 → 475.2 | 57.57 → 57.57 | 751.2 → 763.7 |
| 100× 值与梯度，第 2 组 | 12.27 → 14.08 | 511.6 → 466.6 | 57.57 → 57.57 | 752.9 → 766.8 |
| 1× 值与梯度 | 12.71 → 12.86 | 283.9 → 299.2 | 57.57 → 57.57 | 753.1 → 756.2 |
| 0.1× 值与梯度 | 14.60 → 13.11 | 288.3 → 212.8 | 57.57 → 57.57 | 751.2 → 766.6 |

基线为 `d35a163`。在共享 CPU 配额下，JAX 0.12.1 使用 FP64，每个独立进程绑定一个逻辑核，首次执行后重复同步计时八次。倍率 100 的正向与梯度比较都交换新旧版本的执行顺序各测了两轮。编译器给出临时缓冲区估算，进程峰值 RSS 包括运行时和编译开销。本次未在加速器上实测。对远翼样本再分组会增加一次离散写入，提速不稳定。自定义分量加权求导增加了临时存储或运行时间。报告保留了这两项实验记录。

强场两组正向计算分别加速 1.63 和 1.54 倍，值与梯度计算分别加速 1.16 和 1.10 倍。梯度编译更久，峰值 RSS 上升约 12 至 14 MB，估算临时内存保持不变。混合场单次配对的预热后运行时间增加 5.4%。共享环境的负载存在波动，单次配对的结果应在目标硬件上复核。

## 科学检验

[独立 SciPy 求解器](anomalous_reference.py)把偶极子投影至天球面，使用 DOP853 对有限厚度的每一层逐层积分。当磁场倍率为 100、标量光深峰值为 6.30 时，覆盖全部 258 个谱道和所有视线的各 Stokes 分量最大误差均低于相应参考对比度峰值的 1.65e−10。方向导数与独立中心差分的相对偏差为 1.99e−7，低于原有的 3e−6 阈值。[CN 算例](anomalous_cn.py)通过了全部九项检查，包括单独的零场导数检查。逐组对照前，先核验完整光谱的 SHA-256 与计时记录一致。强场下，新旧版各 Stokes 光谱的差异均低于各自绝对峰值的 5.98e−16。三组磁场倍率中，差异最大的是混合场的 Stokes V，达到该分量峰值的 2.32e−14。

[科学压力测试](scientific_stress.py)用 SciPy `wofz` 在 64 和 128 个节点上独立计算柯西积分，检验线型及其各阶导数。补充测试用 9,852 个点覆盖线心和远翼，另用 32,522 个样本覆盖分支切换半径附近的区域。在第二组网格上，四阶导数切向量的最大相对误差由 2.25e−8 增至 2.34e−8，仍低于原有的 3e−8 阈值，投影伴随误差为 1.67e−9。[柯西积分求导方法](https://doi.org/10.1007/s10208-010-9075-z)

## 复现

使用[固定版本的 POLARIS 谱表](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas)。在各版本源码根目录中设好 `PYTHONPATH=.`，使用各自独立的输出目录。复现其余场景时将 `--cats-field-scale` 设为 1 或 0.1。

```sh
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=0
gas=/path/to/POLARIS/input/gas
out=benchmarks/results/local/cn-resolved
mkdir -p "$out"
python benchmarks/anomalous_cn.py --gas "$gas/cn.dat" --zeeman "$gas/cn_zeeman.dat" \
  --cats-field-scale 100 --no-plot --output-dir "$out"
python benchmarks/solver_resources.py --fixture cn-cats --operation both --repeats 8 \
  --cn-gas "$gas/cn.dat" --cn-zeeman "$gas/cn_zeeman.dat" \
  --cats-field-scale 100 --report "$out/resources.json"
```

加密检查使用当前版本的压力测试脚本。要重测旧内核，在两个仓库以外的目录中运行下方命令，并将 `PYTHONPATH=.:benchmarks` 改为 `PYTHONPATH=/path/to/d35a163:/path/to/updated/benchmarks`。该函数会将实部为正的点按虚轴镜像补齐，并使用原有误差阈值。

```sh
PYTHONPATH=.:benchmarks JAX_ENABLE_X64=1 python - <<'PY'
import numpy as np
import scientific_stress as stress

x = np.r_[np.linspace(0, 6.5, 311), np.geomspace(6.5, 1e5, 101)[1:]]
y = np.array([0, 1e-13, 1e-8, 1e-6, 1.01e-6, 1e-4, 0.01, 0.25, 1, 2, 10, 1e4])
annulus = np.linspace(6.2, 6.8, 101)[:, None] * np.exp(1j * np.linspace(0, np.pi / 2, 161))
for grid in (x[:, None] + 1j * y, annulus):
    result = stress._voigt_moment_stress(first_quadrant=grid)
    print(result)
    assert result["pass"]
PY
```

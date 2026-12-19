# 显式路径求导时的内存占用

[English](extreme_paths.md) · 简体中文

[CPU 配对测量](results/extreme_paths_report.json) · [散射方程与参考文献](../docs/references/scattering.zh-CN.md) · [几何设置](../docs/forward.zh-CN.md#illumination-memory-controls)

## 求解时需要保存哪些量

瑞利和表格化 Mueller 散射可复用每个传播方向、每个目标体素的显式长特征线。路径线段按从目标到入射边界的顺序排列。设第 $i$ 段长度为 $s_i$，消光系数为 $\alpha_i$，发射系数 $j_i$ 在这段内恒定。该段对目标的贡献为 $w_i j_i$，其中

$$
\tau_i=\alpha_i s_i,\qquad
w_i=\exp\!\left(-\sum_{k<i}\tau_k\right)s_i\frac{1-\exp(-\tau_i)}{\tau_i}.
$$

最后一个因子在零光深下的极限为一。每条路径的入射边界强度乘以 $\exp(-\sum_i\tau_i)$。瑞利求解器在对应方向的形式传输中加入这一项，与热发射共用投影。若路径多次穿过目标体素，每次都计入局部预条件器。[代码实现](../jaxpolrt/rayleigh_cartesian.py)保留了斜方向瑞利散射的完整局部矩阵块。

两类求解器都缓存路径权重，在线性求解时复用。求导时使用 [JAX 检查点](https://docs.jax.dev/en/latest/gradient-checkpointing.html)，逐方向重算中间光深。瑞利伴随还会按需重新读取每个线段的六个源项分量。设方向数为 $A$、体素数为 $C$、每条射线的填充后线段数为 $L$。这样可避免在反向传播期间保存整张 $A\times C\times L\times6$ 的源项表。显式几何和缓存的标量权重仍占用 $O(ACL)$ 存储，Mueller 辐射场仍有 $4AC$ 个元素。大型开放网格可用 FP64 并设置 `illumination.volume_geometry = "streamed"`，限制每次计算所需的路径存储。

## 配对测量

[资源测试脚本](solver_resources.py)使用 $12^3$ 非均匀云体、10×10 斜视相机和重启长度为 24 的 GMRES，相机峰值光深为 2.86。每一对都与 `4d04013` 的对应算例共用输入和 JAX 0.12.1 CPU FP64 设置。各次测量在共享的 AMD EPYC 9V74 主机上启动独立进程，绑定一个核心。计时会受到其他任务影响。归档分开列出追踪、编译和运行数据。优化版采样后，线性求解辅助函数移至[公共求解模块](../jaxpolrt/_krylov.py)。两份源码的哈希值都保存在报告中。

| 模型、方向数和任务 | 编译 (s) | 预热后中位数 (ms) | XLA 临时内存估计 (MB) | 进程峰值 RSS (MB) |
| --- | --- | --- | --- | --- |
| 瑞利，8，仅正向 | 1.99 → 2.19 | 43.57 → 37.28 | 10.57 → 8.13 | 429 → 435 |
| 瑞利，8，值和梯度 | 3.93 → 3.34 | 82.75 → 71.18 | 53.36 → 13.73 | 527 → 535 |
| 瑞利，32，值和梯度 | 3.77 → 3.77 | 431.88 → 378.68 | 264.41 → 52.68 | 797 → 590 |
| Mueller，8，仅正向 | 2.58 → 3.22 | 51.10 → 53.04 | 19.17 → 18.73 | 481 → 487 |
| Mueller，8，值和梯度 | 3.86 → 3.95 | 101.79 → 102.01 | 40.77 → 25.02 | 587 → 577 |
| Mueller，32，值和梯度 | 6.13 → 5.78 | 785.60 → 817.58 | 187.26 → 104.11 | 749 → 687 |

32 个方向下，瑞利散射临时内存估计降至原来的 1/5.02。较小的算例显示，包含编译的进程峰值 RSS 有时会增加，需要单独测量。32 方向 Mueller 梯度耗时增加约 4%。这项改动的 GPU 分配器峰值仍待实测。

六组对照均通过已有的逐分量 Stokes 和梯度检查。相对各非零 Stokes 分量自身峰值的最大变化不超过 $1.07\times10^{-14}$。相机加权平均信号对吸收、散射和热辐射强度对数缩放的梯度，差异不超过梯度峰值的 $8.75\times10^{-17}$。计时使用的实值 Jones 表产生零 V。独立的 [Mueller 算例](mueller_cartesian.py)与稠密求解对照，检验非零圆偏振及其导数。[瑞利回归](../tests/test_scattering.py)与独立构造的相干矩方程对照。

## 复现

两次都使用 `4d04013` 中的基准脚本。在两份代码检出目录之外运行，分别填入待测软件包的路径并指定不同的输出路径。再用 `--fixture mueller-cartesian` 重复。八方向算例使用 `--polar 2 --azimuth 4 --repeats 7`，分别指定 `--operation forward` 和 `--operation gradient`。用驱动脚本中的 `_compare_cartesian` 比较完整相机数组和梯度向量。

```sh
export PYTHONPATH=/path/to/package-checkout
export OPENBLAS_NUM_THREADS=1 JAX_ENABLE_COMPILATION_CACHE=0
python /path/to/baseline/benchmarks/solver_resources.py \
  --fixture rayleigh-cartesian --size 12 --geometry explicit \
  --polar 4 --azimuth 8 --operation gradient --repeats 4 \
  --linear-solver gmres --krylov-restart 24 --report /tmp/rayleigh32.json
```

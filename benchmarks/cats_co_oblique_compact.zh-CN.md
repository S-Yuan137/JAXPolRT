# M23 · 非 LTE CO 的紧凑斜向弦路径

[English](cats_co_oblique_compact.md) · 简体中文 · [数值报告](results/cats_co_oblique_compact.json) · [显式求积参照](cats_co_oblique.zh-CN.md) · [耦合细化对照](cats_co_refinement.zh-CN.md)

## 几何与传播

在边界开放的均匀笛卡尔网格上，将同一种求积弦平移到不同目标格时，其上游相对单元序列保持一致，直到射线离开网格。每种弦只存一份序列，在 JAX 传播中按目标格分批恢复。目标格在反射后的整数网格坐标为 `b_i`，其归一化上游出界位置为

$$
t_{\rm exit}=\min_{i:a_i>0}\frac{b_i+e_i}{a_i},
$$

其中 $e_i$ 是目标弦的入射面坐标，$a_i$ 是每单位归一化路径在该轴上前进的单元比例。最后一段用当前目标格的实际出界位置截断，包括模板将近乎同时的棱边或顶点交点合并的情况。目标半弦、求积权重和单元内解析积分沿用显式参照。几何单独存方向符号，避免多普勒投影转为低精度时把很小的方向分量舍入为零。

设弦数为 $R$，目标格数为 $V$，最长路径有 $L$ 段，每批 $B$ 个目标。显式索引和段长占用 $O(RVL)$，紧凑几何降至 $O(RL)$，当前批展开需要 $O(BL)$。这些量描述几何存储，材料、辐射场、Krylov 向量和求导另有开销。展开使用固定形状的 JAX 数组，材料导数通过连续传播求得。在基准脚本中用 `--compact` 选择该布局，两种布局共用统计平衡方程和本征辐射相机积分。

## 对照

4³ 与 8³ 算例均使用 0.125 pc CATS 孔径和六个 CO 能级。二阶体积求积在 4³ 上采用 16 个旋转方向，8³ 采用 4 个旋转方向。每行比较都在相同方向、正权重、65 个激发采样、129 个相机谱道和相同材料下重新求解统计平衡。W 为扣除背景的积分亮度，dW/ds 是在丰度乘数 $s=1$ 处的切向导数。布居及其导数也分别核验。8³ 用于扩大存储表示的对照范围，耦合物理的角度和空间收敛需要独立加密。

4³ 和 8³ 的亮度、布居及其导数在两种布局间最大峰值相对偏差分别为 0.0 和 0.0。各算例最大相对速率残差为 3.82e-11。下表记录 JAX 0.12.1 CPU FP64 每个算例一次同步正演与 JVP。每个进程固定在单核，其他工作可同时运行。进程峰值包含编译和运行环境。数据上传与降低到 XLA 的耗时另列在 JSON。

| 网格 / 方向数 | 布局 | 几何 MB | 准备秒 | 编译秒 | 执行秒 | XLA 临时 MB | 进程峰值 MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4³ / 16 | 显式 | 3.111 | 0.314 | 20.05 | 39.77 | 1.001 | 720 |
| 4³ / 16 | 紧凑 | 0.145 | 0.056 | 12.49 | 31.89 | 0.971 | 722 |
| 8³ / 4 | 显式 | 9.639 | 0.432 | 46.86 | 309.54 | 4.771 | 755 |
| 8³ / 4 | 紧凑 | 0.054 | 0.025 | 21.39 | 144.58 | 4.654 | 751 |

## 16³ 几何规模

192 个方向和六阶求积共 48,384 条弦。紧凑路径数组实测为 58.65 MiB，同一离散的显式数组按维度计算为 97.45 GiB。主机几何准备耗时 15.52 秒。16³ 的 CATS 正演加 JVP 在 CPU 编译耗时 12.65 秒，XLA 报告 60.38 MiB 参数和 29.69 MiB 临时空间。该规模只编译，XLA 空间估计和运行峰值需分别解读。

## 复现

在仓库根目录使用 JAX 0.12.1、`test` 和 `prototype` 可选依赖以及[固定版本气体谱表](cats_co_oblique.zh-CN.md#复现)。

```sh
set -e
out=benchmarks/results/local/cats-co-oblique-compact
python -m examples.cats_co_scene --fetch-catalog
python -m benchmarks.cats_co_oblique --model cats --order 2 --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --compact \
  --reference "$out/cats-2.npz" --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --size 8 --angles 4 --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --size 8 --angles 4 --compact \
  --reference "$out/cats-2-8cube-4angles.npz" --output-dir "$out"
python -m benchmarks.cats_co_oblique --geometry-only --order 6 --size 16 --angles 192 --compact --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 6 --size 16 --angles 192 --compact \
  --compile-only --output-dir "$out"
python -m pytest -q tests/test_cats_co_oblique.py
```

在设备上运行时参照 [CUDA 配置](../docs/cuda.zh-CN.md)，并选用独立输出目录。完整 16³ 求解和 CUDA 性能仍待实测。

## 同方向共享谱型与弦分批

同一光子传播方向的各条弦，在同一格使用相同的投影速度、投影速度方差和高斯谱型。令 $a_d$ 表示方向 $d$ 的角权重，$p_{dk}$ 表示其中弦 $k$ 的局部体积概率。把传播结果 $F$ 的求和写为 $\sum_d a_d \sum_k p_{dk} F_{dk}$。所有弦可共享谱型计算，同时各自保留目标弦长及其上游发射、吸收的先后顺序。分组改变浮点求和顺序。谱型覆盖范围只需访问每个方向一次。

JAX 核依次处理方向、谱道批、目标格批和最多四条弦的小批次。通过重算限制反向传播中保留的中间数组。混合方向规则可以复制一条有效弦来填充，填充弦的体积概率为零。一般方向和轴向传播共用目标格积分公式。

以下每项为原紧凑布局到四弦分组布局。JAX 0.12.1、CPU FP64 单核同步执行一次正演和 JVP，其他核有并发任务。耗时和峰值随负载变化。两组积分亮度、布居和丰度导数均通过相同离散的对照。

| 网格 / 原方向数 | 执行秒 | XLA 临时 MB | 进程峰值 GB | 最大相对偏差 |
| --- | --- | --- | --- | --- |
| 4³ / 16 | 26.69 → 39.39 | 0.971 → 2.203 | 0.712 → 1.034 | 6.36e-15 |
| 8³ / 4 | 131.05 → 205.64 | 4.654 → 5.915 | 0.762 → 1.665 | 4.78e-15 |

4³ 六阶分组以原显式六阶为参照，最大峰值相对偏差为 1.86e-14。该次执行用时 311.38 秒，进程峰值 3.38 GB。XLA 临时缓冲区估算值为 2.27 MB。16³、192 方向、六阶只编译，分组几何为 61.90 MB，XLA 临时空间约 32.47 MB。由于两组匹配算例的 CPU 时间及进程峰值均上升，分组仍用 `--grouped` 单独启用。全路径前缀展开超过试验预算，单弦分组和逐谱道系数缓存也未显示 CPU 收益。CUDA 需实测。

独立的 ALI 外推试验在同一核心顺序运行，4³ 算例迭代 38→27 次，首次执行 33.27→27.28 秒。两步历史外推仍用原速率残差验收。此试验只覆盖单一场景，高光深及其他配置仍待验证。

固定点加速参考 [Walker 与 Ni（2011）](https://doi.org/10.1137/10078356X)。

[分组数值与成本报告](results/cats_co_oblique_grouped.json)

沿用上方环境。每个分组解用相同几何和材料单独生成的档案对照。

```sh
set -e
out=benchmarks/results/local/cats-co-oblique-compact
python -m benchmarks.cats_co_oblique --model cats --order 2 --compact --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --compact --grouped \
  --reference "$out/cats-2-compact.npz" --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --size 8 --angles 4 --compact --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 2 --size 8 --angles 4 --compact --grouped \
  --reference "$out/cats-2-8cube-4angles-compact.npz" --output-dir "$out"
python -m benchmarks.cats_co_oblique --model cats --order 6 --size 16 --angles 192 \
  --compact --grouped --compile-only --output-dir "$out"
```

做 CUDA 配对实测时，两种布局均使用同一组命令，设置 `JAX_PLATFORMS=cuda` 和 `XLA_PYTHON_CLIENT_PREALLOCATE=false`，并选用独立输出目录。两次求解可加 `--repeats 2` 记录预热后的同步耗时。后端提供分配器峰值时，档案中的 JSON 元数据会一并记录。

## 紧凑弦的目标格排序

一个批次里只要还有一条射线留在网格中，整批就要计算该步的衰减。原先按 XYZ 顺序分批时，长短路径常混在一起。现在对每条未分组的紧凑弦，先按上式的上游出界距离排列目标格，再把加权结果累加回原来的格点。每条射线内部的段序和角度求和顺序均保持不变。相同出界距离的目标格可以交换次序。每次只需为当前弦的每个格点生成一个排序键。单批或每批仅一个目标格时保留原顺序。分组路径的排序见下文。

以 8³ CATS、4 个旋转方向、二阶求积、每批 64 个目标格为例，共有 112 条弦。每批每个上游段只要有一条射线长度为正就计一步，暂不乘谱线数。按 XYZ 排列需计算 6,296 步，排序后为 4,460 步，减少 29.2%。固定长度的扫描仍会访问空步，但可以跳过衰减计算。排序及写回也有开销，实际收益取决于路径、批大小和后端。

### 与 2f3fd63 的对照

Python 3.12.14，JAX 和 jaxlib 0.12.1，AMD EPYC 9V74 共享主机，CPU FP64，每个进程固定在一个核心。固定布居测试使用 0.125 pc 的 CATS 区域、6 个 CO 能级、65 个激发频率采样点、2.725 K 背景、10⁻⁴ 丰度和 10 K 玻尔兹曼布居。单次扫描返回各格各跃迁的目标弦透射率和入射辐射贡献。JVP 只扰动丰度倍率。计时不包括速率方程求解、谱线覆盖率诊断和相机。

下表给出相同设备输入下，新旧可执行程序轮换先后顺序、各同步热运行六次的中位数。两者均使用未分组的紧凑弦。为控制成本，两种网格采用不同求积阶数，不能据此判断空间收敛。

| 网格 / 方向 / 阶数 | 扫描（秒）改前 → 改后 | 扫描含 JVP（秒）改前 → 改后 | 含 JVP 的 XLA 临时空间（MB）改前 → 改后 |
| --- | --- | --- | --- |
| 8³ / 4 / 2 | 0.858 → 0.663 | 1.352 → 1.045 | 0.885 → 0.887 |
| 16³ / 4 / 1 | 0.448 → 0.322 | 0.752 → 0.565 | 4.518 → 4.534 |

耦合求解采用 8³ 网格、4 个旋转方向、6 个能级、3 个视角和 129 个相机通道。每个进程编译一次，正演加隐式丰度 JVP 共运行三次。首次执行不含编译，另列两次热运行以显示主机波动。

| 阶数 / 版本 | 编译（秒） | 首次执行（秒） | 热运行（秒） | XLA 临时空间（MB） | 进程峰值（MB） |
| --- | --- | --- | --- | --- | --- |
| 1 / 改前 | 15.02 | 3.98 | 4.52, 3.84 | 4.65 | 738 |
| 1 / 改后 | 16.36 | 4.05 | 3.35, 3.25 | 4.66 | 726 |
| 2 / 改前 | 13.86 | 105.75 | 101.77, 120.88 | 4.65 | 786 |
| 2 / 改后 | 15.41 | 78.50 | 85.85, 78.00 | 4.66 | 786 |

一阶和二阶分别迭代 69 和 66 次，改动前后次数相同。最大相对平衡残差低于 4.65e-11，谱线覆盖率与 1 相差不到 5e-16。比较布居、各视角各谱线的积分亮度以及二者的丰度导数，一阶结果完全相同，二阶峰值归一化误差均低于 5e-15。独立相机回放的误差低于 1.4e-15。8³ 一阶紧凑弦重新求解丰度倍率 1±0.001 时，积分亮度和布居导数相对于中心差分的峰值归一化误差分别为 5.76e-7 和 5.53e-7。此项差分使用同一个求解器，独立的 SciPy 检查见下文。

XLA 临时空间是编译器估算，Linux 进程峰值包含编译。CPU 后端没有提供设备分配器峰值。本次没有测量 CUDA 或 16³、192 方向、六阶求积的执行时间。

### 复现

按上文命令取得固定版本的谱线表。新旧版本使用各自的检出目录和输出目录。对旧版本进行固定布居对照时，只需将新版的 `benchmarks/cats_co_oblique_sweep.py` 复制到 2f3fd63 对应位置。两版绑定相同 CPU 核心。独立命令分别报告转换为中间表示、编译、首次执行和每次热运行的时间。加入 `--compare` 可在同一进程中逐格比较分组和未分组结果，单独测量内存时请分进程运行。

```sh
export JAX_PLATFORMS=cpu
python -m benchmarks.cats_co_oblique_sweep --size 8 --angles 4 --order 2 --repeats 6
python -m benchmarks.cats_co_oblique_sweep --size 8 --angles 4 --order 2 --jvp --repeats 6
python -m benchmarks.cats_co_oblique_sweep --size 16 --angles 4 --order 1 --jvp --repeats 6
out=benchmarks/results/local/compact-order
for order in 1 2
do
  python -m benchmarks.cats_co_oblique --model cats --size 8 --angles 4 \
    --order "$order" --compact --repeats 2 --output-dir "$out"
done
# 在新版本上验证时，几何参数要与生成存档时保持一致。
python -m benchmarks.cats_co_oblique --model cats --size 8 --angles 4 \
  --order 1 --compact --verify --output-dir "$out"
python -m pytest -q tests/test_cats_co_oblique.py tests/test_cats_co_oblique_sweep.py
```

### 独立边界与导数检查

教程命令使用自身的中心射线。此项单独检查在气体区域六个面各加一层透明单元，保持物理孔径和像素位置不变。比较原生 IQUV 和仅作用于气体的丰度 JVP，并验证外围空射线返回入射背景。标量模型仅有 I 非零。独立的 M23 SciPy 求解器和相机在 4³、三个能级、双倍丰度下重新求解，峰值光深为 36.03–89.33。添加透明层后，原生数据和导数的最大绝对变化均不超过 8.02e-32（SI）。相对步长分别为 0.002 和 0.001 时，积分亮度 JVP 的峰值归一化误差为 2.12e-6 和 5.30e-7，布居 JVP 的误差为 1.86e-6 和 4.66e-7。所有比较均固定离散网格。

```sh
python -m examples.cats_co_scene --fetch-catalog
jaxpolrt forward --config examples/cats_co.toml \
  --set lines.co.levels=3 --set lines.co.abundance_per_h2=2e-4 \
  --set lines.co.nonlocal_excitation.polar_order=4 \
  --set lines.co.nonlocal_excitation.azimuth_count=4 \
  --set lines.co.nonlocal_excitation.channels=65 \
  --set lines.co.nonlocal_excitation.tolerance=1e-10 \
  --set 'run.output="../build/cats_co/double.npz"'
python -m benchmarks.cats_co_collar --products build/cats_co/double.npz
python -m pytest -q tests/test_cats_co_collar.py
```

## 同方向共享排序与射线批次上限

[实测数据及输入哈希](results/cats_co_grouped_order.json)

对同方向各条弦在反射坐标中的入口位置逐分量取最大值，代入上游出界公式，得到每条弦出界距离的共同上界。每个方向只需按此上界排序一次。每条弦仍用原来的入口、路径和权重，累加时恢复 XYZ 格点顺序。

过去每条弦各占一个完整目标批次。现在每个目标格与弦的组合占用一条射线，`ray_batch_size=64` 时四条弦共用 16 个目标格。8³、16 方向、二阶求积包含 1,082,884 个有效上游段。只要某一步有一条射线有效就计入整批计算量，原顺序需处理 2,101,248 个位置，仅排序为 1,381,888 个，排序并限制批大小后为 1,241,408 个。

六能级 CATS 耦合求解每格 448 条弦，含三视角相机和隐式丰度 JVP。JAX 0.12.1 CPU FP64，固定在 EPYC 9V74 单核，各行独立进程。共享主机负载有变化，最后一行在工作区重启后完成。

| 分组 8³ / 16 / 2 | 编译秒数 | 首次秒数 | 同步热运行秒数 | XLA 临时空间 MB | 进程峰值 MB |
| --- | --- | --- | --- | --- | --- |
| bb50aeb | 16.03 | 613.21 | 650.07, 565.81 | 5.94 | 4295 |
| 共享排序 | 17.92 | 430.29 | 421.23, 391.52 | 5.95 | 4160 |
| 共享排序并限制射线数 | 17.41 | 336.96 | 329.45, 310.95 | 4.72 | 740 |

三次均迭代 61 步，平衡残差低于 4.04e-11，谱线覆盖率与 1 相差不到 4e-15。最终布居、积分亮度和二者的导数相对原版及未分组解的峰值归一化差异均低于 6.6e-15。未分组解在丰度倍率 1±0.001 重新求解后，积分亮度和布居的导数相对误差分别为 5.10e-7 和 5.22e-7。

固定布居含 JVP 的两次同步热运行交替执行新旧版本。平均耗时在 8³ / 192 / 2 从 88.77 降至 56.41 秒，8³ / 4 / 6 从 14.26 降至 10.86 秒，16³ / 4 / 2 从 23.05 降至 15.97 秒。分组方式仍未稳定快于普通紧凑布局。未测 CUDA 和设备分配器峰值。

精度仍未达标。以未分组 8³ / 16 / 2 为终点，每次只改变一个参数，统一到 4×4 像素。方向从 4 增至 16、阶数从 1 增至 2、网格从 4³ 增至 8³ 时，丰度响应最大相对变化分别为 6.64%、8.73%、23.79%，均超过 3% 目标。

各版本使用不同输出目录。先计算未分组解供分组对照，最后一条命令重新求解四次以核验未分组导数。

```sh
python -m examples.cats_co_scene --fetch-catalog
python -m benchmarks.cats_co_oblique_sweep --grouped --size 8 --angles 192 --order 2 --jvp --repeats 2
out=benchmarks/results/local/grouped-order
run_co() {
  python -m benchmarks.cats_co_oblique --model cats --compact --size 8 \
    --angles 16 --order 2 --output-dir "$out" "$@"
}
run_co
run_co --grouped --repeats 2 --reference "$out/cats-2-8cube-16angles-compact.npz"
run_co --verify
```

# M23 · 非 LTE CO 的紧凑斜向弦路径

[English](cats_co_oblique_compact.md) · 简体中文 · [数值报告](results/cats_co_oblique_compact.json) · [显式求积参照](cats_co_oblique.zh-CN.md)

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

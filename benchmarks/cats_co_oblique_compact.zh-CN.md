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

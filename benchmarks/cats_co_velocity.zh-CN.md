# M23 · 速度结构、光深与丰度响应

简体中文 · [English](cats_co_velocity.md) · [数值记录](results/cats_co_velocity.json) · [光深与气体加密](cats_co_depth.zh-CN.md)

## 公开参考案例如何选规模

| 软件与案例 | 物理网格 | 检验或应用 |
| --- | --- | --- |
| RADMC-3D，热边界 | 32³ | 六个 100 K 热壁使尘埃趋于 100 K，设置 $10^6$ 个热蒙特卡洛包。示例提供绘图对照。[设置](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_simple_1_thermbc/problem_setup.py#L22-L28) · [说明](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_simple_1_thermbc/README#L17-L32) |
| RADMC-3D，窄线与速度梯度 | 16³ | 切换 `doppcatch`，比较漏掉亮线与亮度达到 Planck 饱和的图像。[设置](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_3/problem_setup.py#L15-L32) · [说明](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_3/README#L1-L21) |
| RADMC-3D，旋转 CO 云 | 64³ | 给定 50 K，按 LTE 渲染谱线。[设置](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/problem_setup.py#L15-L32) · [说明](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/README) |
| POLARIS，自动比较脚本 | 11、49,012、202,501 个球坐标单元 | 空球、恒星散射和再发射等四项使用 255² 探测器。再发射球按波长比较积分通量，阈值为 0.1%。[测试入口](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/ci/test.sh#L19-L29) · [网格总数公式](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GridSpherical.cpp#L237) · [通量检查](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/projects/test/reemission_sphere/compare.py#L150-L173) |
| POLARIS + ZRAD，CN Zeeman | 128³、256³ | 两个不同原恒星包层的 LTE 应用，256² 探测器，169 谱道。[Mazzei 等，`3](https://arxiv.org/pdf/2312.00884#page=3) |
| LOC，非局域 NH₃ | 101 个一维壳层、三维 64³、两层八叉树加密 | 激发温度相差在 5% 以内，均匀网格在激发温度变化最快处偏差较大，中心光谱峰值相差在 1% 以内。[Juvela，`3.2](https://doi.org/10.1051/0004-6361/202039456) |

这些是固定版本的公开案例。RADMC-3D 上述项目是演示程序。POLARIS 这四个测试由仓库脚本运行，所查版本中 GitLab 标记为允许失败，GitHub 对应步骤被注释。当前任何线上必需检查的状态需另行核实。POLARIS 的两个 Zeeman 网格对应不同对象，无法组成同一云的加密序列。[GitLab 配置](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/.gitlab-ci.yml#L5-L16) · [GitHub 配置](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/.github/workflows/ci.yml#L27-L28)

JAXPolRT 已在原生 64³ CATS 上比较过 RADMC-3D 的两条 CO 谱线和三视角。六个谱线数据立方体在相同布居和线宽下相差不超过峰值的 $2.09\times10^{-5}$。那组布居来自局域逃逸概率。M23 的全三维非局域布居和丰度导数验证另有规模限制。[已有 64³ 对照](milestones.zh-CN.md) · [M23 实跑与编译规模](cats_co_scale.zh-CN.md)

## 等温 LTE 的化简

对同一射线，令 $S_\nu$ 恒定，$t_\nu$ 是基准光深。丰度倍数 $s$ 同时缩放发射和消光。亮度对背景的对比及单位丰度处的导数为

$$
I_\nu(s)-I_{\nu,\mathrm{bg}}=(S_\nu-I_{\nu,\mathrm{bg}})(1-e^{-s t_\nu}),\qquad
\left.\frac{\partial I_\nu}{\partial s}\right|_1=(S_\nu-I_{\nu,\mathrm{bg}})t_\nu e^{-t_\nu}.
$$

同一射线内，每格线型可先相加得到 $t_\nu$。本例温度与微湍宽固定，因此速度线型是密度加权离散速度分布与同一高斯的卷积。用 $K$ 点正权高斯求积替代 64 个速度分量。由对角速度算子的 Lanczos 三对角化得到节点，再用 Jacobi 矩阵特征分解得到权重。标准化后核对 0 到 $2K-1$ 阶矩，最大允许偏差为每条射线总权重的 $10^{-10}$。矩相符仍需用光谱验证。算法依据 [Golub 与 Welsch（1969）](https://doi.org/10.1090/S0025-5718-69-99647-1)。

跨射线时，像素面积平均透射率为 $\langle e^{-s t_\nu}\rangle$。由 Jensen 不等式，它大于等于 $e^{-s\langle t_\nu\rangle}$。当 $S_\nu>I_{\nu,\mathrm{bg}}$，平均光深后渲染会高估亮度。丰度响应 $\langle t_\nu e^{-t_\nu}\rangle$ 的曲率在 $t_\nu=2$ 变号，误差没有统一方向。这解释了为何保持质量和速度矩，也可能严重误算响应。基准逐谱道核对了亮度不等式。

对于已有光滑速度剪切的输入，RADMC-3D 会检查可能跳过的共振位置，再对形式积分做局部细分。其默认设置要求每子步速度变化不超过局部本征线宽的 0.2 倍。若格内速度随深度线性变化且线宽固定，则还可以直接使用两端高斯累积分布之差除以速度跨度，消去这类深度积分误差。未分辨的横向差异仍需按射线面积处理。[RADMC-3D Doppler catching](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/manual/sphinx/lineradtrans.rst#L1453-L1506)

## 同一视场的数值核对

原生 64³ CATS 固定 0.5 pc 视场、10 K、2.725 K 背景、85 m/s 微湍速度标准差、两条 CO 线与 129 谱道。三个坐标轴的最大光深介于 98 和 227。对照使用全部 64 个速度分量，先计算各原生射线的出射光谱，再按面积聚合。$W$ 和 $dW/ds$ 汇集到共同 16² 像素。下表按各自图峰值归一化最大误差，取两条线、三个方向的最坏值。谱图立方体保留原生 64² 射线及全部谱道。[CATS 来源](../examples/data/README.md#cats-cho-eno-crop)

| 每条原生射线的速度节点 | 积分亮度均值偏差 | 积分亮度导数误差 | 逐谱道亮度误差 | 逐谱道导数误差 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.214% | 7.433% | 13.554% | 52.205% |
| 6 | 0.00335% | 0.950% | 0.776% | 4.709% |
| 8 | 0.000047% | 0.049% | 0.053% | 0.338% |
| 12 | 0.000000052% | 0.000076% | 0.000172% | 0.001158% |

第一列误差为各图均值的相对差。32³ 的整格高斯模型给出 **16.79%** 的积分亮度导数偏差。把每块内各条射线的精确光深平均再渲染，偏差是 **8.56%**。沿深度每两格合并、保留全部横向射线，偏差降到 **2.99%**。沿深度每四格合并时，即使保留全部横向射线，仍有 **21.14%** 的导数偏差。

另在 0.125 pc 的 M23 裁剪块上，使用粗模型保存的非 LTE 布居和布居切向量，在同一 16³ 网格仅替换消光与发射中的柱密度线型。以下以已重新求解的细模型为分母，百分数为积分亮度导数的峰值归一化误差。原来的 M23 加密指标以粗模型为分母。

| 模型气体变化 | 整格高斯 | 整格精确线型混合 | 各子射线高斯 | 各子射线精确线型混合 |
| --- | ---: | ---: | ---: | ---: |
| CATS 4³ → 8³ | 24.09% | 12.31% | 11.24% | 5.62% |
| CATS 8³ → 16³ | 7.60% | 5.25% | 2.48% | 2.50% |
| 平滑云 8³ → 16³ | 0.78% | 0.78% | 0.78% | 0.78% |

子射线沿深度分组，组内替换线型时仍保留各深度格原有的布居及其响应。这些是给定细网格数据的相机诊断。真正的粗输入只有低阶矩时，无法恢复横向与纵向速度的分布。LTE 节点试验衡量的是谱线计算所用速度项数，尚无大规模 CPU 或 GPU 加速结论。

## 源函数变化时，深度次序必须保留

若 A 在 B 前方，交换两个恒定源函数层会给出

$$
I_{AB}(s)-I_{BA}(s)
=(S_A-S_B)(1-e^{-s\tau_A})(1-e^{-s\tau_B})e^{-sF},
$$

其中 $F$ 为两层前方的光深。两种次序的总透射率相同。亮度差仍会在光学厚且源函数差异大时接近 $(S_A-S_B)e^{-sF}$。[回归测试](../tests/test_cats_co_skin.py)同时比较该式、解析求导和 JAX JVP。

该式还能推广到可用于加密的误差界。令区间内基准光深 $t\in[0,h]$ 从近侧向里增加，$F$ 为前景的基准光深，$\bar S=h^{-1}\int_0^h S(t)\,dt$。假设源函数固定且有界，消光为正，丰度均匀缩放区间及前景的消光和发射。若真实和合并解共享同一总光深，则合并对出射强度和丰度导数的误差为

$$
E=e^{-F}\int_0^h e^{-t}(S-\bar S)\,dt,\qquad
E'=e^{-F}\int_0^h e^{-t}(1-F-t)(S-\bar S)\,dt.
$$

这里 $E$ 为真实减合并。由于 $(S-\bar S)$ 的积分为零，对任意一个权重 $w$，有

$$
|E_w|\le e^{-F}\frac{h}{4}\operatorname{osc}(S)\operatorname{osc}(w).
$$

$\operatorname{osc}$ 是区间最大值减最小值。这个界来自有界变量协方差的不等式。导数权重的极值在区间端点以及落入区间的 $t=2-F$。在源函数变化快且对出射有贡献的区间，误差界会收紧所容许的步长。这为试分提供了与物理直接相关的指标。这里的界要求准确的光深和光深加权平均源函数。三维非 LTE 中还须计入布居对辐射场的响应，以及离散导致的光深变化。

该推导也提示了节省运算的方向。对同一条射线，单元响应写为 $I_{\rm out}=T I_{\rm in}+E_{\rm cell}$。有序组合 $(T_2,E_2)\circ(T_1,E_1)=(T_2T_1,E_2+T_2E_1)$ 满足结合律，可在一次扫描中复用共享上游路径。目标格平均强度还需在沿线累积并按覆盖体积加权。若要用共享射线替代当前逐目标弦，必须单独验证新的角度与空间求积，特别是擦边射线和非 LTE 布居响应。LOC 的射线追踪提供了这种复用的实例。[Juvela，`2.2](https://arxiv.org/abs/2009.12609)

## 复现

使用固定 CO 目录及上轮保留的 M23 中心弦和气体分辨率档案。若原生 64³ 裁剪尚未准备，用 `python -m benchmarks.fetch_cats --size 64 --output build/cats64.npz` 从校验过的 FITS 输入制作。裁剪为原始数据的 `[96:160)`，三轴相同。

```sh
python -m examples.cats_co_scene --fetch-catalog
python -m benchmarks.cats_co_velocity \
  --crop build/cats64.npz \
  --depth-dir benchmarks/results/local/cats-co-depth \
  --output benchmarks/results/local/cats_co_velocity.json
python -m pytest -q tests/test_cats_co_skin.py
```

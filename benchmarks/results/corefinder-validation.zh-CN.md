# CoreFinder 正向计算验证与图像诊断

[English](corefinder-validation.md) · 简体中文

归档算例计算 CoreFinder 完整的 $135\times189\times90$ 长方体，网格间距为 0.005 pc，包含两个尘埃频段和 1667.359 MHz 的 LTE OH 谱线。初始正向验证使用 49 个频谱通道，成图使用 385 个通道。教程列出固定版本的输入、校验和、物理假设以及成图命令。[重现图像](../../docs/tutorials/corefinder-cloud.zh-CN.md) · [示例配置](../../examples/corefinder_forward.toml)

## 独立传播与单位

默认计算得到的尘埃 IQUV 形状为 `(2, 135, 189, 4)`，OH IQUV 的形状为 `(49, 135, 189, 4)`。选取 16 条射线，穿过全部 90 个深度单元独立积分后，尘埃和 OH 的最大差值分别为 $4.20\times10^{-13}$ 和 $7.02\times10^{-14}$，取各非零 Stokes 分量的峰值归一化。沿 16 条采样射线使用 g–cm–s CGS 独立积分尘埃传输，并把出射强度转回 SI，最大差异为峰值的 $2.35\times10^{-13}$。另有双层解析测试，从两个相反视角检查传播顺序、速度符号及圆偏振分量的正负。

## 频率精度

在 OH 1667 MHz 附近，相邻的 FP32 绝对频率间隔为 128 Hz，而 14.4 μG 磁场对应的单侧 Zeeman 位移约为 14.1 Hz。固定使用 49 个通道时，原先用 FP32 绝对频率求出的结果与 FP64 的差异达到 Stokes V 峰值的 19.4%。改用原生频差后，FP32 差异为 FP64 峰值的 $3.58\times10^{-6}$。两种 FP64 实现的差异在 V 峰值的 $2.75\times10^{-10}$ 以内。当前示例仍使用 FP64。在间隔为 69.5 Hz 的 385 通道网格上，两种 FP64 实现之间拟合 $B_\mathrm{los}$ 的绝对差中位数为 $6.02\times10^{-11}$ μG。[频差计算](../../docs/forward.zh-CN.md#unit-conversion-and-precision)

## 通道加密与图像解释

385 通道计算为全部 25,515 条视线提供有效拟合。在该无噪声算例中，Zeeman 有效场与模拟中的柱质量加权磁场的绝对差中位数为 0.64 μG，V 相对残差的中位数为 10.3%。场强差异反映频谱拟合相对于柱诊断量的表现。将 385 通道减至 193 时，拟合磁场绝对变化的中位数为 0.12 μG。保留 49 通道时，该差异为 2.33 μG。[尘埃偏振图](corefinder_dust_polarization.png) · [Zeeman 图](corefinder_zeeman.png) · [图统计](corefinder_maps_report.json)

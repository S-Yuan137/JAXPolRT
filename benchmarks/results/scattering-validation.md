# Scattering accuracy and path-storage validation

English · [简体中文](scattering-validation.zh-CN.md)

## High-precision slab comparison

An accepted equation residual measures the accuracy of the assembled linear problem. The accuracy of a small physical derivative also depends on cancellation when assembling $\delta b-\delta A\,x$ and on the conditioning of the operator. In a nine-layer slab with total optical depth $10^5$ and scattering albedo $1-10^{-10}$, the original moment operator has condition number about $1.58\times10^5$. A 76-digit calculation of the same discrete moment equations gives an additive single-cell scattering response with norm $4.95\times10^{-13}$. The previous FP64 implementation returned a JVP with norm $3.42\times10^{-12}$ and absolute error $2.92\times10^{-12}$, despite a primal residual of $3.12\times10^{-12}$ and a primal relative error of $2.93\times10^{-12}$. Its projected adjoint was $4.20\times10^{-12}$.

The isotropic entries of $I-PR$ almost vanish for Gauss–Legendre quadrature. Compensated summation and fused multiply-add preserve the defect of the supplied binary ordinates. This defect affects the very weak response in the fixed audit and is included in the independent Decimal reference. At the original thresholds the revised slab has a relative JVP error of $2.94\times10^{-6}$ and a projected VJP error of $2.86\times10^{-11}$. The original dense FP64 derivative differs from the Decimal reference by 70.7% and remains visible as a failed comparison. These results measure the derivative of the specified discrete slab. Spatial and angular refinement are separate physical accuracy checks. [Audit driver](../scattering_decimal_audit.py) · [Audit report](scattering_decimal_report.json) · [Original failing report](https://github.com/S-Yuan137/JAXPolRT/blob/d3dbbbf1697ec4033bb7ac04e7a363917db66ff4/docs/scattering_decimal_report.json)

The current whole-workflow regression includes thermal equilibrium at optical depth 180 and albedo 0.999, its temperature response, and additive single-cell scattering. The existing independent slab and Cartesian cylinder comparisons cover their recorded optical depths and discretizations. Spatial and angular refinement remain necessary even when all linear solves converge. [Original scattering benchmarks](../milestones.md#self-consistent-rayleigh-slab)

## CPU timing and memory

For the extreme nine-cell fixture, the CPU resource comparison used one logical core and 15 synchronized warm calls per operation. The revised formulation costs about 29 μs more for a warm forward call and 37 μs more for a warm value-and-gradient call in this measurement. Its forward and value-and-gradient compilation took 1.74 s and 2.61 s, down from 2.66 s and 3.51 s in the baseline. Peak process RSS rose from 359 to 375 MB for the forward worker and from 417 to 429 MB for the gradient worker. These measurements apply to this slab and include the JAX runtime in RSS. [Benchmark driver](../solver_resources.py) · [CPU measurements](rayleigh_resources_cpu.json)

## Padded and streamed paths

The existing $12\times18\times12$ cylinder at 128 directions stores 147,308,544 bytes of paths. These figures describe explicit geometry arrays and do not estimate measured accelerator memory.

### Streamed geometry comparison

A scalar formal-transport experiment on a $24^3$ grid, 24 directions and blocks of 2,048 target cells compares streamed geometry with the padded paths using the same material fields. Padded paths occupy 191,102,976 bytes. The largest streamed block occupies 1,179,648 bytes, and the maximum absolute difference in transported intensity is $2.22\times10^{-16}$ in the experiment's intensity units. These measurements cover geometry arrays and scalar formal integration. The Cartesian Rayleigh moment solve and its adjoint use the padded implementation.

```sh
mkdir -p benchmarks/results/local
python benchmarks/scattering_storage.py --report benchmarks/results/local/scattering_streaming_report.json
```

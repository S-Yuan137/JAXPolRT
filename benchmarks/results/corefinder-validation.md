# CoreFinder forward validation and map diagnostics

English · [简体中文](corefinder-validation.zh-CN.md)

The archived case renders the full $135\times189\times90$ CoreFinder cuboid with 0.005 pc cells, two dust bands and LTE OH at 1667.359 MHz. The original forward run used 49 spectral channels. The map run used 385. The tutorial provides the pinned input, checksum, physical assumptions and commands for the maps. [Reproduce the maps](../../docs/tutorials/corefinder-cloud.md) · [Example configuration](../../examples/corefinder_forward.toml)

## Independent propagation and units

The default run yields dust IQUV with shape `(2, 135, 189, 4)` and OH IQUV with shape `(49, 135, 189, 4)`. Independent transfer on 16 sampled rays through all 90 depth cells gives maximum differences of $4.20\times10^{-13}$ in dust and $7.02\times10^{-14}$ in OH, normalized by the peak of each nonzero Stokes component. Independently integrating the dust transfer in g–cm–s CGS along 16 sampled rays and converting the emergent intensity back to SI gives a maximum difference of $2.35\times10^{-13}$ of peak. A separate two-layer analytic test checks propagation order, velocity sign and signed circular components from opposite views.

## Frequency precision

Near OH 1667 MHz, adjacent FP32 absolute frequencies are 128 Hz apart, while a 14.4 μG field gives a one-sided Zeeman shift of about 14.1 Hz. With sampling fixed to 49 channels, the earlier absolute-frequency FP32 implementation differed from FP64 by 19.4% of peak Stokes V. Using native offsets lowers that difference to $3.58\times10^{-6}$ of the FP64 peak. The two FP64 implementations agree within $2.75\times10^{-10}$ of peak V. The current example still runs in FP64. On the 385-channel grid with 69.5 Hz spacing, the median absolute difference in fitted $B_\mathrm{los}$ between the two FP64 implementations is $6.02\times10^{-11}$ μG. [Detuning calculation](../../docs/forward.md#unit-conversion-and-precision)

## Channel refinement and map interpretation

The 385-channel run gives valid fits for all 25,515 sightlines. In this noiseless case, the effective Zeeman field and the column mass-weighted simulation field differ by a median of 0.64 μG in absolute value, and the median relative V residual is 10.3%. The field difference measures the behavior of the spectral fit relative to the column diagnostic. With 193 of the 385 channels retained, the median absolute change in the fitted field per sightline is 0.12 μG. With 49 channels retained, it is 2.33 μG. [Dust polarization figure](corefinder_dust_polarization.png) · [Zeeman figure](corefinder_zeeman.png) · [Map statistics](corefinder_maps_report.json)

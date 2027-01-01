# Top-hat OH weak-field diagnostic

Follow [CoreFinder preparation](core_resolution.md), then run from the checkout:

```sh
export JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. JAX_PLATFORMS=cpu
python benchmarks/core_resolution.py scene 32 1 8 0 16
python benchmarks/receiver_fit.py scene
```

The [Python API](../docs/forward.md#weak-field-fits-to-finite-channels)
fits a signed B and leakage jointly. For a uniform +1 μG receding
field, 6 K LTE slab and leakage +0.003 I, we used the pinned OH main
lines, 15 m/s micro width and velocity edges −600, −360, −200, 0,
200, 335, 600 m/s. The single-ray GL16 means agree with independent
ordered SciPy GL48 transfer within 1e−8 of each I and V peak. The
edge template uses that reference at the exact boundaries. Peak
optical depths reach 2.24 and 4.04. Fitted μG:

| line | centre velocity (m/s) | means as points | edge template |
|---|---:|---:|---:|
|1665|100|1.128|0.999995|
|1665|0|1.746|1.000003|
|1667|100|1.402|1.000001|
|1667|0|1.516|1.000001|

The second stage reuses the 16² GL8 receiver and evaluates the same
beam on a separate native grid containing every edge at 5 m/s spacing.
Across the central 4×4 pixels, median B changes from 16.89 to 15.41 μG
(1665) and 17.00 to 15.43 μG (1667). Median residual RMS divided by
V RMS drops from 37.4% to 17.1% and 35.1% to 17.3%. All fits passed
the rank checks. Substantial mismatch remains with spatially varying
velocity, opacity and field. Neither the fitted value nor a change in
its sign establishes a volume average or a physical field reversal.
The test assumes model edge information and does not infer it from data.

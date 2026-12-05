# Run with NVIDIA CUDA

English · [简体中文](cuda.zh-CN.md)

On a Linux machine with an NVIDIA GPU, choose the CUDA extra supported by your GPU and driver. Both extras use JAX 0.12.1. Install either `cuda12` or `cuda13` in the Python environment that will run JAXPolRT. [JAX hardware and driver requirements](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)

```sh
python -m pip install -e '.[cuda12]'
python -m examples.cats_scene
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 JAX_DEFAULT_MATMUL_PRECISION=highest \
  jaxpolrt forward --config examples/cats_forward.toml
```

`JAX_PLATFORMS=cuda` requires CUDA initialization. The same TOML and Python interfaces serve CPU and CUDA. The calculation can use CUDA arrays for the continuous physical fields, while catalog parsing, fixed camera preparation, and NPZ input and output use the host. FP64 is the default workflow precision. `JAX_DEFAULT_MATMUL_PRECISION=highest` is also used by the GPU regression driver, including cases that use FP32. [TOML settings and Python interfaces](forward.md)

## Verify a CUDA host

Run from a repository checkout on the intended GPU. `--probe-only` checks that a compiled FP64 computation executes on CUDA and records the device and JAX version. The full command runs the numerical regression tests, strict scientific stress cases, and independent scattering, camera and visibility comparisons. It uses the same scientific tolerances as the CPU checks and writes each available report under `benchmarks/results/local/cuda/`. [Scientific reference cases](../benchmarks/README.md)

```sh
python -m pip install -e '.[cuda12,test,prototype]'
python benchmarks/cuda_regression.py --probe-only
python benchmarks/cuda_regression.py
```

For GitHub Actions, **CUDA numerical regression** is a manual workflow. Provide the label of a provisioned NVIDIA Linux runner and choose its CUDA runtime. GitHub requires the dispatch workflow to exist on the default branch before it can run from Actions. For an experimental branch, the same driver runs directly on a CUDA host from that checkout. Use the resulting reports to establish which workloads and derivatives pass on the selected hardware. [CUDA workflow](../.github/workflows/cuda-regression.yml)

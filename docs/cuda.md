# Run with NVIDIA CUDA

English · [简体中文](cuda.zh-CN.md)

On a Linux machine with an NVIDIA GPU, choose the CUDA extra supported by your GPU and driver. Both extras use JAX 0.12.1. Install either `cuda12` or `cuda13` in the Python environment that will run JAXPolRT. [JAX hardware and driver requirements](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)

```sh
python -m pip install 'JAXPolRT[cuda12]'
JAX_PLATFORMS=cuda python -c 'import jax; print(jax.devices())'
```

For CUDA 13, substitute `JAXPolRT[cuda13]`. To render the CATS crop, [get the examples for your installed version](../README.md#get-the-examples) and run from the repository root.

```sh
python -m examples.cats_scene
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 JAX_DEFAULT_MATMUL_PRECISION=highest \
  jaxpolrt forward --config examples/cats_forward.toml
```

`JAX_PLATFORMS=cuda` requires CUDA initialization. The same TOML and Python interfaces serve CPU and CUDA. The calculation can use CUDA arrays for the continuous physical fields, while catalog parsing, fixed camera preparation, and NPZ input and output use the host. FP64 is the default workflow precision. `JAX_DEFAULT_MATMUL_PRECISION=highest` is used by the main GPU regression suite. [TOML settings and Python interfaces](forward.md)

CUDA regression also runs an FP32 check in a fresh process with x64 disabled and no global matrix precision override. The scientific reference comparisons retain FP64.

## Verify a CUDA host

Run from a repository checkout on the intended GPU. `--probe-only` checks that a compiled FP64 computation executes on CUDA and records the device and JAX version. The full command runs the numerical regression tests, strict scientific stress cases, and independent scattering, camera and visibility comparisons. It uses the same scientific tolerances as the CPU checks and writes each available report under `benchmarks/results/local/cuda/`. [Scientific reference cases](../benchmarks/README.md)

```sh
python -m pip install -e '.[cuda12,test,prototype]'
python benchmarks/cuda_regression.py --probe-only
python benchmarks/cuda_regression.py
```

The standalone driver and manual GPU workflow check the full-Stokes Mueller reference with source iteration and the oblique sweep. Look for `mueller-source.json` and `mueller-sweep.json` alongside the default report. The same independent reference tests nonzero V with a spatially restricted basis in `mueller-restricted.json` and nine angular modes per cell in `mueller-angular.json`. For the optically thick case, `mueller-thick.json` compares forward, tangent and adjoint solutions with a dense system, including diffusion preconditioning alone and with four angular modes. Some runs deliberately exhaust the iteration budget. The `invalidated` lists identify which outputs the solver rejected.

For GitHub Actions, **CUDA numerical regression** is a manual workflow. Provide the label of a provisioned NVIDIA Linux runner and choose its CUDA runtime. GitHub requires the dispatch workflow to exist on the default branch before it can run from Actions. For an experimental branch, the same driver runs directly on a CUDA host from that checkout. Use the resulting reports to establish which workloads and derivatives pass on the selected hardware. [CUDA workflow](../.github/workflows/cuda-regression.yml)

For M23 CO, time the LTE camera, one radiation update and the full non-local solve separately. Start with a 32³ cost probe. [Grid size, accuracy and hardware costs](../benchmarks/cats_co_scale.md)

## Collect paired CPU and GPU results

To test the latest `extreme` commit on a large card such as an RTX 4090, activate the environment above and run the following from the checkout. Use `laptop` in place of `large` for a smaller card.

```sh
git switch extreme && git pull --ff-only && bash benchmarks/cuda_followup.sh large
```

The [script](../benchmarks/cuda_followup.sh) exports the local Git commit into a temporary directory, checks the imported package path and JAX version, and runs the benchmarks there. A later pull leaves a running test on its original revision. Local edits and untracked files are excluded from the snapshot. Both profiles disable JAX preallocation and download three pinned catalogs with SHA-256 verification.

- `laptop` runs the full regression, independent Mueller references including nonzero V, six-level CO, strong-field CN and paired 12³ scattering gradients. The 8³ Mueller case compares explicit, streamed and sweep geometries with eight oblique directions, checking the Stokes images and derivatives across CPU and CUDA.
- `large` also compares the 14³ sweep with streamed GMRES at 32 angles, measures three streamed solvers at 14³, 24³ and 32³, compares the complete 24³ CO spectral images and gradients, and measures CN resource use.

The following Mueller comparisons appear under `resources/`. Both profiles check the 8³ and 12³ cases across CPU and CUDA and compare the solvers on each device.

| Profile | Scene | Reports to compare |
| --- | --- | --- |
| Both | 8³ scattering core | Compare `core-8-restricted-*` and `core-8-camera-*` separately with `core-8-full-*`. |
| Both | 8³ dense cloud, eight directions | `mueller-8-sweep-*` and `rank-8-*` use the full basis and nine angular modes respectively, both at restart 24. |
| Both | 12³ thick cloud, six axes, cell optical depth 4–8 along y | `thick-12-isotropic-*` and `thick-12-diffusion-*` compare local and spatial preconditioning at restart 8. |
| `large` | 20³, 32 directions, CUDA only | Repeat the three core runs as `core-20-{full,restricted,camera}-cuda`. For the dense cloud, compare `dense-20-cuda` with `rank-20-cuda` at restart 24 and `short-20-cuda` with the full basis at restart 4. |

In the scattering core runs, `full` solves on the whole grid. Both `restricted` and `camera` set `mueller_active_cells` to the exact number of scattering cells. Only `camera` sets `mueller_camera_only` to true. Compare these last two runs to measure how the camera-only path affects memory at fixed support. The surrounding cells still absorb and emit.

Each resource run times the image and gradient together. Compare the median of five synchronized warm runs separately from compilation. The Mueller checks cover all four Stokes images and derivatives of a scalar signal with respect to global log scales for absorption, scattering and thermal emission. Reducing the GMRES basis alone leaves the full angular solution in memory. Check measured allocator peaks on the target card alongside the compiler's temporary buffer estimates.

The archive name includes the profile and the first 12 characters of the tested commit. Review the archive before sharing it. No files are uploaded automatically. Check `status.tsv` for individual exit codes and `resources/parity.json` for numerical comparisons. A failed CUDA probe stops device testing. Other independent jobs continue after failures, and the command returns a nonzero exit code for an incomplete or failed run.

A pinned host staging failure during the probe concerns host memory used for transfers. Check host and device memory separately. Inspect `allocator_peak_first_observed_at` and `allocator_peak_grew_during_execution` in each resource report. A cumulative peak already reached at compilation leaves the isolated execution peak unknown. The one-second device samples cover all processes and can miss brief peaks. For a single benchmark use `--arrays /tmp/run.npz` with [solver_resources.py](../benchmarks/solver_resources.py) to save available full arrays after timing, including weak spectral components.

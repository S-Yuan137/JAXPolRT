# Extreme branch benchmark scope

English · [简体中文](extreme.zh-CN.md)

The comparison baseline is `v0.1.1`, commit `48d12ce`. Keep the physical inputs, precision, angular and spectral rules, solvers' tolerances and derivative probes fixed. Measure geometry preparation, compilation, synchronized warm execution, host peak RSS and GPU allocator memory separately. Use isolated processes for peak RSS. Count physical Python source lines in `jaxpolrt/` to measure runtime code size.

| CPU FP64 case | Result and scope |
| --- | --- |
| Materialized paths for a $24^3$ cloud and 24 ordinates | Host setup took 1.47 s with independent rays and 0.215 s with translated templates. Peak process RSS after geometry fell from 682 MB to 345 MB. Both methods delivered the same 191 MB path table and agreed with the independently traced scalar transfer to $2.22\times10^{-16}$ in intensity units. |
| Bounded geometry for an anisotropic $24^3$ cloud, 24 ordinates and blocks of 64 rays | The explicit path arrays took 250,822,656 bytes. The directional templates and one block took 101,952 bytes, about **2,460×** less. Peak process RSS during the geometry measurement fell from about 983 MB to 253 MB. Sampled valid indices matched exactly and the maximum length difference was $4.03\times10^{-15}$ of the largest cell width. The memory comparison covers geometry preparation and one live block. |
| Full finite-depth $2\times2\times3$ CO calculation, 16 ordinates and 81 channels | Against the independent SciPy reference, the peak-relative spectrum error was $4.82\times10^{-11}$, the largest JVP error $2.68\times10^{-9}$, and the projected VJP error $1.19\times10^{-9}$. Peak line depths were 6.06 and 14.80. Both the stored and streamed formulations passed the five existing scientific checks. |
| Complete aligned-grain solve on a $16^3$ cloud with the six-axis rule, one star and an oblique camera | Median warm CPU FP64 time fell from 5.76 s to 0.573 s, a **10.1×** speedup. All camera Stokes components agreed to within $9.25\times10^{-16}$ of their individual peaks. Estimated compiler temporaries were about 25.4 MB in both cases. Process peak RSS rose from 682 MB to 799 MB. |
| Complete finite-depth $10^3$ CO cloud, 8 oblique directions and 41 channels | Median warm time on one CPU core fell from 2.75 s to 1.37 s. Both versions converged in 32 iterations. Peak-relative spectra differ by $1.33\times10^{-15}$. Compiler temporaries fell from 1.67 MB to 1.43 MB and process peak RSS rose from 443 MB to 507 MB. The initial streamed run was slower. The revised scanner skips steps with only padding. |

```sh
mkdir -p benchmarks/results/local/extreme
python benchmarks/scattering_storage.py --side 24 --block 2048 --reference-geometry \
  --report benchmarks/results/local/extreme/host_reference.json
python benchmarks/scattering_storage.py --side 24 --block 2048 \
  --report benchmarks/results/local/extreme/host_extreme.json
python -m benchmarks.nonlocal_cartesian --streamed --co-catalog /path/to/molecule_co.inp \
  --report benchmarks/results/local/extreme/nonlocal.json
python -m benchmarks.aligned_cloud_scaling --size 16 --cartesian-axes \
  --report benchmarks/results/local/extreme/aligned.json
```

For the aligned benchmark, run the same driver with the `v0.1.1` package from a separate checkout. Use `--gradient` to measure the value and derivative workload. The CO benchmark uses the [pinned catalog](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp). [CUDA validation](../docs/cuda.md)

[Archived measurements](results/extreme_initial_report.json)

# M23 · Can one excitation vector represent eight gas cells?

English · [简体中文](cats_co_parent.zh-CN.md) · [Measurements](results/cats_co_parent.json)

**Keep this as a negative benchmark.** Resolving the gas in excitation while sharing populations reduces the largest integrated intensity discrepancy from 8.40% to 4.74%. The largest abundance response discrepancy moves only from 6.095% to 6.054%, still above 3%. The projected run costs roughly 15 times the simpler [paired camera](cats_co_subcell.md) run on this CPU and approaches the cost of solving all child populations. No public API or default physics changes.

## What was solved

Supply the 8³ gas on the 0.125 pc CATS aperture. The projected model ties the six fractions in each 2×2×2 block to one parent vector. At each iterate, propagate through **individual** child opacities and emissivities along the original ordered paths. For each parent require

$$
\sum_{i\in P} N_i\left[\sum_b f_{Pb} R_{i,ba} - f_{Pa}\sum_b R_{i,ab}\right] = 0,
\qquad \sum_a f_{Pa}=1.
$$

Here N is the child molecule count. Equal volumes and a spatially constant CO abundance make the normalized weights proportional to gas density, independent of the common abundance multiplier. This experiment requires positive density. Form downward collisions from each child's collider densities and kinetic temperature, then apply detailed balance there before averaging. At fixed 10 K and 95% para, 5% ortho H₂, the effective collision density is the sum of squared densities divided by the sum of densities. The coarse baseline uses the volume mean. Varying temperature would also change the upward/downward ratio. A shared vector cannot represent different local excitation temperatures.

For each line, average the transport operator's target transmission and incident occupation with the same weights. The eliminated target source is common within the parent. At the root this gives the same net radiative flow as averaging full occupations and using unmodified spontaneous emission. Other child segments remain in upstream transfer. Apply common rate scaling **after** aggregation. Differentiate the normalized balance using an implicit Krylov solve, including the dependence of transfer on all parent populations. Only the abundance multiplier varies. The benchmark caches fixed velocity profiles' inputs, including diagonal subcell variances, outside this derivative. It neither reconstructs the supplied gas from coarse moments nor corrects oblique covariance.

## Matched measurements

Four rotated directions, second-order chords (112 per target), grouped compact storage, 65 excitation samples and 129 camera channels. The three solves use the same 8³ gas for imaging. The coarse and projected cases use the same paired camera. The fine case solves all child fractions and propagates them in order. Average to 4×4 before comparison. Report the maximum absolute discrepancy divided by the corresponding fine peak magnitude for each line and view, then take the worst. The [previous 4³ comparison](cats_co_subcell.md) used 16 directions. Its errors cannot serve as the baseline here.

| Excitation | Updates | W error | Response error | Compile s | First s | Warm s | XLA temporary MB | Process peak MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse 4³ | 39 | 8.397% | 6.095% | 15.60 | 4.66 | 4.86, 5.46 | 1.89 | 735 |
| Projected 4³ on 8³ gas | 58 | 4.737% | 6.054% | 14.15 | 73.46 | 77.99, 78.26 | 2.61 | 684 |
| Fine 8³ | 66 | reference | reference | 16.29 | 94.64 | 92.36, 84.61 | 4.71 | 750 |

Each execution includes a synchronized nonlinear solve, camera and abundance JVP. JAX 0.12.1 FP64 CPU, separate processes pinned to one core each, concurrent workloads. Geometry preparation and upload are excluded. The projected case also prepares widths, projected-velocity inputs and nominal line strengths before timing. XLA temporary bytes are estimates. Process peaks include compilation. Device allocator peaks were unavailable. Two repeats cannot establish a portable speed advantage.

As a diagnostic, replace each block of fine fractions and tangents by their molecule-weighted means and replay the ordered camera. Even this use of the fine solution gives 5.56% and 6.02% errors. This is not a lower bound. The result indicates that accurate molecule totals alone can lose the excitation structure important to the image. One sparse angular rule and a single crop cannot establish continuum accuracy.

## Verification

- An explicit-chord NumPy audit independently interpolates collisions, integrates full occupation and sums incoming and outgoing flows. It shares the angular and chord rule. The maximum parent imbalance relative to incoming plus outgoing is 3.28e−11 or less, while a child reaches **23.50%**. Opposite child residuals cancel in the parent.
- Independent two-level tests use one homogeneous and one two-phase slab. Common source allows analytically composing both optical depths before channel integration. A scalar bracketed root checks the projected populations with unequal temperatures, collider densities and Doppler shifts.
- All three nominal runs have positive normalized fractions, balance below 4e−11 on their own unknowns and coverage within 1e−14 of unity. Independent ordered camera replay agrees within 1.1e−15 peak-relative. Four fresh projected solves at abundance multipliers 1±0.002 and 1±0.001 use unmerged NumPy cameras. Worst map derivative discrepancies decrease from 2.10e−6 to 5.24e−7. Global population derivative discrepancies decrease from 1.95e−6 to 4.87e−7. These checks concern the projected equations only.

## Reproduce

Base 417ebed5e8152abe75a7219b0922344370473f07. The JSON preserves crop, catalog and archive hashes. Timings embedded in archives vary between runs. Error arrays are ordered by W and response, then −x, −y, −z and CO(1–0), CO(2–1). Run from the repository root.

```bash
python -m examples.cats_co_scene --fetch-catalog
out=benchmarks/results/local/parent
for mode in coarse projected fine fd; do
  python -m benchmarks.cats_co_parent "$out" "$mode"
done
python -m benchmarks.cats_co_parent_report "$out"
python -m pytest -q tests/test_cats_co*.py tests/test_nonlocal_cartesian_workflow.py
```

# M23 · What changes when the CO grid is refined?

English · [简体中文](cats_co_refinement.zh-CN.md) · [Measurements and SHA-256 digests](results/cats_co_refinement.json) · [Subcell camera](cats_co_subcell.md) · [Velocity arrangement](cats_co_arrangement.md) · [Fixed-grid angles](cats_co_angle_ladder.md)

**Spatial sensitivity remains above tolerance.** At four directions and chord order two, moving from 8³ to 16³ changes the abundance response by 12.80%. At 8³ and 16 directions, raising the chord order from two to three changes it by 0.72%. Neither step bounds the continuum error. The evidence favors resolving the gas and testing more angles before paying for high chord orders throughout.

## Matched coupled solves

Use the [compact benchmark](cats_co_oblique_compact.md) on the same 0.125 pc CATS cube. Each run solves six-level statistical equilibrium and differentiates through excitation and imaging at CO abundance 10⁻⁴ times a scalar of one. The excitation grid has 65 velocities over ±2100 m/s. The camera uses 129 over ±2000 m/s with a 2.725 K incident bath. Both use thermal widths, 85 m/s microturbulence and projected diagonal subcell variance. Coverage near one checks integrated profiles only. Velocity sampling and the omission of cross-covariances remain separate uncertainties.

Average integrated contrast W and its derivative over aligned equal-area blocks to 4×4 **before** comparing. Use −x, −y, −z and CO(1–0), CO(2–1). The columns give worst absolute fractional mean change, bright-pixel 95th percentile absolute relative change, and maximum absolute derivative difference divided by the earlier map's derivative peak magnitude. Take maxima across the six maps separately. Fix the brightness mask at 1% of each 4³/16/order-two peak throughout. All entries are percentages. Limits are 1, 3 and 3 respectively.

| Change | Mean | P95 | Response |
| --- | ---: | ---: | ---: |
| 4³ → 8³, 16 directions, order 2 | 8.614 | 15.752 | 23.789 |
| 4³ → split 8³ with parent gas | 2.345 | 3.667 | 8.745 |
| Split → native 8³ gas | 6.894 | 14.121 | 20.999 |
| 8³, order 2, 4 → 16 directions | 3.752 | 10.092 | 6.644 |
| 8³, order 2, 16 → 32 directions | 0.975 | **3.019** | 1.915 |
| 8³, order 2, cycle 16 directions only | 0.786 | 2.021 | 1.970 |
| 8³, 16 directions, order 1 → 2 | 7.208 | 8.862 | 8.725 |
| 8³, 16 directions, order 2 → 3 | 0.144 | 0.273 | 0.721 |
| 8³ → 16³, four directions, order 1 | 8.045 | 12.295 | 9.477 |
| 8³ → 16³, four directions, order 2 | 5.640 | 9.903 | 12.802 |
| 8³, four directions, order 1 → 2 | 8.988 | 10.380 | 8.381 |
| 16³, four directions, order 1 → 2 | 6.843 | 7.537 | 11.959 |

At four directions the difference between the two spatial increments reaches 3.29% in W and 6.40% in response, normalized by each 8³ order-two peak. A central chord gives a different spatial trend. The 16³ result uses a sparse 2×2 polar/azimuth rule. Comparing it directly to 8³/16 would mix two changes.

## Where the 23.79% comes from

Divide each parent into eight equal children. Copy density, temperature, velocity, variance, populations and population derivatives. Independent ordered camera replay preserves both maps within 1.1e−15 peak-relative. Then allow each child its own excitation. Next replace the gas with the 8³ coarsening of the original crop, first replaying with the split populations and derivatives held fixed, then re-solving. At the largest normalized response change (−z, 1–0, zero-based sky pixel 2,1), the signed contributions in percent of the parent response peak are

- −5.336 from resolving excitation and chord geometry within the parent gas
- −19.208 from changing the gas columns and profiles in the camera
- +0.755 from updating excitation for that gas.

These terms sum at the same pixel. The frozen intermediate is a diagnostic outside statistical equilibrium. Attribution depends on this path. Adding the maxima of separate comparisons would lose cancellation.

## Orientation, derivatives and numerical controls

The 32-direction rule doubles azimuth samples at fixed polar order four, retaining the previous nodes at half weight. Its P95 narrowly fails. Cycling the direction components to (y,z,x) alone probes orientation sensitivity. Cycling the material coordinates, velocity components and diagonal variances with them permutes the LOS in the same order. After matching axes, full 8³ maps, populations and their derivatives agree within 6e−15 peak-relative. These checks expose no axis or pixel mismatch.

For a homogeneous unit cube with side optical depth 40, integrate the distance survival law (product of the three positive parts of 1 − distance × absolute direction cosine) at each direction. The [sphere control](cats_co_angular_control.py) cross-checks orders 24 and 48. The JSON separates exact finite-angle minus sphere and explicit 8³ chord average minus exact finite-angle, both divided by the sphere value, for transmission and its opacity-scale derivative. Angular derivative bias goes from −4.07% to −0.89% at 16 → 32 directions. At 16 directions the spatial term goes from −18.71% to −2.03% to −0.88% at orders 1, 2, 3. Transmission's spatial error increases in magnitude from order two to three. This monochromatic test cannot certify a coupled molecular solve.

All twelve solves passed balance (below 6.71e−11), coverage (within 4.2e−13 of unity) and native camera replay (below 1.4e−15). Replay uses the supplied excitation tangent. The [prior centered differences](results/cats_co_grouped_order.json) on the same ordinary 8³/16/order-two archive give W derivative discrepancies of 2.04e−6 and 5.10e−7 at steps 0.002 and 0.001. The new cases have no separate finite-difference certification. No solver or ALI changes.

## Reproduce

Transport base 3228cd9c1f09770494ccae4339e0472529c37302. Five ordinary archives reused, seven grouped runs added. The JSON records the exact input and archive hashes, configurations, compile and first synchronized forward plus JVP seconds. Timing metadata makes rerun archive hashes variable. JAX 0.12.1 CPU FP64, one pinned core per run with concurrent jobs. New 8³/32/order-two and 8³/16/order-three executions took 1017 and 1110 s. The 16³/4/order-two run took 1813 s for 95 iterations. These are first calls, with no new warm timing series. At 16³/192/order-six the nominal chord count would grow by 432× over 16³/4/order-two. No such coupled run or CUDA run was attempted.

Run from the repository root. The five ordinary commands can be omitted if the corresponding archives are already present. The report validates geometry, hashes of physical inputs, balance, coverage, layout, control identity and camera replay.

```bash
python -m examples.cats_co_scene --fetch-catalog
out=benchmarks/results/local/refinement
run_case() {
  python -m benchmarks.cats_co_oblique --model cats --compact --output-dir "$out" \
    --size "$1" --angles "$2" --order "$3" "${@:4}"
}
run_case 4 16 2
run_case 8 16 1
run_case 8 16 2
run_case 8 4 1
run_case 8 4 2
run_case 8 32 2 --grouped
run_case 8 16 3 --grouped
run_case 16 4 1 --grouped
run_case 16 4 2 --grouped
for action in split cycle joint report; do
  python -m benchmarks.cats_co_refinement "$out" "$action"
done
python -m pytest -q tests/test_cats_co*.py
```

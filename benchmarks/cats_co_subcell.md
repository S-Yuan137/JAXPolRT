# M23 · Which part of the gas changes the camera response?

English · [简体中文](cats_co_subcell.zh-CN.md) · [Measurements](results/cats_co_subcell.json) · [Shared excitation](cats_co_parent.md)

**At the previously identified pixel, line shape dominates.** In the [coupled refinement study](cats_co_refinement.md), changing only the gas produced a −19.208 percentage point contribution at −z, CO(1–0), zero-based sky index (2,1). Keep those same 8³ split populations and their abundance tangents at each depth. The denominator remains the absolute peak of that 4³ parent derivative map. The [earlier velocity controls](cats_co_velocity.md) compared different profile approximations. Here the intermediate cameras also exchange column and normalized shape independently.

| Increment | Signed points at pixel | Largest absolute points over six response maps |
| --- | ---: | ---: |
| Parent Gaussian → mass-weighted voxel mixture | −15.210 | 15.210 |
| Restore ray column within each parent | −0.017 | 0.561 |
| Restore normalized ray profile | −4.063 | 10.669 |
| Restore individual depth profiles | +0.082 | 1.132 |

Each parent contains eight 8³ cells. The mixture preserves the parent column, centroid and second moment along camera axes. The first step exposes sensitivity to higher moments. For each of four sky rays, construct its two-depth mixture. Cross its integrated weight and unit-area profile with those of the voxel mixture. Average the marginal effect of each factor over the two possible insertion orders. The interaction (both minus the two individual cases plus baseline) reaches 1.107 points elsewhere. The last step restores the assignment of gas to depth-dependent sources. The signed increments telescope pixel by pixel. Maxima do not add.

Keeping the ray column but giving the two profiles equal shares instead of density weights changes the response by at most 0.546 points. This probes density–profile association within each pair only. The aggregate voxel mixture still includes density–velocity correlations. These effects are conditional on the split state and the sequence of controls.

## A camera for known child gas

The optional benchmark function `paired_camera(catalog, fields, f, scale)` takes child fields at twice the linear resolution of the supplied parent fractions. Use the same six CO levels, two lines, three axial views and 0.125 pc aperture as before. Keep four separate sky rays per parent pixel. Along each ray, sum the two child optical depths channel by channel within a parent and apply one source update in depth order. Average intensities across rays **after** propagation. This uses [positive velocity groups](cats_co_velocity_groups.py) with one common positive-absorption source per pair. The identity follows from multiplying the two transmissions. The implementation allows different child columns and widths. It cannot infer child fields from moments, recover varying excitation or model a changing source inside a pair. Temperature differences that change excitation require an independent treatment.

For this test, return to **parent equilibrium** fractions and tangents. Compare both cameras against independently equilibrated child grids on common 4×4 maps. Each entry is the largest absolute discrepancy divided by the corresponding **child** peak, worst across six maps. This denominator differs from the signed path above. Each row uses chord order two with matching directions across its two solves.

| Parent → child, directions | W error, original → paired | Response error, original → paired |
| --- | ---: | ---: |
| 4³ → 8³, 16 | 18.32% → 7.14% | 30.00% → 6.39% |
| 8³ → 16³, 4 | 9.20% → 4.02% | 13.75% → 7.76% |

Both response errors still exceed 3%. The rows have different angular rules and provide no convergence rate. No modification to the excitation operator or solver defaults was made.

## Checks and limits

- Recompute the full 4³ mass-weighted covariance directly from 16³ samples. Its diagonal reproduces the stored variances. Projecting the tensor matches the variance of projected velocities at all 16 rotated directions. Omitting cross terms changes projected variance by up to 17,763 m²/s². Axial views select only diagonal entries. This second-moment correction cannot explain the axial frozen-camera discrepancy. Its impact on oblique excitation remains unmeasured.
- Against ordered NumPy replay with separate child depths and complex-step derivatives, paired W and abundance JVP agree within 4.5e−16 peak-relative on both parent grids. Camera-only centered differences use the local linear population tangent. At step 0.001 errors are below 3.1e−7. Four fresh 4³ equilibrium solves with an independent unmerged camera give 2.013e−6 and 5.033e−7 at steps 0.002 and 0.001. Maximum balance residual is below 1.64e−11. No fresh 8³ endpoint solves.
- Normalized child profile integrals at 129 channels over ±2000 m/s agree with unity within 5e−16. Doubling sampling density and then extending to ±3000 m/s changes paired response by less than 8.5e−8 relative to the original peak. This tests the camera only.
- JAX 0.12.1 CPU FP64 on one pinned core, with concurrent work. Compiling paired W plus JVP took 1.83 and 2.17 s, first calls 31 and 86 ms. Three synchronized warm calls ranged over 5.5–6.5 and 98–133 ms. These exclude excitation and do not establish a speedup.

## Reproduce

Transport base 224afbd7d8e8871ec3b0abfdceb05f65264df43d. Follow the [archive commands](cats_co_refinement.md#reproduce) for ordinary 4³/16/2, 8³/16/2 and 8³/4/2, grouped 16³/4/2 and the split control. The JSON records SHA-256 for all five input archives, crop and catalog. Timing fields affect archive hashes. Run from the repository root with the same output directory.

```bash
python -m benchmarks.cats_co_subcell "$out"
python -m pytest -q tests/test_cats_co*.py
```

The first command writes `$out/subcell.json`. Paired arrays in the measurements give W then its abundance derivative. Errors are fractions. Only the four signed path increments contribute to the total. The interaction and weighting entries are separate diagnostics.

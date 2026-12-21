# Why the CO maps dim under spatial refinement

English · [简体中文](cats_co_spatial.zh-CN.md) · [Original M23](milestones.md#m23-co) · [Per-view results](results/cats_co_spatial.json)

**Both clouds still miss the spatial convergence targets.** Subdivision changes the non-local excitation even when every child inherits the exact gas properties of its parent. In CATS, rays within one coarse pixel also have appreciably different optical-depth spectra. Contributions with opposite signs can obscure both effects in the net change.

![Changes in integrated intensity and abundance response for both CO lines](results/cats_co_spatial.png)

## Split each refinement into controlled steps

Use the [M23 cloud and catalog](../docs/tutorials/cats-co.md) at fixed side length 0.125 pc, 10 K, six levels, 65 excitation samples and 129 camera channels. The sightlines are −x, −y and −z. Photons travel toward increasing coordinates. Propagate each ray before area averaging the integrated contrast $W$ and its derivative $dW/ds$ at global CO abundance multiplier $s=1$ on a common 4×4 sky grid. Each step uses three [non-local solves](cats_co_spatial.py).

1. **A, original grid.** Solve for level populations on the coarse gas grid.
2. **B, subdivision only.** Copy the density, temperature, velocity and unresolved velocity variance into eight children per parent. Halve each side length and solve for populations again. B−A includes changes in radiation sampling and the freedom for children to acquire different excitation.
3. **C, restore fine gas.** Keep the grid of B, update the material from CATS or analytic moments of the smooth cloud and solve again. C−B includes both direct changes to camera transfer and the feedback of the gas on excitation.

If the populations and their derivatives from A are also copied, two half steps through a constant layer must equal one full step. The peak-normalized errors for this control and the B and C camera replays are given below. An [independent NumPy recurrence](cats_co_camera.py) uses a [complex step](https://doi.org/10.1137/S003614459631241X) in both abundance and the supplied populations. The latter use JAX population tangents. See the [original three-level control](results/cats_co_reference.json) for the separate finite-difference check of excitation.

### Sharing the interaction

Let $F_{ij}$ denote the camera result with gas from i and populations from j. Mixed replays are diagnostics and have no independent statistical equilibrium guarantee. Average the two orders of changing gas at fixed populations to obtain the direct contribution

$$
D=\tfrac12[(F_{CB}-F_{BB})+(F_{CC}-F_{BC})].
$$

The feedback is $F_{CC}-F_{BB}-D$. This symmetric allocation already shares half the interaction with each term. Separately split B−A into the nearest parent layer and the remaining layers by changing their populations in both orders and averaging the increments. The nearest two child planes are already included in B−A. This localizes the emergent change along the ray. Excitation still couples the entire cloud.

## Measurements

| Cloud | Grid | Directions | Line and view | Quantity | Net | Subdivision | Direct gas | Excitation feedback |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| CATS | 4³ → 8³ | 16 | CO(2–1) −x | W | −9.878% | −4.269% | −8.623% | +3.014% |
| CATS | 4³ → 8³ | 48 | CO(2–1) −x | W | −10.841% | −5.806% | −8.531% | +3.497% |
| CATS | 8³ → 16³ | 16 | CO(2–1) −x | W | −6.642% | −4.197% | −3.362% | +0.918% |
| Smooth | 4³ → 8³ | 16 | CO(2–1) −y | W | −5.254% | −4.515% | +0.154% | −0.893% |
| Smooth | 4³ → 8³ | 48 | CO(2–1) −y | W | −6.094% | −5.539% | +0.159% | −0.715% |
| Smooth | 8³ → 16³ | 16 | CO(2–1) −y | W | −4.250% | −3.997% | +0.095% | −0.348% |
| CATS | 8³ → 16³ | 16 | CO(1–0) −z | dW/ds | −10.654% | −4.872% | −6.533% | +0.751% |
| Smooth | 8³ → 16³ | 16 | CO(2–1) −y | dW/ds | −10.213% | −9.653% | +0.073% | −0.633% |

Intensity changes use the initial field mean as denominator. For the response, keep the pixel with the largest absolute total change in each map and divide by the initial absolute response peak. Both are signed percentages. Each black diamond is the sum of three terms. Maxima and percentiles across different pixels cannot be added.

**Reading the terms.** From 8³ to 16³, subdivision alone accounts for about 4.00 percentage points of the 4.25% drop in mean CO(2–1) along −y in the smooth cloud. It also accounts for about 9.65 percentage points at the largest change in that abundance response map. In CATS CO(2–1) along −x, two large negative terms are partly offset by excitation feedback when restoring the fine gas. In the 4³ to 8³ comparison with 48 directions, the mean still drops by more than 6% for both selected views. Increasing angular sampling alone did not remove these spatial differences.

For the 8³ → 16³ CO(2–1) mean along −y in the smooth cloud, subdivision contributes −3.997%, including −4.041 percentage points from the nearest parent layer. The corresponding values for CATS along −x are −4.197% and −4.124 percentage points. Deeper layers can have the opposite sign. Terms are rounded separately. The largest peak-normalized error in W or its response across frozen subdivision and camera replays is 1.83e-15.

Both original 16-direction steps were reproduced. The 48-direction comparison covers only the first step and cannot establish angular convergence at 16³. The original targets for every view and line over two consecutive refinements remain below 1% for the mean, below 3% for bright-pixel relative P95 and below 3% for the response.

## Two independent physical controls

**Saturation within a pixel at fixed source function.** Fix the six levels in LTE at 10 K with a 2.725 K blackbody background. Channel contrast is proportional to $1-\exp(-s\tau)$ with derivative proportional to $\tau\exp(-\tau)$ at unity. The former is concave in optical depth. Applying transfer to the mean optical depth overestimates the mean emergent intensity from these rays. The derivative has no such global bound.

From 8³ to 16³ the CATS CO(2–1) LTE mean falls by 3.020% along −x. Applying transfer to the mean optical depth of each 2×2 set of child rays gives a decrease of only 0.247% relative to the original coarse grid. The remaining −2.773 percentage points come from the spread of optical depths among rays, including both column and velocity structure. For the smooth cloud, all LTE means change by less than 0.008%. We also integrate the continuous smooth field in depth and across each pixel with independent 24- and 48-point Gauss–Legendre rules on the same frequency grid. The maximum peak-normalized errors at 16³ relative to the continuous solution are below 0.005% in intensity and 0.017% in response. These bounds apply only to the constant source function.

**Excitation sampling at fixed absorption.** [Current transport](../jaxpolrt/nonlocal_transport.py) averages along a chord through each cell centre in each direction. A monochromatic, purely absorbing unit cube isolates the difference from a volume average. For a uniform random point, let $L$ be its distance to the upstream boundary along unit direction $d$. Translating the cube by distance $t$ gives the overlap volume

$$
P(L>t)=\prod_i \max(1-|d_i|t,0).
$$

Integrate the negative derivative against $\exp(-\tau t)$ for the volume-mean transmission. An axial chord average reproduces it. For one of the 16 directions, $(0.50837,0,0.86114)$, at optical depth 40 across the side, the volume mean is 0.033691. Central chords at 4³, 8³, 16³, 32³ and 64³ give 0.021816, 0.024026, 0.028466, 0.031854 and 0.033178 respectively. A [regression](../tests/test_cats_co.py) also checks profile-averaged central chords against the production transport operator. This isolates a surface sampling bias. Its share of the non-local line error remains undetermined.

## Reproduction and scope

Use JAX 0.12.1 in FP64 from the checkout root as in the [tutorial](../docs/tutorials/cats-co.md). The experiment runs 16 statistical equilibrium solves with forward abundance derivatives. The 16³ cases are expensive.

```sh
python -m pip install -e '.[test,prototype]'
python -m examples.cats_co_scene --fetch-catalog
python -m pytest -q tests/test_cats_co.py
python -m benchmarks.cats_co_spatial
```

Local products and the report are in `benchmarks/results/local/cats-co-spatial/`. Append `--summarize-only` to check a complete set from the same revision, configuration and device. The program checks the transfer identity, camera derivatives and the original M23 comparisons. A successful exit does not imply spatial convergence.

**The next spatial experiment** should vary transverse quadrature within target cells and surface subdivision separately on the continuous smooth field at fixed angles and frequencies. Check populations and derivatives, particularly near unit optical depth from the observer. The 16³ CATS crop exhausts its native sampling. Replication or interpolation can test discretization of a given material field. Recovering finer gas structure requires a higher-resolution simulation.

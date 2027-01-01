# M23 · Velocity structure, optical depth and abundance response

English · [简体中文](cats_co_velocity.zh-CN.md) · [Numerical results](results/cats_co_velocity.json) · [Depth and material controls](cats_co_depth.md)

## Sizes of published tests

| Code and case | Physical cells | Check or application |
| --- | --- | --- |
| RADMC-3D thermal walls | 32³ | Six 100 K walls set the expected dust temperature. The example plots the result with $10^6$ thermal packets. [Setup](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_simple_1_thermbc/problem_setup.py#L22-L28) · [Instructions](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_simple_1_thermbc/README#L17-L32) |
| RADMC-3D narrow line | 16³ | Toggle `doppcatch`. With a large velocity gradient the example goes from missing the line to reaching Planck saturation. [Setup](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_3/problem_setup.py#L15-L32) · [Instructions](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_3/README#L1-L21) |
| RADMC-3D rotating CO | 64³ | LTE line rendering at a prescribed 50 K. [Setup](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/problem_setup.py#L15-L32) · [Instructions](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/README) |
| POLARIS scripted comparisons | 11, 49,012 and 202,501 spherical cells | Four tests with 255² detectors covering an empty sphere, stellar scattering, reemission and scattering ray tracing. The reemission sphere checks integrated flux at each wavelength to 0.1%. [Runner](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/ci/test.sh#L19-L29) · [Cell count](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GridSpherical.cpp#L237) · [Flux test](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/projects/test/reemission_sphere/compare.py#L150-L173) |
| POLARIS + ZRAD CN Zeeman | 128³ and 256³ | Two distinct protostellar envelopes in LTE, with 256² detectors and 169 channels. [Mazzei et al., `3](https://arxiv.org/pdf/2312.00884#page=3) |
| LOC non-local NH₃ | 101 1D shells, 64³ Cartesian and a grid with two octree refinements | Excitation temperatures agree within 5%, with larger discrepancies on the uniform grid where excitation changes rapidly. The central spectral peaks agree within 1%. [Juvela, `3.2](https://doi.org/10.1051/0004-6361/202039456) |

The table describes public cases at pinned revisions. The RADMC-3D entries are examples. At the reviewed POLARIS revision GitLab allows failure of the test job and GitHub comments out its test step. The published Zeeman grids correspond to different objects. [GitLab configuration](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/.gitlab-ci.yml#L5-L16) · [GitHub configuration](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/.github/workflows/ci.yml#L27-L28)

JAXPolRT's earlier native 64³ comparison used local escape probability for CO. Six full spectral cubes matched RADMC-3D to $2.09\times10^{-5}$ of peak with the same linewidths and supplied populations. The 3D non-local M23 excitation and derivative run at different scales. [Native 64³ multiview study](milestones.md) · [M23 execution and compilation sizes](cats_co_scale.md)

## Constant-source reduction

For a ray with constant $S_\nu$, baseline depth $t_\nu$ and a dimensionless abundance multiplier $s$,

$$
I_\nu(s)-I_{\nu,\mathrm{bg}}=(S_\nu-I_{\nu,\mathrm{bg}})(1-e^{-s t_\nu}),\qquad
\left.\frac{\partial I_\nu}{\partial s}\right|_1=(S_\nu-I_{\nu,\mathrm{bg}})t_\nu e^{-t_\nu}.
$$

Sum the optical depths along each ray. In the isothermal experiment the temperature and microturbulent width are fixed. The line optical depth is a density-weighted discrete velocity measure convolved with one Gaussian. Use positive Gaussian quadrature with $K$ velocity nodes. Lanczos tridiagonalization of the diagonal velocity operator constructs a Jacobi matrix. Its eigenvalues supply the nodes and the squared first components of its eigenvectors give the normalized weights. Verify dimensionless moments 0 through $2K-1$ within $10^{-10}$ of each ray's total weight. The profile and its response still need independent checks. [Golub & Welsch (1969)](https://doi.org/10.1090/S0025-5718-69-99647-1)

Across rays the mean transmission is $\langle e^{-s t_\nu}\rangle\ge e^{-s\langle t_\nu\rangle}$. Averaging depths first overestimates emission when $S_\nu>I_{\nu,\mathrm{bg}}$. The response function $t_\nu e^{-t_\nu}$ changes curvature at $t_\nu=2$. Its averaging error can have either sign. The benchmark checks the intensity inequality in every channel.

For a resolved smooth velocity shear RADMC-3D checks for skipped resonances and subdivides the formal integration. Its default permits a velocity change of at most 0.2 times the local intrinsic width per substep. For a linear velocity and constant width, the integrated Gaussian profile can also be evaluated as a Gaussian CDF difference divided by the velocity span. This removes the depth quadrature error under those assumptions. Real unresolved transverse differences still require a ray-area treatment. [RADMC-3D Doppler catching](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/manual/sphinx/lineradtrans.rst#L1453-L1506)

## Fixed-aperture numerical comparison

The native CATS cube is 64³ in a 0.5 pc box. Use 10 K gas, a 2.725 K background, 85 m/s microturbulence, two CO lines and 129 channels. Peak depth ranges from 98 to 227 across the views and lines. The reference uses all 64 velocity components along each ray. It computes intensity before area averaging. Integrated quantities use 16² common sky pixels. Channel errors use the native 64² rays and all channels. Each table entry is the worst of six view-line maps. The integrated mean error uses the mean as denominator. The other errors are normalized to each product's absolute peak. [CATS source](../examples/data/README.md#cats-cho-eno-crop)

| Velocity nodes per native ray | Integrated intensity mean error | Integrated response error | Channel intensity error | Channel response error |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.214% | 7.433% | 13.554% | 52.205% |
| 6 | 0.00335% | 0.950% | 0.776% | 4.709% |
| 8 | 0.000047% | 0.049% | 0.053% | 0.338% |
| 12 | 0.000000052% | 0.000076% | 0.000172% | 0.001158% |

On the same box, Gaussian coarsening to 32³ yields **16.79%** error in the integrated response. Averaging exact depths across each group of sky rays before propagation yields **8.56%**. Keeping all sky rays and coarsening by two only in depth gives **2.99%**. Coarsening depth by four gives **21.14%**, even with all sky rays retained.

In the separate 0.125 pc M23 test, hold the coarse non-LTE populations and their tangents fixed on the uniform 16³ grid. Replace only the column profile used in emission and extinction. The table gives peak-normalized integrated response errors against the independently equilibrated finer case. The M23 refinement study used the earlier case as denominator.

| Material change | Voxel Gaussian | Voxel profile mixture | Per-ray Gaussian | Per-ray profile mixture |
| --- | ---: | ---: | ---: | ---: |
| CATS 4³ → 8³ | 24.09% | 12.31% | 11.24% | 5.62% |
| CATS 8³ → 16³ | 7.60% | 5.25% | 2.48% | 2.50% |
| Smooth 8³ → 16³ | 0.78% | 0.78% | 0.78% | 0.78% |

The per-ray variants still use population and tangent fields at each individual depth. All profile replays require known finer fields. Low-order moments alone cannot recover the missing transverse and depth-dependent structure. The LTE experiment measures the number of velocity terms. A speedup for the full solve and accelerator performance require separate measurements.

## Depth ordering and an error bound

With A in front of B, swapping two constant-source layers gives

$$
I_{AB}(s)-I_{BA}(s)
=(S_A-S_B)(1-e^{-s\tau_A})(1-e^{-s\tau_B})e^{-sF},
$$

where $F$ is the foreground depth. The two orders share the same net transmission. In thick layers the intensity difference can approach $(S_A-S_B)e^{-sF}$. The [regression test](../tests/test_cats_co_skin.py) checks the identity and its derivative with a JAX JVP.

Consider local baseline depth $t\in[0,h]$ increasing inward and set $\bar S=h^{-1}\int_0^h S(t)\,dt$. Assume positive extinction and a bounded source independent of $s$. The abundance scales both emission and extinction, including the foreground. When the exact and merged calculations share the same depths, the exact-minus-merged error at unit scale and its tangent are

$$
E=e^{-F}\int_0^h e^{-t}(S-\bar S)\,dt,\qquad
E'=e^{-F}\int_0^h e^{-t}(1-F-t)(S-\bar S)\,dt.
$$

For either weight $w$, the zero mean of $S-\bar S$ allows the bounded covariance inequality

$$
|E_w|\le e^{-F}\frac{h}{4}\operatorname{osc}(S)\operatorname{osc}(w),
$$

where $\operatorname{osc}$ is maximum minus minimum on the interval. For the tangent weight the extrema occur at the endpoints and at $t=2-F$ if inside. This gives separate intensity and tangent indicators for subdividing optically relevant intervals with a varying source. The bound requires the actual depths, the optical-depth-weighted mean and a certified source range. Coupled non-LTE refinement must also account for changed depths and population feedback.

For efficient propagation along shared rays, represent each segment by $I_{\rm out}=TI_{\rm in}+E_{\rm cell}$. Composition $(T_2,E_2)\circ(T_1,E_1)=(T_2T_1,E_2+T_2E_1)$ is associative and keeps the physical order. A sweep can reuse upstream transport and accumulate each crossed cell's radiation. Replacing target-specific rays with these shared rays requires a quadrature check for angular and spatial coverage, edge cases and excitation response. LOC is an example of ray reuse. [Juvela, `2.2](https://arxiv.org/abs/2009.12609)

## Reproduce

Use the pinned CO catalog and the saved M23 central and gas-resolution arrays. Run `python -m benchmarks.fetch_cats --size 64 --output build/cats64.npz` if the native centered crop is missing. The crop spans `[96:160)` of the original snapshot on each axis.

```sh
python -m examples.cats_co_scene --fetch-catalog
python -m benchmarks.cats_co_velocity \
  --crop build/cats64.npz \
  --depth-dir benchmarks/results/local/cats-co-depth \
  --output benchmarks/results/local/cats_co_velocity.json
python -m pytest -q tests/test_cats_co_skin.py
```

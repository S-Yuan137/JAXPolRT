# Aligned electric-dipole polarized transport

English · [简体中文](aligned_dipole.zh-CN.md)

The aligned-dipole continuum combines prescribed anisotropic grain absorption, birefringent phase delay and elastic multiple scattering on a Cartesian grid. It propagates full Stokes along each ray. A voxel can carry its own grain frame and optical coefficients. Dust temperature and grain orientation enter as material data. [Runnable tutorial](tutorials/aligned-dipole.md) · [Dipole normalization and sources](references/scattering.md)

## Optical model and grain frame

Set `phase_function = "aligned_dipole"` in `[illumination]`. An optical model file is a NumPy NPZ containing the following real arrays. In this table `F` is the number of frequencies in the file and `C` is the number of scattering channels.

| Key | Shape | Meaning |
| --- | --- | --- |
| `frequency_hz` | `(F,)` | Positive, strictly increasing frequencies covering all configured bands. |
| `absorption_tensor_m2_kg` | `(F,3,3)` | Symmetric positive semidefinite mass absorption tensor in the grain frame, m² kg⁻¹. |
| `scattering_jones_real_sqrt_m2_kg` | `(F,C,3,3)` | Real part of each channel's mass-normalized electric-dipole amplitude, m kg⁻¹ᐟ². |
| `scattering_jones_imag_sqrt_m2_kg` | `(F,C,3,3)` | Optional imaginary part of those amplitudes. Defaults to zero. |
| `retardance_tensor_rad_m2_kg` | `(F,3,3)` | Optional symmetric mass-normalized phase generator, rad m² kg⁻¹. Entries may have either sign. Defaults to zero. |

Use a consistent mass basis for `density` and all optical coefficients. For example, use opacities per unit mass of the gas-plus-dust mixture with a density that includes both. Scattering loss is determined from the electric-dipole amplitudes. Supply an all-zero channel to represent no scattering. Each complex Jones tensor is symmetric, and the combined channels satisfy $\sum_c T_c^\dagger T_c=\sum_c T_c T_c^\dagger$. That balance gives the correct isotropic blackbody equilibrium. The loader checks symmetry and balance to a relative tolerance of $5\times10^{-7}$. It checks absorption positivity to 64 FP64 machine epsilons relative to the tensor scale, since a small negative opacity mode can grow through a very thick layer.

Coefficients interpolate linearly in frequency within the file's support. Keep the same channel ordering and complex phase convention across file bands. A different overall phase at each band leaves the nodal scattering power unchanged and can alter amplitude interpolation between the nodes. The loader checks channel balance at requested bands too. If amplitude interpolation violates the balance condition, supply the required frequencies explicitly.

In the scene NPZ or Python field mapping, `illumination_grain_frame` has shape `(3,3)` or `(nx,ny,nz,3,3)`. Each column is the respective grain-frame unit axis in world Cartesian coordinates. Supply orthonormal, right-handed axes or use the default identity. A rotation matrix $R$ sends a body-frame tensor $T$ to $R T R^\mathsf{T}$. Use all three physical axes for a biaxial grain. An axisymmetric grain model can take its symmetry axis from a supplied field direction and any orthonormal transverse frame. For example, when the body symmetry axis is +z and `axis` is an XYZ array of unit directions, construct a right-handed frame with

```python
import numpy as np

hint = np.where((np.abs(axis[..., 0]) < 0.8)[..., None], [1, 0, 0], [0, 1, 0])
first = hint - np.sum(axis * hint, axis=-1, keepdims=True) * axis
first /= np.linalg.norm(first, axis=-1, keepdims=True)
frame = np.stack((first, np.cross(axis, first), axis), axis=-1)
```

For cells without a prescribed direction, supply an explicit physical model, such as isotropic coefficients or a user-specified fallback orientation.

Native fields use the same optical names with the prefix `illumination_`. Each tensor has a required trailing shape `(3,3)`, or `(C,3,3)` for the Jones tensors. Its leading shape may be empty, `(band,)`, `(nx,ny,nz)` or `(band,nx,ny,nz)`, with length-one dimensions broadcastable. The band axis uses the configured frequency order. These arrays can supply the entire model or override coefficients in the file. Keep real and imaginary channel counts consistent. [Shared configuration](forward.md#illumination-from-toml-and-model-files)

## Transfer and sign conventions

For a unit photon propagation direction $\hat{k}$, form a transverse basis $E=[e_x,e_y]$, with $e_y=\hat{k}\times e_x$. The camera uses its own $+x$ for $e_x$. For solver directions the reference is projected world $+x$, with world $+y$ at parallel incidence. This gives positive Q parallel to $e_x$ and positive U at $45^\circ$ from $e_x$ toward $e_y$. For the $2\times2$ coherency $C$,

$$
C=\frac12
\begin{pmatrix}
I+Q & U-iV\\
U+iV & I-Q
\end{pmatrix}.
$$

The screen projection is $P_{\hat{k}}=EE^\mathsf{T}=\mathbb{1}-\hat{k}\hat{k}^\mathsf{T}$. Let $A$ be the absorption tensor, $H$ the phase generator and $T_c$ the Jones amplitude of channel $c$, after rotation to world coordinates. For mass density $\rho$, the loss and phase matrices are

$$
D_{\rm abs}=\rho E^\mathsf{T} A E,\qquad
D_{\rm sca}=\rho E^\mathsf{T}\left(\sum_c T_c^\dagger T_c\right)E,\qquad
R_{\rm phase}=\rho E^\mathsf{T}H E.
$$

The propagation generator is $G=-\tfrac12(D_{\rm abs}+D_{\rm sca})+iR_{\rm phase}$. The local transport is

$$
\frac{d C}{ds}=G C+C G^\dagger+j_{\rm th}+j_{\rm sca},\qquad
j_{\rm th}=\frac{B_\nu(T)}{2}D_{\rm abs}.
$$

The absorption tensor sets both thermal emissivity and dichroic attenuation. The phase term rotates polarization while preserving the coherency trace. In a principal-axis basis at fixed coefficients, the $iR_{\rm phase}$ term advances the Jones amplitude by $+\rho H\,ds$ radians along the ray. An isotropic part of $H$ adds a common phase and cancels in Stokes. The calculation removes that component before rotation and screen projection. The optical file loader also removes it in FP64 before frequency interpolation or conversion to the working precision.

The scattering operator integrates the global incident coherency. With angular weights $w_i$ in sr and $C_i$ the local diffuse intensity coherency of ordinate $i$, define

$$
\overline C=\frac{1}{4\pi}\sum_i w_i E_i C_i E_i^\mathsf{T}
             +\frac{1}{4\pi}\sum_s E_s C^{\rm flux}_s E_s^\mathsf{T}.
$$

The second sum accounts for unscattered stellar beams. Their local flux coherencies $C^{\rm flux}_s$ include geometric dilution and foreground polarized attenuation. They have units W m⁻² Hz⁻¹. For an outgoing screen $E_o$,

$$
j_{\rm sca}(E_o)=\frac32\,\rho E_o^\mathsf{T}
                 \left(\sum_c T_c\,\overline C\,T_c^\dagger\right)E_o.
$$

For a single incident coherency the corresponding differential factor is $3/(8\pi)$ per steradian. Its integral uses $\int P_{\hat{k}}\,d\Omega = (8\pi/3)\,\mathbb{1}$. This gives the same loss operator $D_{\rm sca}$ as above, so integrated scattered energy equals energy removed by scattering for any physical incident polarization. The $c$ channels sum incoherently. Relative phases within a channel can convert U to V or V to U. In the isotropic one-channel limit $T=\sqrt{\kappa_{\rm sca}}\,\mathbb{1}$, the model reduces to the Rayleigh electric-dipole kernel with scalar scattering extinction $\rho\kappa_{\rm sca}$.

These equations assume the electric-dipole form for each scattering channel. They apply to optical models in the dipole regime or an externally validated effective dipole approximation. For a small dielectric particle this typically requires the size parameter $2\pi a/\lambda$ and the phase change through the particle to be small. Optical responses with higher electromagnetic multipoles, a narrow non-dipolar forward lobe or arbitrary independent incoming and outgoing angle nodes are outside this interface. The separate angle-dependent Mueller table models randomly oriented ensembles. [Random-orientation transport](mueller_cartesian.md)

## Iteration, angular quadrature and diagnostics

The diffuse problem is linear at prescribed material, temperature and boundary data. For each ordinate, integrate the polarized transfer from the upstream boundary through exact voxel segments to the voxel centres. Each pass forms the nine real degrees of freedom of the global Hermitian coherency per cell. Their converged solution supplies the scattering source and avoids storing a full angular Stokes state. Camera rays use the solved source at their own direction and propagate through the complete foreground cells. Stellar camera rays sample the foreground of the source position within its image pixel. The direct stellar contribution starts unpolarized and can emerge polarized.

The solid-angle rule uses unit photon propagation vectors and positive weights that sum to $4\pi$. Exact discrete energy balance for electric dipoles requires $\tfrac32\sum_i w_i P_{\hat k_i}/(4\pi)=\mathbb{1}$. The archive records `illumination_angular_conservation_error` as the largest absolute entry of the left side minus the identity. The solve requires this defect to be at most the larger of $10^{-6}$ and 32 machine epsilons. A six-axis rule integrates this moment exactly and samples only six paths through the cloud. Refine the rule and compare I, Q, U and V maps even when the conservation diagnostic is near floating-point precision.

`illumination_relative_residual` measures the volume equation on the chosen grid and ordinates. The primal, tangent and transpose solves each check their own residual. The computed global coherence also has to be positive semidefinite within numerical tolerance. Check `illumination_converged` for the volume solve and `illumination_camera_valid` for finite native Stokes values in the selected view. Both are Boolean arrays indexed by frequency. For multiple views, the camera diagnostic uses the same key prefix as that view's images. The CLI rejects an archive if either check fails. Narrow boundary beams require a rule that samples their angular support. Physical accuracy also depends on spatial resolution and the range of validity of the coefficient model.

A thick, nearly conservative cell can lose its escape term when the moment operator is assembled. The solver checks a lower bound on local escape plus absorption before accepting its equation residual. If the bound falls below the square root of machine epsilon, it returns an infinite residual and invalidates the result and its derivatives. A finer spatial grid can resolve escape in these cells. [Local trapping criterion](scattering_scalability.md#local-trapping-in-cartesian-cells)

`illumination.ray_batch_size` controls the target block for oblique directions. Each oblique direction traces one centre-ray template, then translates it to target blocks and stops at each box exit. For an axis direction, the solver marches each column once, evaluating the radiation at voxel centres and propagating it across full voxels. It reuses the half-cell transmission and emission integral on both sides of the centre. Material and moment arrays still occupy whole-grid storage. [Scattering scalability](scattering_scalability.md)

## Native Python use

Call `prepare_forward_illumination(config, fields)` once for fixed geometry, then pass the result as `illumination=` to `render_forward`. Coefficients, temperatures, density, illumination fluxes and a prescribed grain-frame parameterization may vary through the native arrays. Use a smooth proper rotation, such as one generated by a continuously varied angle, when differentiating a frame. The ray paths, camera, source positions, angular quadrature and array shapes are fixed for a traced call.

Keep the cell size and stellar positions fixed when reusing prepared illumination. Rebuild the geometry after changing either. In eager mode a mismatch raises an error. With traced geometry inputs a mismatch clears the illumination validity flags and returns nonfinite Stokes and material derivatives. This check does not differentiate ray geometry. A supplied grain frame may rotate continuously, but a zero matrix or a reflection invalidates the transport. A zero rotation angle gives the identity frame. A vanishing magnetic field does not define a frame, and the model does not infer an alignment strength from field magnitude.

At one frequency the lower-level API accepts a world-space `AlignedMaterial` built by `prepare_aligned_material(density, absorption, retardance, jones, grain_frame=None)`. Then call `solve_aligned_cartesian(material, thermal_intensity, directions, weights, cell_size, ...)`. Its `.moments` stores `(nx,ny,nz,3,3)` complex global mean coherency, including supplied direct moments. The optional incident boundary Stokes values use the canonical solver screen. `aligned_cartesian_sources(material, thermal_intensity, moments, direction, sky_x=...)` returns the propagation matrix and emissivity for one outgoing camera basis. Pass those arrays with near-to-far paths to `render_aligned_rays`. [Python differentiation example](tutorials/aligned-dipole.md#differentiate-a-physical-parameter)

## Reproduce the independent comparison

The independent tests cover emergent Stokes, the internal radiation field, physical derivatives and conservative scattering equilibrium. [Cases and reproduction commands](../benchmarks/milestones.md#m21b-validation-and-scaling)

### A cold cloud lit by a single star

Run `python -m pytest -q tests/test_aligned_star.py` for a one-cell comparison through the CLI and `render_forward`. A star behind the cube illuminates its centre and projects off-centre within a single pixel. The direct beam traverses the foreground column. With no bath or thermal emission the diffuse signal comes entirely from scattering. Its camera ray passes through the centre. The independent calculation propagates world coherencies by matrix exponentials and solves nine linear equations for the mean. It checks rotation about world z, complex Jones amplitude scaling (including its quadratic loss) and stellar power with two centred differences and an adjoint projection.

For a refinement check use the [same scene and camera](../tests/test_aligned_star.py), replacing density by ones on an N³ grid and spacing by 1/N metres. Keep the physical pixel, single diffuse ray, external source and uniform tensors fixed. Rebuild both preparations. For each angular rule enumerate nonzero triples from {-1, 0, 1}³, normalize them and assign each direction a weight of 4π times the entry below for its number of nonzero components. Drop zero-weight directions. All three rules integrate the dipole loss exactly in arithmetic without roundoff.

| Directions | Axis | Edge | Corner |
|---:|---:|---:|---:|
| 6 | 1/6 | 0 | 0 |
| 14 | 1/15 | 0 | 3/40 |
| 26 | 1/21 | 4/105 | 9/280 |

FP64 CPU values below use the native diffuse pixel at 0.41 radians and its JVP per radian. Intensities are in W m⁻² Hz⁻¹ sr⁻¹. The warm time is one synchronized repeat of the image and JVP after compilation on two CPU cores with JAX 0.12.1 and ray batches of 128.

| N | Directions | I | V | dI/dθ | dV/dθ | Warm s |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 6 | .03137217 | .00075040 | −.00634144 | −.01546455 | .154 |
| 8 | 14 | .03122308 | .00061592 | −.00423485 | −.01545398 | 1.102 |
| 8 | 26 | .03120170 | .00054910 | −.00402777 | −.01544485 | 2.685 |
| 16 | 14 | .03091588 | .00061865 | −.00464740 | −.01541690 | 11.779 |

The directly transmitted IQUV was (.37210986, −.00977458, −.00594448, −.00111668) throughout, as expected for a uniform column. On the 8³ grid moving from 14 to 26 directions changed diffuse I by less than 0.1% but V by 10.8%. Holding 14 directions and going from 8³ to 16³ changed diffuse I by about 1% and its rotation derivative by 9.7%. Percentages use the earlier value as denominator. Energy balance and a small linear residual alone cannot certify a converged polarized image or derivative. These results concern prescribed orientation and temperature with one camera sample per pixel.

For each row, rerunning the solve at θ ± h gave a maximum absolute difference from the diffuse Stokes JVP below 2.1×10⁻⁹ at h = 0.0005 rad and 5.1×10⁻¹⁰ at h = 0.00025 rad. This checks differentiation on each fixed discretization.

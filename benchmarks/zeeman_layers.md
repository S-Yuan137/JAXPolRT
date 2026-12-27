# Can a positive field give a negative weak Zeeman fit?

Yes, in this ordered two-layer example. The full Stokes spectrum gives
a strong warning that the single-field model fails. Inspect the residual
and compare a forward prediction before interpreting the fitted sign.

Run the [driver](zeeman_layers.py) from an installed checkout with
`JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m benchmarks.zeeman_layers`.
It uses the [bundled CATS data and SI conversion](../examples/data/README.md#cats-cho-eno-crop).
No telescope response, noise, external catalogs or downloads enter.

## Control the sign before interpreting the fit

Use the example OH 1667.359 MHz normal triplet with prescribed opacity,
95 m/s Gaussian sigma, 2.725 K incident blackbody and Planck sources.
Along +z the nearest cell is at index zero. Positive field and velocity
point away from the observer. The independent NumPy calculation visits
the far cell first. For each circular mode it updates the contrast D by

```
x± = (v_cell − v_channel)/σv ± C_Z B_los/σν
t± = τ_peak exp(−x±²/2)
D± ← D± + (Bν(T_cell) − Bν(T_bath) − D±) (1 − exp(−t±))
```

Here C_Z = +9.81 × 10⁹ Hz/T, σν = ν₀ σv/c, and Bν denotes Planck
radiance. Start from zero. Half the sum gives line contrast I and half
the difference (+ minus −) gives V. Add the bath to recover absolute I.
Both products are checked against `render_forward` before fitting.
The largest splitting per mode is only 0.0186 σν.

Fit V = C_Z B_fit dI/dν + a I to contrast on 601 channels from −1200 to
1200 m/s using descending frequency offsets. Check `weak_zeeman_fit`
against NumPy least squares with the same numerical derivative. The
residual column is RMS(model − V) / RMS(V) over all channels.

The baseline has a 5 K foreground at +1 nT and a 30 K rear layer at
+0.08 nT. Each has unit peak depth and zero velocity. Each row below
changes just the stated property relative to that baseline.

| Control | Fitted nT | Relative residual |
|---|---:|---:|
| Both fields +1 nT | +1.00074 | 0.0010 |
| Baseline, both positive | −0.12427 | 0.9677 |
| Real reversal, foreground −1 nT | +0.31986 | 0.8682 |
| Exchange complete layers | +0.13013 | 0.0766 |
| Foreground recedes at 95 m/s | +0.16192 | 0.5079 |
| Both peak depths 0.01 | +0.14697 | 0.0116 |

The cold foreground removes some of the rear emission. Its profile
shift can therefore act against the derivative of the emergent line.
Differentiate V at zero field separately for each layer and project
each response onto the same zero-field templates. The dimensionless
foreground and rear weights are −0.22201 and +1.22255. They predict
−0.12421 nT in the weak limit. Their sum differs slightly from unity
because the sampled derivative also includes smooth source variation
and finite channel spacing. A sign error in circular transport would
fail the mode comparison. A genuinely degenerate vacuum spectrum gives
`valid=False` and NaN, whereas every row above has a valid design matrix.

For the moving case, perturb both layers' depth, temperature, velocity
and field together. Compare absolute native I,V JVPs with complex-step
derivatives and two fresh centred differences of the independent modes.
Separate I and V pullbacks check all eight partials with independent
complex steps. Errors are normalized separately by peak absolute
derivatives. Halving the step from 0.001 to 0.0005 reduces the largest
FD error from 8.40e-8 to 2.10e-8.

## Keep the MHD column fixed

Use zero-based (x,y) = (7,7) through all 16 z cells of the crop. Keep
the original density, velocity and vector B, with 10 K gas. Bz changes
sign between indices 3 and 4 and the density-weighted mean is −0.14259 nT.
Only scale the integrated extinction from its reference 8 × 10⁴ Hz m²/kg.
Peak depth below uses the unsplit profile summed at each velocity.

| Opacity factor | Peak depth | Fitted nT | Relative residual |
|---:|---:|---:|---:|
| 0.1 | 0.06125 | −0.16707 | 0.4103 |
| 1 | 0.61248 | −0.15830 | 0.4381 |
| 10 | 6.12481 | −0.11226 | 0.6078 |
| 100 | 61.24810 | −0.07858 | 0.8130 |

The fit shifts even though the field stays fixed. With uniform source
temperature, saturation suppresses the line core and changes the spectral
weight of different velocity components. Removing transverse B solely
for a longitudinal mode control changes the fitted value by less than
0.000004 nT here. The analytic modes validate that control only. For
the full vector field the I,V contrast JVP with respect to log opacity
agrees with fresh forward differences to 6e-9 in peak-normalized error.

These are prescribed-source controls on one sightline. They do not
establish a universal field estimator or cover anomalous OH multiplets,
nonlocal excitation or line-window continuum. See the separate
[OH catalog](oh_zeeman.py), [nonlocal scalar](oh_nonlocal.py) and
[coupled line and dust](coupled_forward.py) drivers.

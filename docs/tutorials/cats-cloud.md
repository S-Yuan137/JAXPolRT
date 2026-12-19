# Render a CATS molecular-cloud crop

English · [简体中文](cats-cloud.zh-CN.md)

This tutorial uses the bundled $16^3$ crop of the CATS Cho–ENO MHD simulation `b1p.1`, snapshot `t_900`. It renders 850 μm thermal dust and a normal Zeeman triplet at the OH 1667 MHz rest frequency, from two ideal-camera views. The data record gives the published references, original snapshot links, crop indices and unit conversion. [CATS data and citation](../../examples/data/README.md)

## Run from a checkout

[Install JAXPolRT and fetch the matching examples](../../README.md#quick-start), then run from the repository root. The converter uses the same density, velocity, magnetic-field and length scales as the CATS benchmarks to convert the crop to SI.

```sh
python -m examples.cats_scene
jaxpolrt forward --config examples/cats_forward.toml
```

The converter writes `build/cats/cloud.npz`. The TOML reads that file relative to `examples/` and writes `build/cats/products.npz`. Configure the line and dust model in the TOML or override its values on the command line. The crop is included in the repository checkout. Python distribution packages contain the solver code.

The dust model uses an 18 K temperature and prescribed opacity and alignment. The line model uses a 10 K temperature, 95 m/s Gaussian velocity dispersion and a prescribed LTE integrated opacity chosen to give peak optical depth of about one. These are illustrative physical parameters applied to the scale-free MHD data. The solver propagates Stokes through each finite-depth ray. [TOML configuration](../../examples/cats_forward.toml)

## Read the native Stokes arrays

```python
import jax
import numpy as np
from jaxpolrt import linear_polarization

jax.config.update("jax_enable_x64", True)
with np.load("build/cats/products.npz", allow_pickle=False) as data:
    dust = data["view_pz__dust_contrast_iquv"][0]
    line = data["view_pz__zeeman_contrast_iquv"]
    velocity_m_s = data["view_pz__line_velocity_receding_m_s"]

q, u = dust[..., 1], dust[..., 2]
fraction = linear_polarization(dust).fraction
stokes_v = line[..., 3]
```

`q`, `u` and `fraction` are $16\times16$ sky maps. `stokes_v` has 41 velocity channels. These arrays use contrast relative to the incident blackbody. To read the absolute emergent IQUV, use `view_pz__dust_iquv` and `view_pz__zeeman_iquv`. The `view_px__` prefix selects the view whose depth axis points along world `+x`. Positive velocity and positive $B_{\rm los}$ point away from the observer along the selected depth axis. [Output conventions](../forward.md#observer-convention)

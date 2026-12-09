# Example datasets

English · [简体中文](README.zh-CN.md)

The datasets in this directory are for examples in a repository checkout. Python distribution packages contain the solver code.

JAXPolRT's MIT license covers the software. The example data retain the terms and citation requirements of their respective sources.

## CATS Cho-ENO crop

The $16^3$ crop comes from snapshot `MHD/256/b1p.1/t_900` in the Catalogue for Astrophysical Turbulence Simulations (CATS). The source simulation models driven isothermal MHD turbulence on a $256^3$ periodic grid. For model `b1p.1`, the upstream documentation gives a sonic Mach number of about 2 and an Alfvénic Mach number of about 0.7. [Crop NPZ](cats_cho_b1p.1_t900_16.npz) · [Cho-ENO catalog](https://www.mhdturbulence.com/cho) · [Source FITS files](https://users.flatironinstitute.org/~bburkhart/data/CATS/MHD/256/b1p.1/t_900/) · [Upstream README](https://www.mhdturbulence.com/_files/ugd/91f447_5c54280d86ed4b3ead65ce901c2a838a.pdf)

The crop takes zero-based indices `[120:136]` along each axis and stores `density`, `velocity`, and `magnetic_field` in the original dimensionless code units. Spatial axes are `(x, y, z)`. The velocity and magnetic-field arrays have a trailing XYZ component axis. Physical scales are chosen by the examples. [Crop generator and FITS checksums](../../benchmarks/fetch_cats.py) · [Illustrative physical scales](../cats_data.py)

The SHA‑256 of the bundled crop is `b3c8aeac52580f10adf88be3a766fbffa3988efae6954237a212c7e1d13ffca8`.

The upstream README states that these simulations are “provided free to use with proper reference.” Please cite the CATS release and the references listed by the Cho-ENO catalog. [Burkhart et al. (2020), CATS release](https://doi.org/10.3847/1538-4357/abc484) · [Cho & Lazarian (2003)](https://doi.org/10.1046/j.1365-8711.2003.06941.x) · [Burkhart et al. (2009)](https://doi.org/10.1088/0004-637X/693/1/250) · [Portillo et al. (2018)](https://doi.org/10.3847/1538-4357/aacb80) · [Bialy & Burkhart (2020)](https://doi.org/10.3847/2041-8213/ab8a32)

## CoreFinder snapshot

Download the pinned CoreFinder snapshot `core_snap042id001.pickle` into this directory. The forward example reads it through a path relative to its TOML file and renders dust polarization and OH Zeeman spectra. The tutorial gives the download and checksum commands. [CoreFinder snapshot](https://github.com/S-Yuan137/CoreFinder/blob/e28ef77c03b624b548e5e9427e202e055755042a/tests/core_snap042id001.pickle) · [Run the CoreFinder example](../../docs/forward.md#run-the-corefinder-example)

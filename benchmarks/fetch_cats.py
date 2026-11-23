"""Prepare a centered crop of the public CATS Cho-ENO b1p.1 t_900 snapshot."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.error import HTTPError
from urllib.request import urlopen

from astropy.io import fits
import numpy as np


_SOURCE_URL = "https://users.flatironinstitute.org/~bburkhart/data/CATS/MHD/256/b1p.1/t_900"
_SOURCE_SHA256 = {
    "dens": "b4eadb96fd712060f2228a9d2e0ec2635928571dc46c1185802379c700955945",
    "magx": "1c63a4da0c83a78a654ff0d37dcc064bbfaa8043d40708da7d255e63b4c30d74",
    "magy": "4529b785ed3cf57a6cbb7f0b2facdf3fec4682ddc918833d87436b58fca159c5",
    "magz": "2b3ea764cb1d19571f028664b55f8f896b92f974c11773698d9d437778e4ef36",
    "velx": "fb510713affe6a4ffe680836be6d9e7a47fa58533d1cea6adf3670bfdc503161",
    "vely": "e100463caca069ec0959822564f02e240ae974ca4503bd1f976d7cd4fa43d3d8",
    "velz": "ac7466c16d77fc3ba47c5cc7abf0a4f1a8a4ccbaa88787447b4e6c850d6bfd24",
}
_SOURCE_SHAPE = (256, 256, 256)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _open_source(filename):
    url = f"{_SOURCE_URL}/{filename}"
    try:
        return urlopen(url, timeout=60)
    except HTTPError as error:
        if error.code not in (429, 500, 502, 503, 504):
            raise
        error.close()
    # The catalog serves some files with the download query when the bare URL fails.
    return urlopen(f"{url}?download=1", timeout=60)


def _cached_source(field, cache_dir):
    filename = f"{field}_t900.fits.gz"
    source = cache_dir / filename
    expected_digest = _SOURCE_SHA256[field]
    if source.is_file() and _sha256(source) == expected_digest:
        return source

    print(f"Downloading {filename}", flush=True)
    with tempfile.TemporaryDirectory(dir=cache_dir) as temporary_dir:
        downloaded = Path(temporary_dir) / filename
        with _open_source(filename) as response, downloaded.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if _sha256(downloaded) != expected_digest:
            raise ValueError(f"Unexpected SHA-256 for {filename}")
        downloaded.replace(source)
    return source


def _read_crop(source, size):
    # For odd sizes, pick the crop one half-cell below the box midpoint.
    starts = tuple((length - size) // 2 for length in _SOURCE_SHAPE)
    slices = tuple(slice(start, start + size) for start in starts)
    with fits.open(source, memmap=False) as hdus:
        hdu = hdus[0]
        if hdu.shape != _SOURCE_SHAPE:
            raise ValueError(f"Expected FITS shape {_SOURCE_SHAPE} in {source}")
        # Read each gzip image sequentially. Copy the crop so the full image
        # can be released before opening the next component.
        # FITS axes here are (z, y, x). The benchmark uses (x, y, z).
        crop = np.array(hdu.data[slices].transpose(2, 1, 0), dtype=np.float32, copy=True)
    if crop.shape != (size,) * 3 or not np.all(np.isfinite(crop)):
        raise ValueError(f"Invalid crop in {source}")
    return crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="destination NPZ")
    parser.add_argument("--size", type=int, default=16, help="number of cells per side (default: 16)")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="directory for verified FITS downloads (default: cats-source beside the output)",
    )
    args = parser.parse_args()
    if not 1 <= args.size <= min(_SOURCE_SHAPE):
        parser.error(f"--size must be between 1 and {min(_SOURCE_SHAPE)}")
    cache_dir = args.cache_dir or args.output.parent / "cats-source"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fields = {
        field: _read_crop(_cached_source(field, cache_dir), args.size) for field in _SOURCE_SHA256
    }
    velocity = np.stack([fields[name] for name in ("velx", "vely", "velz")], axis=-1)
    magnetic_field = np.stack([fields[name] for name in ("magx", "magy", "magz")], axis=-1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary_dir:
        output = Path(temporary_dir) / args.output.name
        with output.open("wb") as stream:
            np.savez_compressed(
                stream, density=fields["dens"], velocity=velocity, magnetic_field=magnetic_field
            )
        output.replace(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

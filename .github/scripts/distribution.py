"""Plan stable releases and check the archives produced from this checkout."""

from email.parser import BytesParser
from pathlib import Path
import re
import sys
import tarfile
import tomllib
from urllib.parse import unquote, urlsplit
import zipfile


STABLE = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")


def plan(version, published):
    """Return whether the tested version is newer than every stable release."""
    if not STABLE.fullmatch(version):
        raise SystemExit(f"Expected a stable X.Y.Z project version, got {version!r}")
    versions = [tag[1:] for tag in published if tag.startswith("v") and STABLE.fullmatch(tag[1:])]
    if version in versions:
        return False
    if any(tuple(map(int, v.split("."))) > tuple(map(int, version.split("."))) for v in versions):
        raise SystemExit(f"Refusing to publish v{version} behind a newer release")
    return True


def check_metadata(metadata, version):
    message = BytesParser().parsebytes(metadata)
    if message["Name"].lower() != "jaxpolrt" or message["Version"] != version:
        raise SystemExit("Distribution metadata disagrees with pyproject.toml")
    prefix = f"https://github.com/S-Yuan137/JAXPolRT/blob/v{version}/"
    links = re.findall(r"\]\(([^)]+)\)", message.get_payload(decode=True).decode())
    if prefix + "docs/README.md" not in links:
        raise SystemExit("Missing versioned documentation link")
    for link in links:
        if not urlsplit(link).scheme:
            raise SystemExit(f"Relative README link in distribution: {link}")
        if link.startswith(prefix) and not Path(unquote(urlsplit(link[len(prefix):]).path)).exists():
            raise SystemExit(f"Missing README target: {link}")


def check_archives(version):
    stem = f"jaxpolrt-{version}"
    with zipfile.ZipFile(f"dist/{stem}-py3-none-any.whl") as wheel:
        check_metadata(wheel.read(f"{stem}.dist-info/METADATA"), version)
        entries = wheel.namelist()
    with tarfile.open(f"dist/{stem}.tar.gz") as source:
        check_metadata(source.extractfile(f"{stem}/PKG-INFO").read(), version)
        entries += [name.removeprefix(f"{stem}/") for name in source.getnames()]
    if any(name.startswith(("benchmarks/", "examples/data/")) for name in entries):
        raise SystemExit("Benchmark or example data found in the distribution")


if __name__ == "__main__":
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    if sys.argv[1:] == ["check"]:
        check_archives(version)
    else:
        published = Path(sys.argv[1]).read_text().splitlines()
        new = plan(version, published)
        print(f"version={version}")
        print(f"new={str(new).lower()}")

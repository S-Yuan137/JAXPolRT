"""Setuptools metadata for the versioned PyPI project description."""

from pathlib import Path
import re
import tomllib
from urllib.parse import quote, urlsplit

from setuptools import setup


REPOSITORY = "S-Yuan137/JAXPolRT"
GITHUB = f"https://github.com/{REPOSITORY}"
INLINE_LINK = re.compile(r"(?P<opening>!?\[[^\]\n]*\]\()(?P<target><[^>\n]+>|[^()\s]+)")


def versioned_readme(readme, tag):
    """Convert relative repository links for the PyPI renderer."""

    def resolve_link(match):
        opening, destination = match.group("opening", "target")
        enclosed = destination.startswith("<") and destination.endswith(">")
        reference = urlsplit(destination[1:-1] if enclosed else destination)
        if reference.scheme or reference.netloc or not reference.path:
            return match.group(0)

        if opening.startswith("!"):
            base = f"https://raw.githubusercontent.com/{REPOSITORY}/{tag}"
        else:
            base = f"{GITHUB}/blob/{tag}"
        path = quote(reference.path.removeprefix("./").lstrip("/"), safe="/%")
        absolute = urlsplit(f"{base}/{path}")
        return opening + absolute._replace(query=reference.query, fragment=reference.fragment).geturl()

    return INLINE_LINK.sub(resolve_link, readme)


root = Path(__file__).resolve().parent
with (root / "pyproject.toml").open("rb") as metadata:
    tag = f"v{tomllib.load(metadata)['project']['version']}"

setup(
    long_description=versioned_readme((root / "README.md").read_text(encoding="utf-8"), tag),
    long_description_content_type="text/markdown",
    project_urls={
        "Repository": GITHUB,
        "Documentation": f"{GITHUB}/blob/{tag}/docs/README.md",
        "Issues": f"{GITHUB}/issues",
        "Releases": f"{GITHUB}/releases",
    },
)

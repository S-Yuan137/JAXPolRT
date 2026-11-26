"""Compatibility imports for the CN benchmark catalog."""

from jaxpolrt.catalogs import (
    POLARIS_REVISION,
    AnomalousCatalog,
    ZeemanTransition,
    load_anomalous_catalog,
)

__all__ = ["POLARIS_REVISION", "AnomalousCatalog", "ZeemanTransition", "load_anomalous_catalog"]

"""Publication-quality molecular graphics."""

import logging
from importlib.metadata import version

from xyzrender.annotations import load_cmap
from xyzrender.api import Molecule, compute_void, load, measure, orient, render, render_gif
from xyzrender.config import build_config
from xyzrender.mol_surface import CavityVolume3D
from xyzrender.types import GIFResult, OverlayConfig, RenderConfig, StyleRegion, SVGResult, VoidParams

__version__ = version("xyzrender")

__all__ = [
    "CavityVolume3D",
    "GIFResult",
    "Molecule",
    "OverlayConfig",
    "RenderConfig",
    "SVGResult",
    "StyleRegion",
    "VoidParams",
    "__version__",
    "build_config",
    "compute_void",
    "configure_logging",
    "load",
    "load_cmap",
    "measure",
    "orient",
    "render",
    "render_gif",
]


def configure_logging(*, verbose: bool = False, debug: bool = False) -> None:
    """Enable console logging for the xyzrender package."""
    pkg_logger = logging.getLogger("xyzrender")
    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        pkg_logger.addHandler(handler)
    if debug:
        pkg_logger.setLevel(logging.DEBUG)
    elif verbose:
        pkg_logger.setLevel(logging.INFO)
    else:
        pkg_logger.setLevel(logging.WARNING)

"""gaussogram — a parsimonious adaptive time-frequency representation
(fast Gaussian S-transform / GFT)."""

from ._api import (
    BandLayout,
    CoeffAdjacency,
    CoeffGeometry,
    Gaussogram1d,
    coefficient_adjacency,
    coefficient_geometry,
    gft1d,
    gft1d_real,
    inverse_real,
    output_len,
    partitions,
    real_partitions,
    scheme_bands,
    to_grid,
    to_sparse_adjacency,
)
from ._phase import coefficient_phase
from ._records import PaddedSignal, coefficient_power, coefficient_valid, pad_signal

__all__ = [
    "BandLayout",
    "CoeffAdjacency",
    "CoeffGeometry",
    "Gaussogram1d",
    "PaddedSignal",
    "coefficient_power",
    "coefficient_valid",
    "pad_signal",
    "coefficient_adjacency",
    "to_sparse_adjacency",
    "coefficient_geometry",
    "coefficient_phase",
    "gft1d",
    "gft1d_real",
    "inverse_real",
    "output_len",
    "partitions",
    "real_partitions",
    "scheme_bands",
    "to_grid",
]

__version__ = "0.1.0"

"""
This file is part of PIConGPU.
Copyright 2026 PIConGPU contributors
Authors: Julian Lenz
License: GPLv3+
"""

import numpy as np
from pydantic import Field, field_validator

from ...pypicongpu import species, util
from .._copy_attributes import default_converts_to
from .Distribution import Distribution

_INT32_MIN = int(np.iinfo(np.int32).min)
_INT32_MAX = int(np.iinfo(np.int32).max)


@default_converts_to(
    species.operation.densityprofile.FromOpenPMD,
    conversions={
        "filename": "file_path",
    },
)
class FromOpenPMDDistribution(Distribution):
    """
    Load a species' density from a single scalar dataset in an openPMD file
    written by a previous run.

    ``file_path`` points to the openPMD file; ``dataset_name`` and
    ``iteration`` select the scalar density dataset. Its dimensionality must
    match the simulation's, its type must match the simulation's core precision
    set by :attr:`~picongpu.picmi.simulation.Simulation.picongpu_precision`,
    and only ``C`` data order is supported. All openPMD metadata is ignored
    except the mesh ``axisLabels`` attribute, which must be
    ``('x', 'y', 'z')`` or ``('z', 'y', 'x')`` for 3D (``('x', 'y')`` or
    ``('y', 'x')`` for 2D); when absent, x-y-z order is assumed.

    Stored values are used as-is, without unit conversion (openPMD unit
    metadata is ignored), and are assumed to be in ``BASE_DENSITY_SI`` units
    (see :attr:`~picongpu.picmi.simulation.Simulation.picongpu_base_density`).
    Cells without a file value use ``default_density``.

    ``offset`` (default ``(0, 0, 0)``, may be negative) shifts the data in
    cells: a file value at index ``i`` sets total cell ``i + offset``. For
    example, ``offset=(10, 0, 0)`` puts file index 0 in cell 10, and cells
    0-9 use ``default_density``. Total cell indices include all moving-window
    slides; the z component is ignored on a 2D grid.
    """

    file_path: str = Field(min_length=1, description="path to the openPMD input file (must not be empty)")

    dataset_name: str
    """name of the scalar density dataset inside the file"""

    iteration: int = Field(
        ge=0,
        le=_INT32_MAX,
        description="openPMD iteration to read (unrelated to the simulation's own iteration)",
    )

    offset: tuple[int, int, int] = (0, 0, 0)
    """offset in cells per x, y, z; may be negative"""

    default_density: float = 0.0
    """density for cells without a corresponding file value, in BASE_DENSITY_SI"""

    @field_validator("offset", mode="after")
    @classmethod
    def _validate_offset_range(cls, offset):
        if not all(_INT32_MIN <= component <= _INT32_MAX for component in offset):
            raise ValueError(
                f"All offset components must fit into a signed 32-bit integer "
                f"[{_INT32_MIN}, {_INT32_MAX}]. You gave: {offset}."
            )
        return offset

    def check(self, *_):
        """Reject ``fill_in=False``: this profile always fills in, loading the
        part of the file matching the current domain when the density profile is
        initialized."""
        util.unsupported("fill in not active", self.fill_in, True)

    def __call__(self, x, y, z):
        """Raise ``UnsupportedFeatureError``: the density is read and evaluated on
        the device and is not available as a Python expression."""
        raise util.UnsupportedFeatureError(
            "evaluating the FromOpenPMDDistribution density in Python (it is evaluated on the device)",
            (x, y, z),
        )

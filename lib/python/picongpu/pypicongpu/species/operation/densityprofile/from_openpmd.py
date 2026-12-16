"""
This file is part of PIConGPU.
Copyright 2026 PIConGPU contributors
Authors: Julian Lenz
License: GPLv3+
"""

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator

from ....grid import Vec3_int

_INT32_MIN = int(np.iinfo(np.int32).min)
_INT32_MAX = int(np.iinfo(np.int32).max)


class FromOpenPMD(BaseModel):
    """
    Density values loaded from a single scalar dataset in an openPMD file of a
    previous run.

    The dataset must have the same dimensionality as the simulation and ``C``
    data order. All openPMD metadata is ignored except the mesh ``axisLabels``
    attribute, which must be ``('x', 'y', 'z')`` or ``('z', 'y', 'x')`` for 3D
    (``('x', 'y')`` or ``('y', 'x')`` for 2D); when absent, x-y-z order is
    assumed. Stored values are used as-is, without unit conversion, in
    ``BASE_DENSITY_SI`` units. Cells without a file value use
    ``default_density``.

    ``offset`` (default ``(0, 0, 0)``, may be negative) shifts the data in
    cells: a file value at index ``i`` sets total cell ``i + offset``. For
    example, ``offset=(10, 0, 0)`` puts file index 0 in cell 10, and cells
    0-9 use ``default_density``. Total cell indices include all moving-window
    slides; the z component is ignored on a 2D grid.

    The profile needs one temporary field slot (``fieldTmpNumSlots >= 1``),
    which the generated setup reserves automatically.
    """

    type_fromopenpmd: Literal[True] = True

    filename: str = Field(min_length=1)
    """path to the openPMD input file (must not be empty)"""

    dataset_name: str
    """name of the scalar density dataset inside the file"""

    iteration: int = Field(ge=0, le=_INT32_MAX)
    """openPMD iteration to read (unrelated to the simulation's own iteration)"""

    offset: Vec3_int = (0, 0, 0)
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

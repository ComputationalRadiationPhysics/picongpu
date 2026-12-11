"""
This file is part of PIConGPU.
Copyright 2026 PIConGPU contributors
Authors: Julian Lenz
License: GPLv3+
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ....grid import Vec3_int

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


class FromOpenPMD(BaseModel):
    """
    Density values loaded from an openPMD file of a previous run.

    Binds the native ``densityProfiles::FromOpenPMDImpl``. A single scalar
    dataset is read; its orientation follows the openPMD ``axisLabels`` and
    ``dataOrder`` metadata (only the native ``C`` data order is supported).

    A value at file index ``i`` sets the density of total cell ``i + offset``
    (equivalently, total cell ``T`` reads file index ``T - offset``), so a
    positive ``offset`` means the file values start at file index ``offset``. In
    the compressed native phrasing, each file value is the density at "total
    cell index - offset".

    The native build-time option to leave the filename empty and supply a
    "runtime density file" via the command line is not represented here; a real
    ``filename`` is required.
    """

    type_fromopenpmd: Literal[True] = True

    filename: str = Field(min_length=1)
    """path to the openPMD input file (must not be empty)"""

    dataset_name: str
    """name of the scalar density dataset inside the file"""

    iteration: int = Field(ge=0, le=_INT32_MAX)
    """openPMD iteration to read (unrelated to the simulation's own iteration)"""

    offset: Vec3_int = (0, 0, 0)
    """offset in cells (total cell index - offset) per x, y, z; may be negative"""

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

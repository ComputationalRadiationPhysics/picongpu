"""
This file is part of PIConGPU.
Copyright 2026 PIConGPU contributors
Authors: Julian Lenz
License: GPLv3+
"""

from typing import Literal

from pydantic import BaseModel, Field

from ....grid import Vec3_int


class FromOpenPMD(BaseModel):
    """
    Density values loaded from an openPMD file of a previous run.

    Binds the native ``densityProfiles::FromOpenPMDImpl``. A single scalar
    dataset is read; its orientation follows the openPMD ``axisLabels`` and
    ``dataOrder`` metadata (only the native ``C`` data order is supported).

    The native build-time option to leave the filename empty and supply a
    "runtime density file" via the command line is not represented here; a real
    ``filename`` is required.
    """

    type_fromopenpmd: Literal[True] = True

    filename: str = Field(min_length=1)
    """path to the openPMD input file (must not be empty)"""

    datasetName: str
    """name of the scalar density dataset inside the file"""

    iteration: int = Field(ge=0, le=2**32 - 1)
    """openPMD iteration to read (unrelated to the simulation's own iteration)"""

    offset: Vec3_int = (0, 0, 0)
    """offset in cells (total cell index - offset) per x, y, z; may be negative"""

    defaultDensity: float = 0.0
    """density for cells without a corresponding file value, in BASE_DENSITY_SI"""

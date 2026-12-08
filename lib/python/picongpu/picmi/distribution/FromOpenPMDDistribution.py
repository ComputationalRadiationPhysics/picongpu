"""
This file is part of PIConGPU.
Copyright 2026 PIConGPU contributors
Authors: Julian Lenz
License: GPLv3+
"""

from pydantic import Field

from ...pypicongpu import species, util
from .._copy_attributes import default_converts_to
from .Distribution import Distribution


@default_converts_to(
    species.operation.densityprofile.FromOpenPMD,
    conversions={
        "filename": "file_path",
        "datasetName": "dataset_name",
        "defaultDensity": "default_density",
    },
)
class FromOpenPMDDistribution(Distribution):
    """
    Seed a species' density from the openPMD data of a previous run.

    The density field is read through PIConGPU's ``CreateDensity`` path (not as
    a particle list): every value in the selected scalar dataset defines the
    density in the cell with the corresponding total cell index minus
    ``offset``. Cells without a matching file value use ``default_density``.

    Only a single dataset is read and its orientation follows the native
    ``axisLabels``/``dataOrder`` handling (only the ``C`` data order is
    supported). No openPMD unit metadata is interpreted; the density values are
    in units of the simulation's ``BASE_DENSITY_SI``.

    The native option to leave the filename empty and supply a "runtime density
    file" via the command line is not exposed through PICMI; pass a real
    ``file_path``.
    """

    file_path: str = Field(min_length=1, description="path to the openPMD input file")
    """path to the openPMD input file (must not be empty)"""

    dataset_name: str
    """name of the scalar density dataset inside the file"""

    iteration: int = Field(
        ge=0,
        le=2**32 - 1,
        description="openPMD iteration to read (unrelated to the simulation's own iteration)",
    )

    offset: tuple[int, int, int] = (0, 0, 0)
    """offset in cells (total cell index - offset) per x, y, z; may be negative"""

    default_density: float = 0.0
    """density for cells without a corresponding file value, in BASE_DENSITY_SI"""

    def check(self, *_):
        """Reject deactivating fill-in (``fill_in=False``): the native profile always fills in,
        re-loading the file part matching the current domain position whenever the functor is
        instantiated."""
        util.unsupported("fill in not active", self.fill_in, True)

    def __call__(self, x, y, z):
        """
        Density from an openPMD file cannot be evaluated in Python.

        The profile is read and evaluated on the device from the file's dataset;
        there is no closed-form Python expression to call.
        """
        raise util.UnsupportedFeatureError(
            "evaluating the FromOpenPMDDistribution density in Python (it is evaluated on the device)",
            (x, y, z),
        )

"""
This file is part of PIConGPU.
Copyright 2026 PIConGPU contributors
Authors: Julian Lenz
License: GPLv3+
"""

from pydantic import Field, field_validator

from ...pypicongpu import species, util
from .._copy_attributes import default_converts_to
from .Distribution import Distribution

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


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
    a particle list): a value at file index ``i`` sets the density of total cell
    ``i + offset`` (equivalently, total cell ``T`` reads file index
    ``T - offset``), so a positive ``offset`` means the file values start at
    file index ``offset``. In the compressed native phrasing, each file value is
    the density at "total cell index - offset". Cells without a matching file
    value use ``default_density``.

    Only a single dataset is read and its orientation follows the native
    ``axisLabels``/``dataOrder`` handling (only the ``C`` data order is
    supported). No openPMD unit metadata is interpreted; the density values are
    in units of the simulation's ``BASE_DENSITY_SI``.

    The native option to leave the filename empty and supply a "runtime density
    file" via the command line is not exposed through PICMI; pass a real
    ``file_path``.
    """

    file_path: str = Field(min_length=1, description="path to the openPMD input file (must not be empty)")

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

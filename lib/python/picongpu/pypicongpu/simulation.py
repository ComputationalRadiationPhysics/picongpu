"""
This file is part of PIConGPU.
Copyright 2021-2025 PIConGPU contributors
Authors: Hannes Troepgen, Brian Edward Marre, Julian Lenz
License: GPLv3+
"""

import math
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)

from picongpu.pypicongpu.collision import CollisionalPhysicsSetup
from picongpu.pypicongpu.output.radiation import RadiationPlugin
from picongpu.pypicongpu.output.timestepspec import TimeStepSpec
from picongpu.pypicongpu.particle_functor.particle_functor import ParticleFunctor
from picongpu.pypicongpu.species.constant.synchrotron import SynchrotronParams
from picongpu.pypicongpu.species.operation import AnyOperation, SimpleDensity
from picongpu.pypicongpu.species.operation.densityprofile import FromOpenPMD
from picongpu.pypicongpu.species.species import Species

from .backgroundfield import BackgroundField
from .customuserinput import CustomUserInput
from .field_solver import AnySolver
from .grid import AnyGrid
from .laser import AnyLaser
from .memory import MemoryConfig
from .movingwindow import MovingWindow
from .output import AnyPlugin, OpenPMDPlugin
from .precision_config import PrecisionConfig
from .rendering import RenderedObject
from .walltime import Walltime


def _default_min_weighting(value: float | None) -> float:
    """Fall back to PIConGPU's C++ default (10.0) when no weighting is given (unit: none)."""
    return 10.0 if value is None else value


def _validate_min_weighting(value: float) -> float:
    """Reject non-positive and non-finite weightings; mirrors the C++ MIN_WEIGHTING assumption (unit: none)."""
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"Minimum weighting must be finite and > 0, not {value=}.")
    return value


class Simulation(RenderedObject, BaseModel):
    """
    Represents all parameters required to build & run a PIConGPU simulation.

    Most of the individual parameters are delegated to other objects held as
    attributes.

    To run a Simulation object pass it to the Runner (for details see there).
    """

    base_density: float
    """value to normalise densities"""

    delta_t_si: float
    """Width of a single timestep, given in seconds."""

    time_steps: int
    """Total number of time steps to be executed."""

    grid: AnyGrid
    """Used grid Object"""

    laser: list[AnyLaser] | None
    """List of laser objects to use in the simulation, or None to disable lasers"""

    background_field: BackgroundField | None = None
    """
    Background field applied to the grid E and B fields (see BackgroundField),
    or None to disable the field background.

    A background field is added to the fields around the particle push, i.e.
    it affects the particles but is not evolved by the field solver itself.
    """

    solver: AnySolver
    """Used Solver"""

    typical_ppc: int
    """
    typical number of macro particles spawned per cell, >=1

    used for normalization of units
    """

    customuserinput: list[CustomUserInput] | None
    """
    object that contains additional user specified input parameters to be used in custom templates

    @attention custom user input is global to the simulation
    """

    moving_window: MovingWindow | None
    """used moving Window, set to None to disable"""

    walltime: Walltime
    """time limit of the simulation run"""

    binomial_current_interpolation: bool
    """switch on a binomial current interpolation"""

    output: list[AnyPlugin] | None
    species: list[Species]
    init_operations: list[AnyOperation]
    synchrotron_params: SynchrotronParams = SynchrotronParams()
    collisional_physics: CollisionalPhysicsSetup = CollisionalPhysicsSetup()
    particle_filters: list[ParticleFunctor] = Field(default_factory=list)

    min_weighting: Annotated[
        float, BeforeValidator(_default_min_weighting), AfterValidator(_validate_min_weighting)
    ] = 10.0
    """
    minimum macro-particle weighting below which particles are not created / are deleted, unit: none

    rendered as ``MIN_WEIGHTING`` into ``include/picongpu/param/particle.param``;
    defaults to PIConGPU's C++ default of 10.0
    """

    precision: Literal[32, 64] = 32
    """
    floating point precision of the simulation core (see ``precision.param``)

    32 -> ``precision32Bit`` (single precision, default), 64 -> ``precision64Bit``
    (double precision). Controls ``namespace precisionPIConGPU`` in the generated
    ``include/picongpu/param/precision.param``.
    """

    precision_overrides: PrecisionConfig = PrecisionConfig()
    """per-namespace precision overrides rendered into ``precision.param`` (see ``PrecisionConfig``)."""

    memory_config: MemoryConfig = MemoryConfig()
    """memory / exchange-buffer knobs rendered into ``memory.param`` (see ``MemoryConfig``)."""

    @computed_field
    def precisionSqrt(self) -> str:
        return (
            "precisionPIConGPU"
            if self.precision_overrides.sqrt == "core"
            else f"precision{self.precision_overrides.sqrt}Bit"
        )

    @computed_field
    def precisionExp(self) -> str:
        return (
            "precisionPIConGPU"
            if self.precision_overrides.exp == "core"
            else f"precision{self.precision_overrides.exp}Bit"
        )

    @computed_field
    def precisionTrigonometric(self) -> str:
        return (
            "precisionPIConGPU"
            if self.precision_overrides.trig == "core"
            else f"precision{self.precision_overrides.trig}Bit"
        )

    @field_validator("output", mode="after")
    @classmethod
    def _output_validation(cls, outputs):
        # The radiation plugin expects to always have content in its param file,
        # so we'll always add a RadiationPlugin to make them appear.
        default = [
            RadiationPlugin(
                species=[],
                period=TimeStepSpec([]),
                config={"observer": {"N_observer": 1, "index_to_direction": lambda _: [1, 0, 0]}},
            )
        ]
        if outputs is None:
            return default
        if not any(isinstance(o, RadiationPlugin) for o in outputs):
            return outputs + default
        return outputs

    @model_validator(mode="after")
    def _validate_from_openpmd_field_tmp_slots(self):
        """FromOpenPMD density profiles read into a temporary field and need at least one fieldTmp slot."""
        uses_from_openpmd = any(
            isinstance(operation, SimpleDensity) and isinstance(operation.profile, FromOpenPMD)
            for operation in self.init_operations
        )
        num_slots = self.collisional_physics.num_tmp_field_slots
        if uses_from_openpmd and num_slots <= 0:
            raise ValueError(
                "FromOpenPMD density profiles require at least one FieldTmp slot "
                f"(fieldTmpNumSlots > 0), but the collision setup reserves {num_slots}."
            )
        return self

    @field_serializer("customuserinput")
    def _render_custom_user_input_list(self, value) -> dict[str, Any] | None:
        if value is None:
            return None
        custom_rendering_context = {"tags": []}

        for entry in value:
            add_context = entry.get_rendering_context()
            tags = entry.get_tags()

            entry.check_does_not_change_existing_key_values(custom_rendering_context, add_context)
            entry.check_tags(custom_rendering_context["tags"], tags)

            custom_rendering_context.update(add_context)
            custom_rendering_context["tags"].extend(tags)

        return custom_rendering_context

    def spread_directory_information(self, setup_dir):
        for plugin in self.output or []:
            if isinstance(plugin, OpenPMDPlugin):
                plugin.setup_dir = Path(setup_dir)

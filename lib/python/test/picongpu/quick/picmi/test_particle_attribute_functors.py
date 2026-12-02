"""
This file is part of PIConGPU.
Copyright 2026 PIConGPU contributors
Authors: chillenzer-agents
License: GPLv3+

Render coverage for the extended particle-attribute registry.

The test exercises a representative scalar (``"id"`` / ``particleId``), bool
(``"radiation mask"`` / ``radiationMask``) and vector (``"E"`` / ``probeE``)
attribute through a Binning diagnostic and a derived field.  It only generates
the input file and mounts nothing, so it runs in the quick suite without a
PIConGPU build or a simulation run.

``totalCellIdx`` is intentionally not covered: the openPMD plugin appends it to
its particle list unconditionally, so exposing it as a species attribute would
trigger a duplicate-attribute static assert.
"""

import tempfile
from pathlib import Path

from picongpu.picmi import (
    Cartesian3DGrid,
    ElectromagneticSolver,
    GriddedLayout,
    Simulation,
    Species,
    UniformDistribution,
)
from picongpu.picmi.diagnostics import BinSpec, Binning, BinningAxis, DerivedFieldDump
from picongpu.picmi.particle_functor import (
    FilteredSpecies,
    MacroParticle,
    ParticleFilter,
    ParticleFunctor,
)

NUMBER_OF_CELLS = [16, 16, 16]
UPPER_BOUNDARY = [16.0, 16.0, 16.0]

LAYOUT = GriddedLayout(n_macroparticles_per_cell=[1, 1, 1])
SPECIES = Species(
    name="extended_attributes",
    particle_type="electron",
    initial_distribution=UniformDistribution(density=1.0e23),
    particle_shape="other:counter",
)


@ParticleFunctor
def particle_id(particle: MacroParticle):
    return particle.get("id")


@ParticleFunctor
def probe_e_x(particle: MacroParticle):
    return particle.get("E")[0]


@ParticleFunctor
def position_x(particle: MacroParticle):
    return particle.get("position", origin="cell")[0]


@ParticleFunctor
def deposition(particle: MacroParticle):
    return 1.0


@ParticleFilter
def radiation_marked(particle: MacroParticle) -> bool:
    return particle.get("radiation mask")


def build_simulation():
    simulation = Simulation(
        max_steps=0,
        solver=ElectromagneticSolver(
            method="Yee",
            cfl=1.0,
            grid=Cartesian3DGrid(
                number_of_cells=NUMBER_OF_CELLS,
                lower_bound=[0, 0, 0],
                upper_bound=UPPER_BOUNDARY,
                lower_boundary_conditions=["open", "open", "open"],
                upper_boundary_conditions=["open", "open", "open"],
            ),
        ),
    )
    simulation.add_species(SPECIES, LAYOUT)
    filtered = FilteredSpecies(species=SPECIES, functor=radiation_marked)
    simulation.diagnostics = [
        Binning(
            name="particleIdHistogram",
            deposition_functor=deposition,
            axes=[
                BinningAxis(
                    functor=particle_id,
                    bin_spec=BinSpec(kind="linear", start=0, stop=1000, nsteps=10),
                )
            ],
            species=filtered,
        ),
        DerivedFieldDump(species=filtered, functor=probe_e_x),
        DerivedFieldDump(species=SPECIES, functor=position_x),
        DerivedFieldDump(species=SPECIES, functor=particle_id),
    ]
    return simulation


def test_extended_attributes_render():
    simulation = build_simulation()
    # Rendering itself must already succeed and carry the registry types/units.
    rendered = particle_id.get_as_pypicongpu(mode="Binning")
    assert rendered.return_type == "uint64_t"
    assert probe_e_x.get_as_pypicongpu(mode="DerivedField").get_unit_cpp == "sim.unit.eField()"
    assert position_x.get_as_pypicongpu(mode="DerivedField").get_unit_cpp == "1."

    # Generating the input file mounts the registry attributes on the species.
    # No simulation run is involved.
    with tempfile.TemporaryDirectory() as tmpdir:
        setup_dir = Path(tmpdir) / "setup"
        simulation.write_input_file(setup_dir)
        species_definition = (setup_dir / "include" / "picongpu" / "param" / "speciesDefinition.param").read_text()
    # The species must carry all three accessed attributes.  ``totalCellIdx`` is
    # deliberately absent: the openPMD plugin adds it to its own particle list,
    # so declaring it on the species would duplicate the attribute.
    for attribute in ("particleId", "radiationMask", "probeE"):
        assert attribute in species_definition

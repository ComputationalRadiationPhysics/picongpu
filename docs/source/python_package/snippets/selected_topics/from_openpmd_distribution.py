#!/usr/bin/env python
# /// script
# dependencies = [
#   "picongpu @ git+https://github.com/ComputationalRadiationPhysics/picongpu@dev#subdirectory=lib/python"
# ]
# ///
"""
This file is part of PIConGPU.
Copyright 2026 PIConGPU contributors
Authors: Julian Lenz
License: GPLv3+

Seeds a species' density from the openPMD output of a previous run.
"""

# Illustrative snippet: it only configures the profile and writes the input
# files. Running the resulting setup requires an openPMD file from a previous
# run, which the user must supply -- no such file ships with PIConGPU. The
# documentation test harness only generates these inputs.

from pathlib import Path

from picongpu import picmi

grid = picmi.Cartesian3DGrid(
    number_of_cells=[128, 128, 128],
    lower_bound=[0.0, 0.0, 0.0],
    upper_bound=[5e-5, 5e-5, 5e-5],
    lower_boundary_conditions=["periodic", "periodic", "periodic"],
    upper_boundary_conditions=["periodic", "periodic", "periodic"],
)
solver = picmi.ElectromagneticSolver(method="Yee", cfl=0.7, grid=grid)

# reuse the electron density field written by an earlier run
density = picmi.FromOpenPMDDistribution(
    file_path="previous_run/density.h5",
    dataset_name="e_density",
    iteration=100,
    offset=[0, 0, 0],
    default_density=0.0,
)

electrons = picmi.Species(
    name="electrons",
    particle_type="electron",
    initial_distribution=density,
)
layout = picmi.PseudoRandomLayout(n_macroparticles_per_cell=2)

simulation = picmi.Simulation(
    max_steps=500,
    solver=solver,
    species=[electrons],
    layouts=[layout],
)

simulation.write_input_file(Path("from_openpmd_distribution_setup"))

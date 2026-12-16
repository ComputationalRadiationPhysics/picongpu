"""
This file is part of PIConGPU.
Copyright 2026 PIConGPU contributors
Authors: Julian Lenz
License: GPLv3+
"""

import pytest
from pydantic import ValidationError

from picongpu import picmi, templates
from picongpu.pypicongpu.collision import CollisionalPhysicsSetup
from picongpu.picmi.grid import Cartesian2DGrid, Cartesian3DGrid
from picongpu.pypicongpu import species
from picongpu.pypicongpu.rendering.renderer import Renderer
from picongpu.pypicongpu.util import UnsupportedFeatureError

ARBITRARY_GRID = Cartesian3DGrid(
    lower_bound=[0, 0, 0],
    upper_bound=[1, 1, 1],
    number_of_cells=[8, 8, 8],
    lower_boundary_conditions=["periodic", "periodic", "periodic"],
    upper_boundary_conditions=["periodic", "periodic", "periodic"],
)

ARBITRARY_GRID_2D = Cartesian2DGrid(
    lower_bound=[0, 0],
    upper_bound=[1, 1],
    number_of_cells=[16, 16],
    lower_boundary_conditions=["periodic", "periodic"],
    upper_boundary_conditions=["periodic", "periodic"],
)

_ARBITRARY_VALUES = {
    "file_path": "previous_run/density.h5",
    "dataset_name": "e_density",
    "iteration": 7,
    "offset": [1, -2, 3],
    "default_density": 0.25,
}


def _distribution(**kwargs):
    return picmi.FromOpenPMDDistribution(**dict(_ARBITRARY_VALUES) | kwargs)


def _simulation(distribution=None, grid=ARBITRARY_GRID):
    solver = picmi.ElectromagneticSolver(method="Yee", grid=grid)
    electrons = picmi.Species(
        name="electrons",
        particle_type="electron",
        initial_distribution=_distribution() if distribution is None else distribution,
    )
    return picmi.Simulation(
        time_step_size=1,
        max_steps=4,
        solver=solver,
        species=[electrons],
        layouts=[picmi.PseudoRandomLayout(n_macroparticles_per_cell=1)],
    )


def _render(template_name, sim=None):
    sim = _simulation() if sim is None else sim
    context = Renderer.get_context_preprocessed(sim.get_as_pypicongpu().get_rendering_context())
    template = (templates.path() / "include/picongpu/param" / f"{template_name}.mustache").read_text()
    return Renderer.get_rendered_template(context, template)


def test_full_translation():
    """the PICMI fields map onto the native FromOpenPMD parameter names"""
    pypic = _distribution().get_as_pypicongpu(ARBITRARY_GRID)
    assert isinstance(pypic, species.operation.densityprofile.FromOpenPMD)
    assert pypic.filename == "previous_run/density.h5"
    assert pypic.dataset_name == "e_density"
    assert pypic.iteration == 7
    assert pypic.offset == (1, -2, 3)
    assert pypic.default_density == 0.25


def test_negative_iteration_rejected():
    with pytest.raises(ValidationError):
        _distribution(iteration=-1)


def test_iteration_upper_bound_rejected():
    """iteration is bounded by the signed 32-bit range: 2**31 is out of range on both sides"""
    with pytest.raises(ValidationError):
        _distribution(iteration=2**31)
    with pytest.raises(ValidationError):
        species.operation.densityprofile.FromOpenPMD(filename="density.h5", dataset_name="e_density", iteration=2**31)


def test_iteration_upper_bound_renders():
    """the accepted upper bound 2**31 - 1 renders as that literal uint32_t value"""
    rendered = _render("density.param", _simulation(_distribution(iteration=2**31 - 1)))
    assert "static constexpr uint32_t iteration = 2147483647;" in rendered


def test_empty_file_path_rejected():
    with pytest.raises(ValidationError):
        _distribution(file_path="")


def test_call_not_supported():
    """density from a file is evaluated on the device, not in Python"""
    with pytest.raises(UnsupportedFeatureError, match="evaluated on the device"):
        _distribution()(0.0, 0.0, 0.0)


def test_offset_arity():
    for offset in [(1, 2), (0, 0, 0, 0)]:
        with pytest.raises(ValidationError):
            _distribution(offset=offset)


def test_fill_in_not_active():
    """deactivating fill-in is rejected: the native profile always fills in, re-loading the
    file part matching the current domain position whenever the functor is instantiated"""
    with pytest.raises(UnsupportedFeatureError, match="fill in"):
        _distribution(fill_in=False).get_as_pypicongpu(ARBITRARY_GRID)


@pytest.mark.parametrize("missing", ["file_path", "dataset_name", "iteration"])
def test_mandatory(missing):
    """each of file_path, dataset_name and iteration is required"""
    values = {key: value for key, value in _ARBITRARY_VALUES.items() if key != missing}
    with pytest.raises(ValidationError):
        picmi.FromOpenPMDDistribution(**values)


def test_pypicongpu_rejects_empty_filename():
    """the pypicongpu model enforces Field(min_length=1) on filename itself"""
    with pytest.raises(ValidationError):
        species.operation.densityprofile.FromOpenPMD(filename="", dataset_name="e_density", iteration=0)


def test_offset_int32_bounds():
    """DataSpace holds int32: components outside [-2**31, 2**31 - 1] are rejected on both models"""
    with pytest.raises(ValidationError):
        _distribution(offset=(2**31, 0, 0))
    with pytest.raises(ValidationError):
        species.operation.densityprofile.FromOpenPMD(
            filename="density.h5", dataset_name="e_density", iteration=0, offset=(-(2**31) - 1, 0, 0)
        )
    # the inclusive bounds themselves are accepted
    assert _distribution(offset=(2**31 - 1, -(2**31), 0)).offset == (2**31 - 1, -(2**31), 0)


def test_used_as_species_density_input():
    """the profile flows through CreateDensity / SimpleDensity as usual"""
    operations = _simulation().get_as_pypicongpu().init_operations
    density_operations = [op for op in operations if isinstance(op, species.operation.SimpleDensity)]
    assert len(density_operations) == 1
    assert isinstance(density_operations[0].profile, species.operation.densityprofile.FromOpenPMD)


def test_from_openpmd_requires_field_tmp_slot():
    """the generated setup reserves at least one FieldTmp slot for a FromOpenPMD profile"""
    pypic = _simulation().get_as_pypicongpu()
    assert pypic.collisional_physics.num_tmp_field_slots >= 1


def test_from_openpmd_rejected_without_field_tmp_slot(monkeypatch):
    """validation rejects a FromOpenPMD profile when no FieldTmp slot is reserved"""
    monkeypatch.setattr(CollisionalPhysicsSetup, "num_tmp_field_slots", property(lambda self: 0))
    with pytest.raises(ValidationError, match="FromOpenPMD.*FieldTmp slot"):
        _simulation().get_as_pypicongpu()


def test_other_profiles_do_not_require_field_tmp_slot(monkeypatch):
    """the FieldTmp slot requirement is specific to FromOpenPMD profiles"""
    monkeypatch.setattr(CollisionalPhysicsSetup, "num_tmp_field_slots", property(lambda self: 0))
    pypic = _simulation(picmi.UniformDistribution(density=42)).get_as_pypicongpu()
    assert pypic.collisional_physics.num_tmp_field_slots == 0


def test_density_param_renders_native_struct():
    """the mustache branch emits the FromOpenPMDParam struct and guarded alias"""
    rendered = _render("density.param")
    assert "struct init_species_electrons_FromOpenPMDParam" in rendered
    assert 'static constexpr char const* filename = "previous_run/density.h5";' in rendered
    assert 'static constexpr char const* datasetName = "e_density";' in rendered
    assert "static constexpr uint32_t iteration = 7;" in rendered
    assert "DataSpace<DIM3>(1, -2, 3).shrink<simDim>()" in rendered
    assert "static constexpr float_X defaultDensity = static_cast<float_X>(0.25);" in rendered
    # native shape: the param struct is unconditional, only the alias is guarded
    struct_start = rendered.index("struct init_species_electrons_FromOpenPMDParam")
    guard_start = rendered.index("#if (ENABLE_OPENPMD == 1)")
    alias_start = rendered.index("using init_species_electrons = FromOpenPMDImpl<")
    assert struct_start < guard_start < alias_start
    # the *specific* alias sits inside the openPMD guard, followed by a diagnostic
    assert (
        "#if (ENABLE_OPENPMD == 1)\n"
        "            using init_species_electrons = FromOpenPMDImpl<init_species_electrons_FromOpenPMDParam>;\n"
        "#else"
    ) in rendered
    assert (
        '#error "FromOpenPMD density profile requires a PIConGPU build with the openPMD API (ENABLE_OPENPMD=1)"'
    ) in rendered


def test_defaults_render_as_native_literals():
    """default_density=0.0 and offset=(0, 0, 0) render as the expected literals"""
    rendered = _render("density.param", _simulation(_distribution(default_density=0.0, offset=(0, 0, 0))))
    assert "static constexpr float_X defaultDensity = static_cast<float_X>(0.0);" in rendered
    assert "DataSpace<DIM3>(0, 0, 0).shrink<simDim>()" in rendered


def test_2d_grid_renders_shrunk_offset():
    """on a 2D grid the full DIM3 offset is emitted and shrunk with simDim; setup renders"""
    rendered = _render("density.param", _simulation(grid=ARBITRARY_GRID_2D))
    # the z component is present in the DIM3 literal but ignored by shrink<simDim>() in 2D
    assert "DataSpace<DIM3>(1, -2, 3).shrink<simDim>()" in rendered
    assert "struct init_species_electrons_FromOpenPMDParam" in rendered


def test_two_species_get_distinct_from_openpmd_aliases():
    """each species gets its own param struct/alias, with no name collision"""
    solver = picmi.ElectromagneticSolver(method="Yee", grid=ARBITRARY_GRID)
    sim = picmi.Simulation(
        time_step_size=1,
        max_steps=4,
        solver=solver,
        species=[
            picmi.Species(name="electrons", particle_type="electron", initial_distribution=_distribution()),
            picmi.Species(name="protons", particle_type="proton", initial_distribution=_distribution()),
        ],
        layouts=[picmi.PseudoRandomLayout(n_macroparticles_per_cell=1)] * 2,
    )
    rendered = _render("density.param", sim)
    assert "struct init_species_electrons_FromOpenPMDParam" in rendered
    assert "struct init_species_protons_FromOpenPMDParam" in rendered
    assert "using init_species_electrons = FromOpenPMDImpl<init_species_electrons_FromOpenPMDParam>;" in rendered
    assert "using init_species_protons = FromOpenPMDImpl<init_species_protons_FromOpenPMDParam>;" in rendered

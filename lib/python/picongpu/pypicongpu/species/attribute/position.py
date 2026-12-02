"""
This file is part of PIConGPU.
Copyright 2021-2024 PIConGPU contributors
Authors: Hannes Troepgen, Brian Edward Marre
License: GPLv3+
"""

from .attribute import Attribute

# ``position`` is special: the same stored value is exposed in one of three
# units, each with a different dimension and scalar ``getUnit()`` factor.
# ``getUnit()`` returns a single float, so the (anisotropic) cell size cannot
# be represented per axis; the factor assumes an isotropic cell.  This is the
# scalar functor view of the per-axis stored-value traits below.  The functor
# implementation and the generated documentation table both read this map.
POSITION_ACCESS_UNITS = {
    # in-cell/world cell indices: dimensionless
    "cell": ((0.0,) * 7, "1."),
    # already multiplied by the SI cell size: metres
    "si": ((1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "1."),
    # multiplied by the PIC cell size: internal length units
    "pic": ((1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "sim.unit.length()"),
}


class Position(Attribute):
    """
    Position of a macroparticle

    ``unit_dimension`` and ``unit`` mirror the C++ traits of the *stored*
    ``position<T>`` value (``UnitDimension``/``Unit`` in
    ``speciesAttributes.unitless``): length, with a per-axis SI factor.  A
    ``getUnit()`` expression is a scalar, so a functor access cannot use this
    directly; its per-access units (``cell``/``si``/``pic``) are defined in
    :data:`POSITION_ACCESS_UNITS`, which describes the functor view of this
    stored value.
    """

    picongpu_name: str = "position<position_pic>"
    cpp_type: str = "floatD_X"
    n_components: int = 3
    # UnitDimension<position<T>>: length (L).
    unit_dimension: tuple = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    # Unit<position<T>>: per-axis SI factor (anisotropic cell size); not a
    # scalar getUnit() expression, see the docstring and the picmi-side map.
    unit: str = "sim.pic.getCellSize() * sim.unit.length()"

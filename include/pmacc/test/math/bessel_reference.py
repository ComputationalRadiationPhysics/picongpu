#!/usr/bin/env python3
# Copyright 2026 Alexander Debus
#
# This file is part of PMacc.
#
# PMacc is free software: you can redistribute it and/or modify
# it under the terms of either the GNU General Public License or
# the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# PMacc is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License and the GNU Lesser General Public License
# for more details.
#
# You should have received a copy of the GNU General Public License
# and the GNU Lesser General Public License along with PMacc.
# If not, see <http://www.gnu.org/licenses/>.

"""Generate BesselReference.hpp with reference values for the complex
Bessel functions J0 and J1 and their exponentially scaled forms,
exp(-abs(Im(z))) * Jn(z), for host and accelerator accuracy tests.

References are evaluated independently with mpmath at a minimum of
100 decimal digits, with additional precision for extreme arguments.
Input coordinates are converted to exact integer ratios before
evaluation. Each stored binary64 reference must remain unchanged
when the working precision is increased by another 80 decimal digits.
Python and mpmath are needed only to regenerate the reference header.

Samples cover zero and tiny arguments, real and imaginary axes,
neighborhoods of zeros, algorithm transition boundaries, legacy
cutoffs, large real phases, and exponential growth near and beyond
the unscaled overflow range. Common samples have coordinates exactly
representable in float and double; additional samples exercise double
precision. The C++ tests extend the samples to all four quadrants
using parity and conjugation identities.

Run: python3 include/pmacc/test/math/bessel_reference.py
"""

# Developed with AI assistance.

from datetime import date
from pathlib import Path
import math
import struct

import mpmath as mp


def exact(value):
    numerator, denominator = value.as_integer_ratio()
    return mp.mpf(numerator) / denominator


def float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def cases():
    # All common coordinates are exactly representable in both float and double.
    common = [(0.0, 0.0, True), (2.0**-100, 0.0, True), (0.0, 2.0**-100, True), (2.0**-100, 2.0**-100, True)]
    common += [
        (float(x), float(y), True)
        for x, y in [
            ("0.5", "0.25"),
            ("1", "2"),
            ("3", "4"),
            ("3.9990234375", "0"),
            ("4", "0"),
            ("4.0009765625", "0"),
            ("0", "3.9990234375"),
            ("0", "4"),
            ("0", "4.0009765625"),
            ("8", "0"),
            ("8", "8"),
            ("11.9990234375", "0"),
            ("12", "0"),
            ("12.0009765625", "0"),
            ("0", "11.9990234375"),
            ("0", "12"),
            ("0", "12.0009765625"),
            ("12", "0.0009765625"),
            ("20", "0"),
            ("24", "8"),
            ("31.9990234375", "0"),
            ("32", "0"),
            ("32.0009765625", "0"),
            ("0", "31.9990234375"),
            ("0", "32"),
            ("0", "32.0009765625"),
            ("32", "0.0009765625"),
            ("35", "0"),
            ("50", "0"),
            ("3", "49.9990234375"),
            ("3", "50"),
            ("3", "50.0009765625"),
            ("0", "80"),
            ("3", "80"),
            ("0", "90"),
            ("3", "90"),
            ("0", "91"),
        ]
    ]
    common += [(2.0**20, 0.0, True), (2.0**60, 3.0, True), (2.0**120, 0.0, True)]
    common += [(x, y, False) for x, y in [(0.0, 100.0), (3.0, 1000.0), (0.0, 1000.0), (3.0, 10000.0)]]
    double = [
        (2.0**-700, 0.0, True),
        (0.0, 2.0**-700, True),
        (2.0**-700, 2.0**-700, True),
        (0.0, 700.0, True),
        (3.0, 700.0, True),
        (0.0, 710.0, True),
        (3.0, 710.0, True),
        (0.0, 713.0, True),
        (3.0, 713.0, True),
        (2.0**700, 0.0, True),
        (2.0**700, 2.0**699, False),
        (0.0, 2.0**700, False),
    ]
    with mp.workdps(100):
        for order in (0, 1):
            root = mp.besseljzero(order, 1)
            xf = float32(root)
            common += [(xf + d, y, True) for d in (-(2.0**-20), 0.0, 2.0**-20) for y in (0.0, 2.0**-20)]
            xd = float(root)
            double += [
                (x, y, True)
                for x in (math.nextafter(xd, -math.inf), xd, math.nextafter(xd, math.inf))
                for y in (0.0, 2.0**-50)
            ]
    for boundary in (4.0, 12.0, 32.0):
        double += [(v, 0.0, True) for v in (math.nextafter(boundary, -math.inf), math.nextafter(boundary, math.inf))]
    return common, double


def reference(x, y, unscaled, digits):
    with mp.workdps(digits):
        z = mp.mpc(exact(x), exact(y))
        j = [mp.besselj(n, z) for n in (0, 1)]
        scaled = [v * mp.exp(-abs(z.imag)) for v in j]
        values = (j if unscaled else [mp.mpc(0), mp.mpc(0)]) + scaled
        return tuple(float(part) for v in values for part in (v.real, v.imag))


def license_header():
    return f"""/* Copyright {date.today().year} Alexander Debus
 *
 * This file is part of PMacc.
 *
 * PMacc is free software: you can redistribute it and/or modify
 * it under the terms of either the GNU General Public License or
 * the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * PMacc is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License and the GNU Lesser General Public License
 * for more details.
 *
 * You should have received a copy of the GNU General Public License
 * and the GNU Lesser General Public License along with PMacc.
 * If not, see <http://www.gnu.org/licenses/>.
 */
"""


def generate():
    lines = [
        license_header(),
        "// Generated by bessel_reference.py; do not edit reference values by hand.",
        "#pragma once",
        "#include <array>",
        "namespace besselTest",
        "{",
        "struct Reference",
        "{",
        "    double real;",
        "    double imag;",
        "    bool unscaled;",
        "    // J0, J1, exp(-abs(Im(z)))*J0, exp(-abs(Im(z)))*J1; real/imaginary components.",
        "    std::array<double, 8u> values;",
        "};",
        "// clang-format off",
    ]
    for name, inputs in zip(("common", "doubleOnly"), cases()):
        lines.append(f"inline constexpr std::array<Reference, {len(inputs)}u> {name}{{{{")
        for x, y, unscaled in inputs:
            # Resolve both phase at huge arguments and small components of nearly real results.
            nonzero = [abs(v) for v in (x, y) if v != 0.0]
            digits = max(
                100,
                int(math.log10(max(1.0, abs(x), abs(y)))) + 80,
                int(-2 * math.log10(min(nonzero))) + 80 if nonzero else 100,
            )
            ref = reference(x, y, unscaled, digits)
            assert ref == reference(x, y, unscaled, digits + 80), (x, y, "unstable reference")
            values = [format(v, ".17e") for v in ref]
            lines += [
                f"    {{{x.hex()}, {y.hex()}, {'true' if unscaled else 'false'},",
                "     {" + ", ".join(values[:4]) + ",",
                "      " + ", ".join(values[4:]) + "}},",
            ]
        lines.append("}};")
    lines += ["// clang-format on", "} // namespace besselTest", ""]
    Path(__file__).with_name("BesselReference.hpp").write_text("\n".join(lines))


if __name__ == "__main__":
    generate()

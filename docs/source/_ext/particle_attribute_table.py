"""Sphinx extension: build-time table of the predefined particle attributes.

The table is generated from the Python registry
:data:`pypicongpu.species.attribute.registry.ATTRIBUTE_REGISTRY` at
documentation-build time, so it cannot drift from the implementation.  Each row
shows the functor-facing name, the C++ value type and component count, the
internal unit and its SI dimension, the macro-weighting / weighting-power
traits, whether the attribute is plugin-internal, and a short meaning taken from
the class docstring.

Register the directive once with ``.. particle-attribute-table::``.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

# ``docs/source/_ext/particle_attribute_table.py`` -> repository root
REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = REPO_ROOT / "lib" / "python"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from docutils import nodes  # noqa: E402
from docutils.parsers.rst import Directive  # noqa: E402
from docutils.statemachine import StringList  # noqa: E402

from picongpu.pypicongpu.species.attribute.registry import ATTRIBUTE_REGISTRY  # noqa: E402


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _dimension_text(dimension) -> str:
    return "(" + ", ".join(f"{value:g}" for value in dimension) + ")"


def _first_doc_line(cls) -> str:
    text = inspect.getdoc(cls) or ""
    return text.splitlines()[0].strip() if text else ""


def _quote(name: str) -> str:
    """Render a functor-facing name as an inline literal string."""
    return f'``"{name}"``'


class ParticleAttributeTableDirective(Directive):
    """Render the predefined particle-attribute table from the registry."""

    has_content = False

    def run(self):
        lines = [
            ".. list-table::",
            "   :header-rows: 1",
            "",
            "   * - name",
            "     - C++ type (components)",
            "     - unit / SI dimension",
            "     - macro-weighted",
            "     - weighting power",
            "     - internal",
            "     - meaning",
        ]
        for name, cls in ATTRIBUTE_REGISTRY.items():
            attribute = cls()
            cells = [
                _quote(name),
                f"``{attribute.cpp_type}`` ({attribute.n_components})",
                f"``{attribute.unit}``; {_dimension_text(attribute.unit_dimension)}",
                _yes_no(attribute.macro_weighted),
                str(attribute.weighting_power),
                _yes_no(attribute.internal),
                _first_doc_line(cls),
            ]
            lines.append(f"   * - {cells[0]}")
            lines.extend(f"     - {cell}" for cell in cells[1:])

        container = nodes.Element()
        self.state.nested_parse(StringList(lines), 0, container)
        return container.children


def setup(app):
    app.add_directive("particle-attribute-table", ParticleAttributeTableDirective)
    return {
        "version": "1.0",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }

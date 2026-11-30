"""
This file is part of PIConGPU.
Copyright 2026 PIConGPU contributors
Authors: Julian Lenz
License: GPLv3+

C++ rendering helpers for step-dependent (composite) particle pushers.

The backend :class:`~picongpu.pypicongpu.species.species.CompositePusher`
carries the structured schedule; these helpers turn it into the
``particles::pusher::Composite<...>`` type and the standalone activation
functors.  The rendering is closed-form (one predicate per stage), so it stays
valid if the user changes ``max_steps`` afterwards.

Activation-functor names are deterministic: they are derived from the owning
species' (compiler-unique) name and the stage index, with no random component,
so repeated renders of the same setup produce byte-identical input files.
"""


def _slice_membership(start: int, stop: int, step: int, variable: str = "currentStep") -> str:
    """C++ boolean expression true iff ``variable`` is in the (inclusive) slice.

    ``stop == -1`` denotes an open upper end.  ``start`` is always non-negative
    (negatives have been resolved against the step count before this point).
    """
    terms = [f"({variable} >= {start})"]
    if stop != -1:
        terms.append(f"({variable} <= {stop})")
    if step != 1:
        terms.append(f"((({variable} - {start}) % {step}) == 0)")
    return " && ".join(terms)


def _entry_predicate(slices, variable: str = "currentStep") -> str:
    """C++ boolean expression for a pusher stage covering a union of slices."""
    if not slices:
        return "false"
    return " || ".join("(" + _slice_membership(*one, variable=variable) + ")" for one in slices)


def _activation_predicate(entries, stage: int, variable: str = "currentStep") -> str:
    """Predicate for activation functor ``stage`` (0-based).

    It is true iff ``variable`` is claimed by stage ``stage`` and by no earlier
    stage: ``AND_{j < stage} NOT(spec_j) AND spec_stage``.
    """
    terms = [f"!({_entry_predicate(entries[j], variable=variable)})" for j in range(stage)]
    terms.append(f"({_entry_predicate(entries[stage], variable=variable)})")
    return " && ".join(terms)


def _activation_names(stage_count: int, tag: str) -> list[str]:
    """Deterministic, compiler-unique names for the ``stage_count - 1`` functors."""
    return [f"PusherActivation_{tag}_{stage}" for stage in range(stage_count - 1)]


def _composite(stages, qualified: list[str], activation_names: list[str]) -> str:
    """Right-nest ``particles::pusher::Composite<...>`` over the stages.

    The first stage is the outermost composite; each remaining stage is nested
    as the "otherwise" branch, ending with the last two pushers and their
    activation functor.
    """
    if len(stages) == 2:
        return f"particles::pusher::Composite<{qualified[0]}, {qualified[1]}, {activation_names[0]}>"
    inner = _composite(stages[1:], qualified[1:], activation_names[1:])
    return f"particles::pusher::Composite<{qualified[0]}, {inner}, {activation_names[0]}>"


def render_pusher_schedule(stages, tag: str) -> tuple[str, str]:
    """Render a step-dependent pusher to C++.

    :param stages: list (one per stage, in first-match order) of
        ``(slices, pusher_cpp_name)`` pairs.  ``slices`` are lists of
        ``(start, stop, step)`` tuples in steps, inclusive on both ends
        (``stop == -1`` meaning open).
    :param tag: compiler-unique identifier of the owning species; it makes the
        generated activation-functor names deterministic and unique.
    :return: ``(cpp_type, activation_declaration)``.
    """
    if not stages:
        raise ValueError("A composite pusher needs at least one stage.")

    entries = [slices for slices, _name in stages]
    qualified = [f"particles::pusher::{name}" for _slices, name in stages]

    if len(stages) == 1:
        return qualified[0], ""

    activation_names = _activation_names(len(stages), tag)
    declarations = [
        "struct {name}\n"
        "{{\n"
        "    HDINLINE constexpr uint32_t operator()(uint32_t const currentStep) const\n"
        "    {{\n"
        "        return ({predicate}) ? 1u : 2u;\n"
        "    }}\n"
        "}};".format(name=name, predicate=_activation_predicate(entries, stage))
        for stage, name in enumerate(activation_names)
    ]

    return _composite(stages, qualified, activation_names), "\n\n".join(declarations)

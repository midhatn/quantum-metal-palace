# This code is part of Qiskit.
#
# (C) Copyright IBM 2017, 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""Open-source AWS Palace solver plugin for Quantum Metal.

Exports symbols lazily so plugin discovery via entry points does not import
heavy FEM/EPR packages unnecessarily.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.1.0"

_EXPORTS = {
    "MagnetostaticStudy": ("quantum_metal_palace.config_builder", "MagnetostaticStudy"),
    "PalaceRunner": ("quantum_metal_palace.runner", "PalaceRunner"),
    "QPalaceRenderer": ("quantum_metal_palace.renderer", "QPalaceRenderer"),
    "build_palace_config": (
        "quantum_metal_palace.config_builder",
        "build_palace_config",
    ),
    "read_palace_driven": ("quantum_metal_palace.readers", "read_palace_driven"),
    "read_palace_eigenmode": ("quantum_metal_palace.readers", "read_palace_eigenmode"),
    "read_palace_electrostatic": (
        "quantum_metal_palace.readers",
        "read_palace_electrostatic",
    ),
    "read_palace_magnetostatic": (
        "quantum_metal_palace.readers",
        "read_palace_magnetostatic",
    ),
}

__all__ = [
    "MagnetostaticStudy",
    "PalaceRunner",
    "QPalaceRenderer",
    "__version__",
    "build_palace_config",
    "read_palace_driven",
    "read_palace_eigenmode",
    "read_palace_electrostatic",
    "read_palace_magnetostatic",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name)
    globals()[name] = value
    return value

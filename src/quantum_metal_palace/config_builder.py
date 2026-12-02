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
"""AWS Palace JSON configuration builder for Eigenmode, Electrostatic,
Magnetostatic (#986), and Driven frequency-sweep studies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["MagnetostaticStudy", "build_palace_config"]


@dataclass(frozen=True)
class MagnetostaticStudy:
    """Magnetostatic multi-terminal inductance extraction study (addresses #986)."""

    name: str = "magnetostatic"
    type: str = "magnetostatic"
    order: int | None = None
    terminals: tuple[str, ...] = ()
    backend_settings: Mapping[str, Any] | None = None


def _normalize_device(device: str) -> str:
    dev = str(device).strip().upper()
    if dev not in {"CPU", "GPU"}:
        raise ValueError(
            f"Unsupported Palace Solver.Device {device!r}; expected 'CPU' or 'GPU'."
        )
    return dev


def _normalize_material_property(
    value: Any, *, label: str = "Permittivity"
) -> float | list[float] | list[list[float]]:
    """Normalize isotropic scalar, 3-axis diagonal, or 3x3 tensor property."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return float(arr)
    if arr.shape == (3,):
        return [float(x) for x in arr]
    if arr.shape == (3, 3):
        if np.allclose(arr, np.diag(np.diag(arr)), atol=1e-12):
            return [float(x) for x in np.diag(arr)]
        return [[float(v) for v in row] for row in arr]
    raise ValueError(
        f"{label} must be scalar, shape (3,), or shape (3, 3); got shape {arr.shape}."
    )


def _infer_study_kind(study: Any) -> str:
    if isinstance(study, str):
        kind = study.strip().lower()
    elif isinstance(study, MagnetostaticStudy):
        kind = "magnetostatic"
    else:
        kind = (
            str(getattr(study, "type", type(study).__name__.replace("Study", "")))
            .strip()
            .lower()
        )
    aliases = {
        "eigenmode": "Eigenmode",
        "eigenmodestudy": "Eigenmode",
        "electrostatic": "Electrostatic",
        "electrostaticstudy": "Electrostatic",
        "magnetostatic": "Magnetostatic",
        "magnetostaticstudy": "Magnetostatic",
        "driven": "Driven",
        "drivenstudy": "Driven",
    }
    if kind not in aliases:
        raise ValueError(f"Unsupported Palace study type: {study!r}.")
    return aliases[kind]


def _extract_attr_tags(groups: Any) -> dict[str, dict[str, int]]:
    """Normalize Gmsh group metadata into ``{dim_or_role: {name: tag}}``."""
    out: dict[str, dict[str, int]] = {
        "metals": {},
        "dielectrics": {},
        "boundaries": {},
        "ports": {},
    }
    if not groups:
        return out
    if isinstance(groups, Mapping):
        for section in ("metals", "dielectrics", "boundaries", "ports"):
            sec = groups.get(section)
            if isinstance(sec, Mapping):
                out[section] = {str(k): int(v) for k, v in sec.items()}
        return out

    # Support list of Gmsh PhysicalGroup objects (name, dim, tag, role, ...)
    for grp in groups:
        name = str(getattr(grp, "name", ""))
        tag = int(grp.tag)
        role = str(getattr(grp, "role", "")).lower()
        dim = int(getattr(grp, "dim", 2))
        if role in {"dielectric", "vacuum", "domain", "substrate"} or dim == 3:
            out["dielectrics"][name] = tag
        elif role in {"port", "junction"}:
            out["ports"][name] = tag
        elif role in {"pec", "pmc", "boundary", "absorbing", "farfield"}:
            out["boundaries"][name] = tag
        else:
            out["metals"][name] = tag
    return out


def _parse_circuit_scalar(
    raw: Any, unit: str, design: Any, study_vars: Mapping[str, Any]
) -> float | None:
    """Parse float or unit-suffixed string (e.g. ``'10nH'``, ``'2fF'``) into SI."""
    if raw is None:
        return None
    if isinstance(raw, (int, float, np.floating, np.integer)):
        val = float(raw)
        return val if np.isfinite(val) else None
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(text)
        return val if np.isfinite(val) else None
    except ValueError:
        pass
    if design is not None:
        from qiskit_metal.analyses.simulation.problem import circuit_value

        val = float(circuit_value(text, unit, design, study_vars))
        return val if np.isfinite(val) else None
    return None


def _material_fields(
    mat: Any,
) -> tuple[
    float | list[float] | list[list[float]],
    float | list[float] | list[list[float]],
]:
    """Extract ``(permittivity, loss_tangent)`` from Stage-1 ``Material`` or mapping."""
    if isinstance(mat, Mapping):
        eps_raw = mat.get("eps_r", 1.0)
        tan_raw = mat.get("tan_delta")
        if tan_raw is None:
            tan_raw = mat.get("loss_tangent", 0.0)
    else:
        eps_raw = getattr(mat, "eps_r", 1.0)
        tan_raw = getattr(mat, "tan_delta", None)
        if tan_raw is None:
            tan_raw = getattr(mat, "loss_tangent", 0.0)
    eps = _normalize_material_property(eps_raw, label="Permittivity")
    tan_d = (
        0.0
        if tan_raw is None
        else _normalize_material_property(tan_raw, label="Loss tangent")
    )
    return eps, tan_d


def build_palace_config(
    problem: Any,
    study: Any,
    *,
    mesh_path: str = "mesh.msh",
    physical_groups: Any = None,
    materials: Mapping[str, Any] | None = None,
    l0_meters: float = 1.0,
    device: str = "CPU",
    order: int = 2,
    amr_max_its: int = 0,
    amr_tol: float = 1e-2,
    amr_max_size: int | None = None,
    linear_solver: str = "SuperLU",
    ksp_type: str = "GMRES",
    linear_tol: float = 1e-8,
    linear_max_its: int = 500,
    surface_impedances: Sequence[Mapping[str, Any]] = (),
    loss_interfaces: Sequence[Mapping[str, Any]] = (),
    output_dir: str = "./palace_out",
) -> dict[str, Any]:
    """Build a complete AWS Palace JSON configuration dictionary.

    Hardware-agnostic: ``device="CPU"`` or ``"GPU"`` works on any supported
    Palace build (CUDA, HIP, or CPU) without vendor/architecture pinning.
    """
    study_type = _infer_study_kind(study)
    order_int = int(getattr(study, "order", None) or order)
    if order_int < 1:
        raise ValueError(f"Solver order must be >= 1, got {order_int}.")
    dev = _normalize_device(device)

    groups = _extract_attr_tags(physical_groups)
    mats = dict(materials or {})
    if not mats:
        mats = {
            "vacuum": {"eps_r": 1.0, "loss_tangent": 0.0},
            "silicon": {"eps_r": 11.45, "loss_tangent": 0.0},
        }

    # Map Domain materials to Palace Domains.Materials schema
    palace_materials: list[dict[str, Any]] = []
    diel_tags = groups["dielectrics"]
    assigned_attr = 1
    for mname, mobj in mats.items():
        eps, tan_d = _material_fields(mobj)
        matched_tags = [
            tag for gname, tag in diel_tags.items() if mname.lower() in gname.lower()
        ]
        if not matched_tags:
            matched_tags = [assigned_attr]
            assigned_attr += 1
        entry: dict[str, Any] = {
            "Attributes": matched_tags,
            "Permittivity": eps,
        }
        if np.any(np.asarray(tan_d, dtype=float) > 0.0):
            entry["LossTan"] = tan_d
        palace_materials.append(entry)

    # Model section (+ optional AMR refinement)
    model_cfg: dict[str, Any] = {
        "Mesh": str(mesh_path),
        "L0": float(l0_meters),
    }
    if int(amr_max_its) > 0:
        ref_cfg: dict[str, Any] = {
            "MaxIts": int(amr_max_its),
            "Tol": float(amr_tol),
        }
        if amr_max_size is not None:
            ref_cfg["MaxSize"] = int(amr_max_size)
        model_cfg["Refinement"] = ref_cfg

    # Boundaries section
    boundaries_cfg: dict[str, Any] = {}
    metal_tags = list(groups["metals"].values())
    pec_tags = [
        tag
        for name, tag in groups["boundaries"].items()
        if "pec" in name.lower() or "ground" in name.lower()
    ]

    pmc_tags = [
        tag for name, tag in groups["boundaries"].items() if "pmc" in name.lower()
    ]
    if pmc_tags:
        boundaries_cfg["PMC"] = {"Attributes": sorted(set(pmc_tags))}

    abs_tags = [
        tag
        for name, tag in groups["boundaries"].items()
        if "absorb" in name.lower() or "farfield" in name.lower()
    ]
    if abs_tags:
        boundaries_cfg["Absorbing"] = {"Attributes": sorted(set(abs_tags)), "Order": 2}

    design = getattr(problem, "design", None)

    # Junctions and external LumpedPorts apply only to Eigenmode and Driven studies.
    if study_type in {"Eigenmode", "Driven"}:
        port_tags = groups["ports"]
        lumped_ports: list[dict[str, Any]] = []
        next_idx = 1

        study_vars = (getattr(study, "backend_settings", None) or {}).get("vars") or {}
        lj_var_override: float | None = None
        if "Lj" in study_vars and design is not None:
            from qiskit_metal.analyses.simulation.problem import circuit_value

            lj_var_override = circuit_value(study_vars["Lj"], "H", design, study_vars)

        problem_juncs = getattr(problem, "junctions", {}) or {}
        seen_junctions: set[tuple[str, str]] = set()

        for jref, jspec in problem_juncs.items():
            seen_junctions.add((str(jref.component), str(jref.element)))
            if getattr(jspec, "mode", "inductor") == "open":
                continue
            comp_el = f"{jref.component}.{jref.element}"
            us_name = f"{jref.component}_{jref.element}"
            tag = (
                port_tags.get(comp_el)
                or port_tags.get(jref.component)
                or port_tags.get(us_name)
            )
            attrs = [tag] if tag is not None else [next_idx]
            lj_val = getattr(jspec, "L", lj_var_override or 10e-9)
            cj_val = getattr(jspec, "C", 0.0)
            if design is not None and not isinstance(lj_val, (int, float)):
                from qiskit_metal.analyses.simulation.problem import circuit_value

                lj_val = circuit_value(lj_val, "H", design, study_vars)
            if (
                design is not None
                and cj_val is not None
                and not isinstance(cj_val, (int, float))
            ):
                from qiskit_metal.analyses.simulation.problem import circuit_value

                cj_val = circuit_value(cj_val, "F", design, study_vars)
            lp_entry: dict[str, Any] = {
                "Index": next_idx,
                "Name": us_name,
                "Attributes": attrs,
                "Direction": "+Z",
                "L": float(lj_val),
            }
            if cj_val and float(cj_val) > 0.0:
                lp_entry["C"] = float(cj_val)
            lumped_ports.append(lp_entry)
            next_idx += 1

        # Also include active junction geometries from design.qgeometry when
        # SimulationProblem.from_run_args() left problem.junctions empty/partial.
        junc_table = (
            design.qgeometry.tables.get("junction")
            if design is not None and hasattr(design, "qgeometry")
            else None
        )
        if junc_table is not None and not junc_table.empty:
            comp_names = {c.id: cname for cname, c in design.components.items()}
            comp_filter = set(getattr(problem, "components", ()) or ()) or None
            for _, row in junc_table.iterrows():
                cname = str(comp_names.get(row["component"], row["component"]))
                if comp_filter is not None and cname not in comp_filter:
                    continue
                ename = str(row["name"])
                if (cname, ename) in seen_junctions:
                    continue
                seen_junctions.add((cname, ename))
                us_name = f"{cname}_{ename}"
                tag = (
                    port_tags.get(f"{cname}.{ename}")
                    or port_tags.get(cname)
                    or port_tags.get(us_name)
                )
                attrs = [tag] if tag is not None else [next_idx]
                lj_val = lj_var_override
                if lj_val is None:
                    for col in ("aedt_hfss_inductance", "hfss_inductance"):
                        if col in row:
                            parsed = _parse_circuit_scalar(
                                row[col], "H", design, study_vars
                            )
                            if parsed is not None and parsed > 0.0:
                                lj_val = parsed
                                break
                if lj_val is None or lj_val <= 0.0:
                    lj_val = 10e-9
                cj_val = 0.0
                for col in ("aedt_hfss_capacitance", "hfss_capacitance"):
                    if col in row:
                        parsed_c = _parse_circuit_scalar(
                            row[col], "F", design, study_vars
                        )
                        if parsed_c is not None and parsed_c >= 0.0:
                            cj_val = parsed_c
                            break
                lp_entry = {
                    "Index": next_idx,
                    "Name": us_name,
                    "Attributes": attrs,
                    "Direction": "+Z",
                    "L": float(lj_val),
                }
                if cj_val > 0.0:
                    lp_entry["C"] = float(cj_val)
                lumped_ports.append(lp_entry)
                next_idx += 1

        problem_ports = getattr(problem, "ports", []) or []
        for port in problem_ports:
            pname = str(getattr(port, "name", f"port_{next_idx}"))
            tag = port_tags.get(pname)
            attrs = [tag] if tag is not None else [next_idx]
            z0 = float(getattr(port, "impedance_ohm", 50.0))
            lp_entry = {
                "Index": next_idx,
                "Attributes": attrs,
                "Direction": "+X",
                "R": z0,
                "Excitation": study_type == "Driven",
            }
            lumped_ports.append(lp_entry)
            next_idx += 1

        if lumped_ports:
            boundaries_cfg["LumpedPort"] = lumped_ports
        pec_all = sorted(set(metal_tags + pec_tags))
        if pec_all:
            boundaries_cfg["PEC"] = {"Attributes": pec_all}

    elif study_type == "Electrostatic":
        terminal_list: list[dict[str, Any]] = []
        requested_terms = list(getattr(study, "terminals", ()) or ())
        if requested_terms:
            for tidx, tname in enumerate(requested_terms, start=1):
                tag = groups["metals"].get(str(tname), tidx)
                terminal_list.append({"Index": tidx, "Attributes": [int(tag)]})
        elif groups["metals"]:
            for tname, tag in sorted(groups["metals"].items()):
                if "ground" in tname.lower():
                    continue
                terminal_list.append(
                    {"Index": len(terminal_list) + 1, "Attributes": [int(tag)]}
                )
        if terminal_list:
            boundaries_cfg["Terminal"] = terminal_list
        terminal_attr_set = {
            int(a) for term in terminal_list for a in term["Attributes"]
        }
        ground_attrs = sorted(
            {
                int(tag)
                for tag in (metal_tags + pec_tags)
                if int(tag) not in terminal_attr_set
            }
        )
        if ground_attrs:
            boundaries_cfg["Ground"] = {"Attributes": ground_attrs}

    elif study_type == "Magnetostatic":
        surface_currents: list[dict[str, Any]] = []
        requested_terms = list(getattr(study, "terminals", ()) or ())
        if requested_terms:
            for tidx, item in enumerate(requested_terms, start=1):
                if isinstance(item, Mapping):
                    tname = str(item.get("name", f"terminal_{tidx}"))
                    direction = str(item.get("Direction", item.get("direction", "+X")))
                    attrs_raw = item.get("Attributes", item.get("attributes"))
                    if attrs_raw is not None:
                        attrs = [int(a) for a in attrs_raw]
                    else:
                        attrs = [int(groups["metals"].get(tname, tidx))]
                elif isinstance(item, (tuple, list)) and len(item) >= 2:
                    tname = str(item[0])
                    direction = str(item[1])
                    attrs = [int(groups["metals"].get(tname, tidx))]
                else:
                    tname = str(item)
                    direction = "+X"
                    attrs = [int(groups["metals"].get(tname, tidx))]
                surface_currents.append(
                    {"Index": tidx, "Attributes": attrs, "Direction": direction}
                )
        elif groups["metals"]:
            for tname, tag in sorted(groups["metals"].items()):
                if "ground" in tname.lower():
                    continue
                surface_currents.append(
                    {
                        "Index": len(surface_currents) + 1,
                        "Attributes": [int(tag)],
                        "Direction": "+X",
                    }
                )
        if surface_currents:
            boundaries_cfg["SurfaceCurrent"] = surface_currents
        sc_attr_set = {int(a) for sc in surface_currents for a in sc["Attributes"]}
        pec_all = sorted(
            {int(tag) for tag in (metal_tags + pec_tags) if int(tag) not in sc_attr_set}
        )
        if pec_all:
            boundaries_cfg["PEC"] = {"Attributes": pec_all}

    # Surface impedances & kinetic inductance
    imp_entries: list[dict[str, Any]] = [dict(e) for e in surface_impedances]
    prob_bounds = getattr(problem, "boundaries", None)
    if prob_bounds is not None:
        for si in getattr(prob_bounds, "surface_impedances", ()) or ():
            tag = groups["metals"].get(getattr(si, "surface", ""), 1)
            entry_si: dict[str, Any] = {
                "Attributes": [int(tag)],
                "Rs": float(getattr(si, "rs_ohm", 0.0)),
                "Ls": float(getattr(si, "ls_h", 0.0)),
            }
            imp_entries.append(entry_si)
    if imp_entries:
        boundaries_cfg["Impedance"] = imp_entries

    # Surface TLS dielectric loss interfaces
    if loss_interfaces:
        boundaries_cfg["Postprocessing"] = {
            "Dielectric": [dict(li) for li in loss_interfaces]
        }

    # Solver block per study type
    solver_cfg: dict[str, Any] = {
        "Order": order_int,
        "Device": dev,
        "Linear": {
            "Type": str(linear_solver),
            "KSPType": str(ksp_type),
            "Tol": float(linear_tol),
            "MaxIts": int(linear_max_its),
        },
    }

    if study_type == "Eigenmode":
        n_modes = int(getattr(study, "n_modes", 2))
        target_ghz = float(getattr(study, "min_freq_ghz", 1.0) or 1.0)
        tol = float(getattr(study, "tol", 1e-6) or 1e-6)
        solver_cfg["Eigenmode"] = {
            "N": n_modes,
            "Tol": tol,
            "Target": target_ghz,
            "Save": n_modes,
        }
    elif study_type == "Electrostatic":
        solver_cfg["Electrostatic"] = {
            "Save": int(getattr(study, "save_fields", 0) or 0)
        }
    elif study_type == "Magnetostatic":
        solver_cfg["Magnetostatic"] = {
            "Save": int(getattr(study, "save_fields", 0) or 0)
        }
    elif study_type == "Driven":
        sweep = getattr(study, "sweep", None)
        fmin = float(getattr(sweep, "start_ghz", 2.0) or 2.0)
        fmax = float(getattr(sweep, "stop_ghz", 10.0) or 10.0)
        count = int(getattr(sweep, "count", None) or 41)
        fstep = float(
            getattr(sweep, "step_ghz", None) or (fmax - fmin) / max(count - 1, 1)
        )
        driven_block: dict[str, Any] = {
            "MinFreq": fmin,
            "MaxFreq": fmax,
            "FreqStep": fstep,
            "SaveStep": 0,
        }
        adaptive_tol = getattr(study, "adaptive_tol", None)
        if adaptive_tol is None and sweep is not None:
            adaptive_tol = getattr(sweep, "adaptive_tol", None)
        if adaptive_tol is not None:
            driven_block["AdaptiveTol"] = float(adaptive_tol)
        solver_cfg["Driven"] = driven_block

    return {
        "Problem": {
            "Type": study_type,
            "Verbose": 2,
            "Output": str(output_dir),
        },
        "Model": model_cfg,
        "Domains": {
            "Materials": palace_materials,
        },
        "Boundaries": boundaries_cfg,
        "Solver": solver_cfg,
    }

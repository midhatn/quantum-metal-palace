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
"""Postprocessing readers mapping AWS Palace CSV outputs into Quantum Metal
Stage-1 solver-neutral dataclasses (``EigenmodeResult``, ``Capacitance``,
``Inductance``, ``Network``) and ``pyEPR.palace``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "read_palace_driven",
    "read_palace_eigenmode",
    "read_palace_electrostatic",
    "read_palace_magnetostatic",
]

_MATRIX_COL_RE = re.compile(r"^[CMcm]_?m?\[(\d+)\]\[(\d+)\]")
_S_MAG_RE = re.compile(r"^\|S\[(\d+)\]\[(\d+)\]\|\s*\(dB\)$")
_S_ANG_RE = re.compile(r"^arg\(S\[(\d+)\]\[(\d+)\]\)\s*\(deg\.?\)$")


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Expected Palace output CSV not found: {str(path)!r}.")
    df = pd.read_csv(path, comment="#", skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise ValueError(f"Palace output CSV {str(path)!r} is empty.")
    return df


def _make_provenance(
    *,
    order: int | None,
    materials: Mapping[str, Any] | None,
    mesh_stats: Any = None,
    backend_version: str | None = None,
):
    from qiskit_metal.analyses.simulation.materials import materials_provenance
    from qiskit_metal.analyses.simulation.results import Provenance

    mat_prov = materials_provenance(materials) if materials else {}
    return Provenance(
        backend="palace",
        backend_version=backend_version,
        element_order=order,
        mesh=mesh_stats,
        converged=True,
        materials=mat_prov,
    )


def _extract_square_matrix(
    df: pd.DataFrame, *, prefix_chars: tuple[str, ...]
) -> np.ndarray:
    """Parse square terminal matrix from Palace ``terminal-C/Cm/M.csv`` tables."""
    idx_col = "i" if "i" in df.columns else df.columns[0]
    df_sorted = df.sort_values(by=idx_col).reset_index(drop=True)
    row_indices = [int(x) for x in df_sorted[idx_col].tolist()]
    n = len(row_indices)
    idx_map = {t: k for k, t in enumerate(row_indices)}

    # Form 1: Matrix indexed columns C[i][j] / M[i][j] (single row or full table)
    mat_cols: list[tuple[int, int, str]] = []
    for col in df_sorted.columns[1:]:
        m = _MATRIX_COL_RE.match(col)
        if m and col[0].upper() in prefix_chars:
            mat_cols.append((int(m.group(1)), int(m.group(2)), col))
    if mat_cols:
        max_idx = max(max(i, j) for i, j, _ in mat_cols)
        mat = np.zeros((max_idx, max_idx), dtype=float)
        # Palace writes i rows; when j varies across columns on row 0 (1xN^2) or i==row
        if n == 1:
            for i, j, col in mat_cols:
                mat[i - 1, j - 1] = float(df_sorted[col].iloc[0])
            return mat
        for r, tid in enumerate(row_indices):
            for i, j, col in mat_cols:
                if i == tid or n == len(mat_cols):
                    mat[idx_map.get(i, r), j - 1] = float(df_sorted[col].iloc[r])
        # Fallback if column names only list j like C[1][j] per row i
        if np.all(mat == 0.0):
            for r in range(n):
                for c_idx, (_, j, col) in enumerate(mat_cols):
                    if c_idx < n:
                        mat[r, j - 1] = float(df_sorted[col].iloc[r])
        return mat

    # Form 2: Direct positional matrix columns excluding first terminal index column
    vals = df_sorted.iloc[:, 1 : 1 + n].to_numpy(dtype=float)
    if vals.shape != (n, n):
        raise ValueError(
            f"Expected {n}x{n} matrix columns in Palace CSV, got shape {vals.shape}."
        )
    return vals


def read_palace_eigenmode(
    output_dir: str | Path,
    config_or_path: str | Path | Mapping[str, Any] | None = None,
    junctions: Mapping[str, Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
    *,
    amr_iteration: str | int = "latest",
    materials: Mapping[str, Any] | None = None,
    order: int | None = 2,
    mesh_stats: Any = None,
):
    """Parse AWS Palace eigenmode outputs into Stage-1 ``EigenmodeResult`` via
    :func:`pyEPR.palace.parse_palace_output`.
    """
    try:
        from pyEPR.palace import parse_palace_output
    except ImportError as exc:
        raise ImportError(
            "read_palace_eigenmode requires pyEPR with pyEPR.palace support. "
            "Install with: pip install 'pyEPR-quantum>=1.0.2'"
        ) from exc

    from qiskit_metal.analyses.simulation.results import (
        Convergence,
        EigenmodeResult,
        JunctionEPR,
        Modes,
    )

    parsed = parse_palace_output(
        output_dir,
        config_path=config_or_path,
        junctions=junctions,
        amr_iteration=amr_iteration,
    )

    freqs_ghz = np.asarray(parsed["freqs_GHz"], dtype=float)
    qs = np.asarray(parsed["Qs"], dtype=float)
    eff_order = order
    if eff_order is None and parsed.get("config"):
        eff_order = parsed["config"].get("order")

    prov = _make_provenance(order=eff_order, materials=materials, mesh_stats=mesh_stats)

    surface_loss = parsed.get("surface_loss") or {}
    surface_epr: dict[str, np.ndarray] | None = None
    if isinstance(surface_loss, Mapping) and surface_loss.get("p_surf"):
        surface_epr = {
            f"surf_{k}": np.asarray(v, dtype=float)
            for k, v in surface_loss["p_surf"].items()
        }

    jepr: JunctionEPR | None = None
    j_specs = parsed.get("junctions") or {}
    if j_specs:
        jnames = list(j_specs.keys())
        p_abs = np.asarray(parsed["Pm"], dtype=float)
        signs = np.asarray(parsed["Sm"], dtype=float)
        p_signed = p_abs * signs
        ljs = np.asarray([float(j_specs[n]["Lj_henries"]) for n in jnames], dtype=float)
        cjs = np.asarray(
            [float(j_specs[n].get("Cj_farads", 0.0) or 0.0) for n in jnames],
            dtype=float,
        )
        p_cap = parsed.get("Pm_cap")
        jepr = JunctionEPR(
            p=p_signed,
            junctions=jnames,
            L=ljs,
            C=cjs if np.any(cjs > 0.0) else None,
            p_cap=np.asarray(p_cap, dtype=float) if p_cap is not None else None,
            surface_epr=surface_epr,
        )

    conv_df = parsed.get("convergence")
    convergence = Convergence(table=conv_df) if conv_df is not None else None
    modes = Modes(freq_ghz=freqs_ghz, q=qs, fields=parsed, provenance=prov)
    return EigenmodeResult(
        modes=modes,
        junction_epr=jepr,
        convergence=convergence,
        provenance=prov,
    )


def _mutual_to_maxwell(raw_ff: np.ndarray) -> np.ndarray:
    """Convert mutual capacitance matrix (positive off-diagonals) to Maxwell C."""
    n = raw_ff.shape[0]
    c_ff = -raw_ff.copy()
    for idx in range(n):
        c_ff[idx, idx] = raw_ff[idx, idx] + float(
            np.sum(raw_ff[idx, :]) - raw_ff[idx, idx]
        )
    return c_ff


def read_palace_electrostatic(
    output_dir: str | Path,
    *,
    conductor_names: Sequence[str] | None = None,
    materials: Mapping[str, Any] | None = None,
    order: int | None = 2,
    mesh_stats: Any = None,
):
    """Read Palace electrostatic ``terminal-C.csv`` / ``terminal-Cm.csv`` into
    Stage-1 ``Capacitance`` (in femtofarads ``'fF'`` with Maxwell ground row).
    """
    from qiskit_metal.analyses.simulation.results import Capacitance

    out_path = Path(output_dir)
    c_path = out_path / "terminal-C.csv"
    cm_path = out_path / "terminal-Cm.csv"
    if c_path.is_file():
        df = _read_csv(c_path)
        raw_ff = _extract_square_matrix(df, prefix_chars=("C",)) * 1e15
        # Guard against fixtures supplying mutual (positive off-diagonal) values in terminal-C.csv
        n = raw_ff.shape[0]
        off_mask = ~np.eye(n, dtype=bool)
        if n > 1 and np.all(raw_ff[off_mask] >= 0.0) and np.any(raw_ff[off_mask] > 0.0):
            c_ff = _mutual_to_maxwell(raw_ff)
        else:
            c_ff = raw_ff
    else:
        df = _read_csv(cm_path)
        raw_ff = _extract_square_matrix(df, prefix_chars=("C",)) * 1e15
        c_ff = _mutual_to_maxwell(raw_ff)

    n_cond = c_ff.shape[0]
    names = (
        [str(x) for x in conductor_names]
        if conductor_names is not None
        else [f"terminal_{i}" for i in range(1, n_cond + 1)]
    )
    if len(names) != n_cond:
        raise ValueError(
            f"conductor_names length ({len(names)}) != matrix size ({n_cond})."
        )

    # Synthesize explicit 'ground' row/column so all rows & columns sum to zero
    full = np.zeros((n_cond + 1, n_cond + 1), dtype=float)
    g_col = -c_ff.sum(axis=1)
    full[0, 0] = float(c_ff.sum())
    full[0, 1:] = g_col
    full[1:, 0] = g_col
    full[1:, 1:] = c_ff

    labels = ["ground"] + names
    mat_df = pd.DataFrame(full, index=labels, columns=labels)
    prov = _make_provenance(order=order, materials=materials, mesh_stats=mesh_stats)
    return Capacitance(
        matrix=mat_df,
        units="fF",
        per_pass=[mat_df],
        ground_row="synthesized",
        method=f"palace-P{order or 2}",
        provenance=prov,
    )


def read_palace_magnetostatic(
    output_dir: str | Path,
    *,
    terminal_names: Sequence[str] | None = None,
    units: str = "nH",
    materials: Mapping[str, Any] | None = None,
    order: int | None = 2,
    mesh_stats: Any = None,
):
    """Read Palace magnetostatic ``terminal-M.csv`` (Henries) into Stage-1
    ``Inductance`` (addresses #986).
    """
    from qiskit_metal.analyses.simulation.results import Inductance

    scale = {"H": 1.0, "mH": 1e3, "uH": 1e6, "nH": 1e9, "pH": 1e12}.get(units)
    if scale is None:
        raise ValueError(f"Unsupported inductance unit {units!r}.")

    df = _read_csv(Path(output_dir) / "terminal-M.csv")
    mat_h = _extract_square_matrix(df, prefix_chars=("M",))
    n = mat_h.shape[0]
    names = (
        [str(x) for x in terminal_names]
        if terminal_names is not None
        else [f"terminal_{i}" for i in range(1, n + 1)]
    )
    if len(names) != n:
        raise ValueError(f"terminal_names length ({len(names)}) != matrix size ({n}).")
    mat_df = pd.DataFrame(mat_h * scale, index=names, columns=names)
    prov = _make_provenance(order=order, materials=materials, mesh_stats=mesh_stats)
    return Inductance(matrix=mat_df, units=units, provenance=prov)


def read_palace_driven(
    output_dir: str | Path,
    *,
    port_names: Sequence[str] | None = None,
    z0: float | Sequence[float] = 50.0,
    materials: Mapping[str, Any] | None = None,
    order: int | None = 2,
    mesh_stats: Any = None,
):
    """Read Palace driven ``port-S.csv`` (dB + deg) into Stage-1 ``Network``."""
    from qiskit_metal.analyses.simulation.results import Network

    df = _read_csv(Path(output_dir) / "port-S.csv")
    f_col = "f (GHz)" if "f (GHz)" in df.columns else df.columns[0]
    df = df.sort_values(by=f_col).reset_index(drop=True)
    freqs_ghz = pd.to_numeric(df[f_col], errors="coerce").to_numpy(dtype=float)

    mag_cols: dict[tuple[int, int], str] = {}
    ang_cols: dict[tuple[int, int], str] = {}
    port_indices: set[int] = set()
    for col in df.columns[1:]:
        mm = _S_MAG_RE.match(col)
        ma = _S_ANG_RE.match(col)
        if mm:
            pair = (int(mm.group(1)), int(mm.group(2)))
            mag_cols[pair] = col
            port_indices.update(pair)
        elif ma:
            pair = (int(ma.group(1)), int(ma.group(2)))
            ang_cols[pair] = col
            port_indices.update(pair)

    if not port_indices:
        raise ValueError("No S-parameter columns '|S[i][j]| (dB)' found in port-S.csv.")

    sorted_ports = sorted(port_indices)
    p_map = {p: k for k, p in enumerate(sorted_ports)}
    n_p = len(sorted_ports)
    n_f = len(freqs_ghz)
    s_mat = np.zeros((n_f, n_p, n_p), dtype=np.complex128)
    for (pi, pj), mcol in mag_cols.items():
        mag_lin = np.power(10.0, pd.to_numeric(df[mcol]).to_numpy(dtype=float) / 20.0)
        if (pi, pj) in ang_cols:
            phase_rad = np.deg2rad(
                pd.to_numeric(df[ang_cols[(pi, pj)]]).to_numpy(dtype=float)
            )
        else:
            phase_rad = np.zeros_like(mag_lin)
        val = mag_lin * np.exp(1j * phase_rad)
        s_mat[:, p_map[pi], p_map[pj]] = val
        if pi != pj and (pj, pi) not in mag_cols:
            s_mat[:, p_map[pj], p_map[pi]] = val

    names = (
        [str(x) for x in port_names]
        if port_names is not None
        else [f"port_{p}" for p in sorted_ports]
    )
    if len(names) != n_p:
        raise ValueError(
            f"port_names length ({len(names)}) != {n_p} ports in port-S.csv."
        )

    z0_arr = np.asarray(z0, dtype=float)
    if z0_arr.ndim == 0:
        z0_arr = np.full(n_p, float(z0_arr), dtype=float)
    prov = _make_provenance(order=order, materials=materials, mesh_stats=mesh_stats)
    return Network(freq_ghz=freqs_ghz, ports=names, z0=z0_arr, S=s_mat, provenance=prov)

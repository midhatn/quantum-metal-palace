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
"""Tests for quantum-metal-palace: config builder, MPI runner, CSV readers,
QPalaceRenderer SolverBackend compliance, pyEPR integration, and Magnetostatic (#986).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from quantum_metal_palace import (
    MagnetostaticStudy,
    PalaceRunner,
    QPalaceRenderer,
    build_palace_config,
    read_palace_driven,
    read_palace_eigenmode,
    read_palace_electrostatic,
    read_palace_magnetostatic,
)


@dataclass
class _StubGroup:
    name: str
    dim: int
    tag: int
    role: str = ""


def _write_palace_eigenmode_fixture(out_dir: Path, *, lj_h: float = 10e-9) -> dict:
    """Create synthetic Palace AMR iteration1 + iteration2 eigenmode CSVs."""
    cfg = {
        "Problem": {"Type": "Eigenmode", "Output": str(out_dir)},
        "Model": {"Mesh": "model.msh", "L0": 1.0},
        "Boundaries": {
            "LumpedPort": [
                {
                    "Index": 1,
                    "Attributes": [10],
                    "Direction": "+Z",
                    "L": lj_h,
                    "C": 2e-15,
                }
            ]
        },
        "Solver": {"Order": 2, "Eigenmode": {"N": 2}},
    }
    cfg_path = out_dir / "palace_config.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    for it_num, f0, p0 in ((1, 5.12, 0.91), (2, 5.10, 0.92)):
        it_dir = out_dir / f"iteration{it_num}"
        it_dir.mkdir(parents=True, exist_ok=True)
        (it_dir / "eig.csv").write_text(
            "m, Re{f} (GHz), Im{f} (GHz), Q\n"
            f"1, {f0:.6f}, 1e-6, 2.5e6\n"
            "2, 7.250000, 2e-5, 1.8e5\n",
            encoding="utf-8",
        )
        (it_dir / "port-EPR.csv").write_text(
            f"m, p[1]\n1, {p0:.6f}\n2, 0.045000\n",
            encoding="utf-8",
        )
        (it_dir / "port-V.csv").write_text(
            "m, Re{V[1]}, Im{V[1]}\n1, 1.0, 0.0\n2, 0.25, 0.0\n",
            encoding="utf-8",
        )
        (it_dir / "port-I.csv").write_text(
            "m, Re{I[1]}, Im{I[1]}\n1, 0.0, -0.01\n2, 0.0, -0.002\n",
            encoding="utf-8",
        )
        (it_dir / "domain-E.csv").write_text(
            "m, E_elec (J), E_mag (J)\n1, 1.0e-24, 1.0e-24\n2, 1.0e-24, 1.0e-24\n",
            encoding="utf-8",
        )
        (it_dir / "surface-Q.csv").write_text(
            "m, p_surf[1], Q_surf[1]\n1, 1.5e-3, 1.2e7\n2, 4.0e-4, 2.5e7\n",
            encoding="utf-8",
        )
        (it_dir / "error-indicators.csv").write_text(
            f"Norm, Mean, Max\n{1000 * it_num}, 1e-4, 1e-3\n",
            encoding="utf-8",
        )
    return cfg


class TestPalaceConfigBuilder(unittest.TestCase):
    def test_all_four_studies_and_advanced_options(self):
        from qiskit_metal import designs
        from qiskit_metal.analyses.simulation.materials import Material
        from qiskit_metal.analyses.simulation.problem import (
            DrivenStudy,
            EigenmodeStudy,
            ElectrostaticStudy,
            SimulationProblem,
            Sweep,
        )
        from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket

        design = designs.DesignPlanar({}, overwrite_enabled=True)
        TransmonPocket(design, "Q1", options={"connection_pads": {"a": {}}})
        problem = SimulationProblem.from_run_args(design, port_list=[("Q1", "a", 50)])
        groups = [
            _StubGroup("vacuum", 3, 1, "vacuum"),
            _StubGroup("sapphire", 3, 2, "dielectric"),
            _StubGroup("Q1_pad_top", 2, 10, "metal"),
            _StubGroup("Q1_pad_bot", 2, 11, "metal"),
            _StubGroup("ground_plane", 2, 12, "metal"),
            _StubGroup("Q1.rect_jj", 2, 20, "junction"),
            _StubGroup("Q1.a", 2, 21, "port"),
            _StubGroup("pec_box", 2, 30, "pec"),
        ]
        mats = {
            "vacuum": Material(name="vacuum", eps_r=1.0),
            "sapphire": Material(
                name="sapphire",
                eps_r=(9.4, 9.4, 11.6),
                tan_delta=(1e-7, 1e-7, 2e-7),
            ),
        }

        cfg_eig = build_palace_config(
            problem,
            EigenmodeStudy(n_modes=3, min_freq_ghz=4.0),
            mesh_path="model.msh",
            physical_groups=groups,
            materials=mats,
            device="GPU",
            order=3,
            amr_max_its=2,
            amr_tol=5e-3,
            surface_impedances=[{"Attributes": [10], "Rs": 1e-6, "Ls": 2e-12}],
            loss_interfaces=[
                {
                    "Attributes": [10, 11],
                    "Thickness": 3e-9,
                    "Permittivity": 10.0,
                    "LossTan": 1e-3,
                }
            ],
        )
        self.assertEqual(cfg_eig["Problem"]["Type"], "Eigenmode")
        self.assertEqual(cfg_eig["Solver"]["Device"], "GPU")
        self.assertEqual(cfg_eig["Solver"]["Order"], 3)
        self.assertEqual(cfg_eig["Model"]["Refinement"]["MaxIts"], 2)
        self.assertEqual(
            cfg_eig["Domains"]["Materials"][1]["Permittivity"], [9.4, 9.4, 11.6]
        )
        self.assertEqual(
            cfg_eig["Domains"]["Materials"][1]["LossTan"], [1e-7, 1e-7, 2e-7]
        )
        self.assertEqual(len(cfg_eig["Boundaries"]["LumpedPort"]), 2)
        for lp in cfg_eig["Boundaries"]["LumpedPort"]:
            self.assertNotIn("Name", lp)
        self.assertIn("Impedance", cfg_eig["Boundaries"])
        self.assertIn("Postprocessing", cfg_eig["Boundaries"])

        # Scalar Material.tan_delta serialization
        cfg_scalar = build_palace_config(
            problem,
            EigenmodeStudy(),
            physical_groups=groups,
            materials={
                "silicon": Material(name="silicon", eps_r=11.45, tan_delta=2e-6)
            },
        )
        self.assertAlmostEqual(cfg_scalar["Domains"]["Materials"][0]["LossTan"], 2e-6)

        cfg_es = build_palace_config(
            problem,
            ElectrostaticStudy(),
            physical_groups=groups,
            materials=mats,
        )
        self.assertEqual(cfg_es["Problem"]["Type"], "Electrostatic")
        self.assertEqual(len(cfg_es["Boundaries"]["Terminal"]), 2)
        self.assertEqual(cfg_es["Boundaries"]["Ground"]["Attributes"], [12, 30])
        self.assertNotIn("LumpedPort", cfg_es["Boundaries"])
        self.assertNotIn("PEC", cfg_es["Boundaries"])
        self.assertNotIn("Absorbing", cfg_es["Boundaries"])

        cfg_ms = build_palace_config(
            problem,
            MagnetostaticStudy(terminals=["Q1_pad_top", "Q1_pad_bot"]),
            physical_groups=groups,
            materials=mats,
        )
        self.assertEqual(cfg_ms["Problem"]["Type"], "Magnetostatic")
        self.assertEqual(cfg_ms["Solver"]["Magnetostatic"]["Save"], 0)
        self.assertNotIn("Terminal", cfg_ms["Boundaries"])
        self.assertNotIn("LumpedPort", cfg_ms["Boundaries"])
        self.assertEqual(
            cfg_ms["Boundaries"]["SurfaceCurrent"],
            [
                {"Index": 1, "Attributes": [10], "Direction": "+X"},
                {"Index": 2, "Attributes": [11], "Direction": "+X"},
            ],
        )
        self.assertEqual(cfg_ms["Boundaries"]["PEC"]["Attributes"], [12, 30])

        cfg_drv = build_palace_config(
            problem,
            DrivenStudy(sweep=Sweep(start_ghz=3.0, stop_ghz=8.0, count=51)),
            physical_groups=groups,
            materials=mats,
        )
        self.assertEqual(cfg_drv["Problem"]["Type"], "Driven")
        self.assertAlmostEqual(cfg_drv["Solver"]["Driven"]["FreqStep"], 0.1)
        self.assertTrue(
            any(p.get("Excitation") for p in cfg_drv["Boundaries"]["LumpedPort"])
        )

        with self.assertRaises(ValueError):
            build_palace_config(problem, EigenmodeStudy(), device="TPU")
        with self.assertRaises(ValueError):
            build_palace_config(problem, EigenmodeStudy(), order=0)

    def test_parses_unit_suffixed_hfss_inductance_strings_without_pyaedt(self):
        """Regression: open-source installs without pyaedt store '10nH' strings in qgeometry."""
        from qiskit_metal import designs
        from qiskit_metal.analyses.simulation.problem import (
            EigenmodeStudy,
            SimulationProblem,
        )
        from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket

        design = designs.DesignPlanar({}, overwrite_enabled=True)
        TransmonPocket(design, "Q1")
        jtable = design.qgeometry.tables["junction"]
        drop_cols = [
            c
            for c in ("aedt_hfss_inductance", "aedt_hfss_capacitance")
            if c in jtable.columns
        ]
        if drop_cols:
            jtable = jtable.drop(columns=drop_cols)
        jtable = jtable.copy()
        jtable["hfss_inductance"] = "12.5nH"
        jtable["hfss_capacitance"] = "1.5fF"
        design.qgeometry.tables["junction"] = jtable

        problem = SimulationProblem.from_run_args(design)
        cfg = build_palace_config(problem, EigenmodeStudy(n_modes=1))
        lp = cfg["Boundaries"]["LumpedPort"][0]
        self.assertAlmostEqual(lp["L"], 12.5e-9, places=15)
        self.assertAlmostEqual(lp["C"], 1.5e-15, places=21)


class TestPalaceReadersAndRenderer(unittest.TestCase):
    def test_eigenmode_electrostatic_magnetostatic_driven_readers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eig_dir = root / "eig"
            cfg = _write_palace_eigenmode_fixture(eig_dir, lj_h=12e-9)
            eres = read_palace_eigenmode(eig_dir, cfg)
            self.assertEqual(len(eres.modes.freq_ghz), 2)
            self.assertAlmostEqual(eres.modes.freq_ghz[0], 5.10, places=6)
            self.assertIsNotNone(eres.junction_epr)
            self.assertIsNotNone(eres.junction_epr.surface_epr)
            self.assertIsNotNone(eres.convergence)
            self.assertEqual(len(eres.convergence.table), 2)

            # Electrostatic: (a) directory with BOTH terminal-C.csv (Maxwell) and
            # terminal-Cm.csv (mutual) prefers terminal-C.csv cleanly.
            es_both_dir = root / "es_both"
            es_both_dir.mkdir()
            (es_both_dir / "terminal-C.csv").write_text(
                "i, C[i][1] (F), C[i][2] (F)\n"
                "1, 92.0e-15, -12.0e-15\n"
                "2, -12.0e-15, 87.0e-15\n",
                encoding="utf-8",
            )
            (es_both_dir / "terminal-Cm.csv").write_text(
                "i, C_m[i][1] (F), C_m[i][2] (F)\n"
                "1, 80.0e-15, 12.0e-15\n"
                "2, 12.0e-15, 75.0e-15\n",
                encoding="utf-8",
            )
            cap = read_palace_electrostatic(
                es_both_dir, conductor_names=["pad_a", "pad_b"]
            )
            self.assertEqual(cap.ground_row, "synthesized")
            self.assertEqual(list(cap.matrix.index), ["ground", "pad_a", "pad_b"])
            self.assertAlmostEqual(float(cap.matrix.loc["pad_a", "pad_b"]), -12.0)
            self.assertAlmostEqual(float(cap.matrix.loc["pad_a", "pad_a"]), 92.0)
            self.assertAlmostEqual(
                float(cap.matrix.values.sum(axis=1).max()), 0.0, places=9
            )

            # (b) Directory with ONLY terminal-Cm.csv converts mutual -> Maxwell cleanly.
            es_cm_dir = root / "es_cm_only"
            es_cm_dir.mkdir()
            (es_cm_dir / "terminal-Cm.csv").write_text(
                "i, C_m[i][1] (F), C_m[i][2] (F)\n"
                "1, 80.0e-15, 12.0e-15\n"
                "2, 12.0e-15, 75.0e-15\n",
                encoding="utf-8",
            )
            cap_cm = read_palace_electrostatic(
                es_cm_dir, conductor_names=["pad_a", "pad_b"]
            )
            self.assertAlmostEqual(float(cap_cm.matrix.loc["pad_a", "pad_b"]), -12.0)
            self.assertAlmostEqual(float(cap_cm.matrix.loc["pad_a", "pad_a"]), 92.0)
            self.assertAlmostEqual(float(cap_cm.matrix.loc["pad_b", "pad_b"]), 87.0)
            self.assertAlmostEqual(
                float(cap_cm.matrix.values.sum(axis=1).max()), 0.0, places=9
            )

            # Magnetostatic (#986)
            ms_dir = root / "ms"
            ms_dir.mkdir()
            (ms_dir / "terminal-M.csv").write_text(
                "i, M[i][1] (H), M[i][2] (H)\n1, 4.5e-9, 0.3e-9\n2, 0.3e-9, 5.1e-9\n",
                encoding="utf-8",
            )
            ind = read_palace_magnetostatic(
                ms_dir, terminal_names=["loop_1", "loop_2"], units="nH"
            )
            self.assertEqual(ind.units, "nH")
            self.assertAlmostEqual(float(ind.matrix.loc["loop_1", "loop_1"]), 4.5)
            self.assertAlmostEqual(float(ind.matrix.loc["loop_1", "loop_2"]), 0.3)

            # Driven -> Network -> to_dataframes (uses Palace v0.20.0 '(deg.)' header)
            drv_dir = root / "drv"
            drv_dir.mkdir()
            (drv_dir / "port-S.csv").write_text(
                "f (GHz), |S[1][1]| (dB), arg(S[1][1]) (deg.)\n"
                "4.5, -1.0, -45.0\n"
                "5.0, -0.5, 179.0\n"
                "5.5, -1.0, 45.0\n",
                encoding="utf-8",
            )
            net = read_palace_driven(drv_dir, port_names=["P1"])
            self.assertEqual(net.ports, ["P1"])
            self.assertAlmostEqual(
                float(__import__("numpy").angle(net.S[0, 0, 0], deg=True)),
                -45.0,
                places=6,
            )
            df_z, df_y, df_s = net.to_dataframes()
            self.assertEqual(len(df_z), 3)
            self.assertEqual(len(df_y), 3)
            self.assertEqual(len(df_s), 3)

    def test_runner_and_qpalace_renderer_with_epr(self):
        from qiskit_metal import designs
        from qiskit_metal.analyses.quantization import EPRanalysis
        from qiskit_metal.analyses.simulation import EigenmodeSim
        from qiskit_metal.analyses.simulation.results import SolverBackend
        from qiskit_metal.qlibrary.qubits.transmon_pocket import TransmonPocket

        with patch("shutil.which", side_effect=lambda name: f"/usr/bin/{name}"):
            runner = PalaceRunner("palace", n_procs=4, launcher="mpiexec")
            cmd = runner.build_command("palace_config.json", resolve=True)
            self.assertEqual(
                cmd,
                [
                    "/usr/bin/mpiexec",
                    "-np",
                    "4",
                    "/usr/bin/palace",
                    "palace_config.json",
                ],
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eig_dir = root / "eig_mock"
            _write_palace_eigenmode_fixture(eig_dir)

            design = designs.DesignPlanar({}, overwrite_enabled=True)
            TransmonPocket(design, "Q1")
            palace_r = QPalaceRenderer(design, initiate=False)
            self.assertIsInstance(palace_r, SolverBackend)
            self.assertEqual(palace_r.element_table_data, {})
            design.renderers["palace"] = palace_r

            palace_r.options["workdir"] = str(root / "work")
            palace_r.options["mock_output_dir"] = str(eig_dir)
            palace_r.options["device"] = "GPU"

            sim = EigenmodeSim(design, "palace")
            sim.setup.n_modes = 2
            sim.run_sim()
            self.assertIsNotNone(sim.modes)
            self.assertIsNotNone(sim.junction_epr)
            self.assertEqual(sim.provenance.backend, "palace")

            # Also verify direct MagnetostaticStudy call on QPalaceRenderer
            ms_dir = root / "ms_mock"
            ms_dir.mkdir()
            (ms_dir / "terminal-M.csv").write_text(
                "i, M[i][1] (H)\n1, 3.2e-9\n", encoding="utf-8"
            )
            palace_r.options["mock_output_dir"] = str(ms_dir)
            ind = palace_r.solve(MagnetostaticStudy(terminals=["pad_a"]))
            self.assertAlmostEqual(float(ind.matrix.iloc[0, 0]), 3.2)

            # Switch back for EPRanalysis round-trip
            palace_r.options["mock_output_dir"] = str(eig_dir)
            epr = EPRanalysis(design)
            epr.sim = sim
            res = epr.run_epr()
            self.assertIn("0", res)
            self.assertIn("chi_O1", res["0"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

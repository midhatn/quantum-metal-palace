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
"""``QPalaceRenderer``: Quantum Metal ``SolverBackend`` plugin for AWS Palace."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from qiskit_metal import Dict
from qiskit_metal.analyses.simulation.capabilities import Capabilities
from qiskit_metal.renderers.renderer_base import QRendererAnalysis

from quantum_metal_palace.config_builder import MagnetostaticStudy, build_palace_config
from quantum_metal_palace.readers import (
    read_palace_driven,
    read_palace_eigenmode,
    read_palace_electrostatic,
    read_palace_magnetostatic,
)
from quantum_metal_palace.runner import PalaceRunner

if TYPE_CHECKING:
    from qiskit_metal.analyses.simulation.problem import SimulationProblem
    from qiskit_metal.designs import QDesign

__all__ = ["QPalaceRenderer"]


class QPalaceRenderer(QRendererAnalysis):
    """License-free AWS Palace MPI/CPU/GPU solver backend plugin.

    Discovered automatically via the ``qiskit_metal.renderers`` entry point
    ``palace = "quantum_metal_palace.renderer:QPalaceRenderer"``.
    """

    name = "palace"
    # Intentionally empty so installing this plugin never changes
    # QGeometry component column counts (see qiskit-metal tests/test_designs.py).
    element_table_data: ClassVar[dict[Any, Any]] = {}

    capabilities = Capabilities(
        label="AWS Palace (MPI / CPU / GPU)",
        studies=frozenset({"eigenmode", "electrostatic", "magnetostatic", "driven"}),
        simulation_classes=True,
        ports=frozenset({"lumped_sheet", "lumped_line", "wave_port"}),
        junctions=frozenset({"inductor", "port", "open"}),
        boundaries=frozenset(
            {
                "pec",
                "pmc_wall",
                "pmc_symmetry",
                "pec_symmetry",
                "absorbing",
                "open_electrostatic",
            }
        ),
        outputs=frozenset(
            {
                "frequencies",
                "q",
                "junction_epr",
                "capacitance",
                "inductance",
                "network",
                "fields",
            }
        ),
        geometry=frozenset(
            {"ground_cutouts", "sheet_metal", "thick_metal", "multi_layer"}
        ),
        materials=frozenset(
            {"options", "from_layer_stack", "anisotropic", "loss_tangent"}
        ),
        element_orders=(1, 2, 3, 4),
        adaptive_refinement=True,
        parallel="mpi_gpu",
        requires=("quantum-metal-palace", "palace binary (for live runs)"),
        notes=(
            "Builds Palace JSON configs, exports Gmsh meshes in meters, runs "
            "serial/MPI/GPU Palace jobs, and adapts results into Stage-1 / pyEPR."
        ),
    )

    default_options = Dict(
        device="CPU",
        order=2,
        amr_max_its=0,
        amr_tol=1e-2,
        n_procs=1,
        launcher=None,
        palace_executable="palace",
        workdir=None,
        mesh_unit="m",
        dry_run=False,
        mock_output_dir=None,
    )

    def __init__(
        self,
        design: QDesign,
        initiate: bool = False,
        options: Dict | None = None,
    ) -> None:
        self._problem: SimulationProblem | None = None
        self._resolved_materials: dict = {}
        self._mesh_path: Path | None = None
        self._physical_groups: Any = None
        self._mesh_stats: Any = None
        self.last_config: dict[str, Any] | None = None
        self.last_run = None
        super().__init__(design, initiate=initiate, options=options)

    def _initiate_renderer(self) -> bool:
        return True

    @property
    def initialized(self) -> bool:
        return self.initiated

    def _close_renderer(self) -> bool:
        return True

    def render_chips(self):
        return None

    def render_chip(self, name):
        return None

    def render_components(self, selection=None):
        return None

    def render_component(self, component):
        return None

    def render_element(self, element):
        return None

    def render_element_path(self, path):
        return None

    def render_element_poly(self, poly):
        return None

    def render_element_junction(self, junc):
        return None

    def save_screenshot(self, path: str | None = None, show: bool = True):
        return None

    def render_design(self, selection=None, open_pins=None, **kwargs):
        from qiskit_metal.analyses.simulation.problem import SimulationProblem

        problem = SimulationProblem.from_run_args(
            self.design,
            components=selection,
            open_terminations=open_pins,
            port_list=kwargs.get("port_list"),
            jj_to_port=kwargs.get("jj_to_port"),
            ignored_jjs=kwargs.get("ignored_jjs"),
            box_plus_buffer=kwargs.get("box_plus_buffer", True),
        )
        self.prepare(problem)

    def prepare(self, problem: SimulationProblem) -> None:
        """Resolve materials and optionally mesh design via ``QGmshRenderer``."""
        from qiskit_metal.analyses.simulation.materials import resolve_design_materials

        self._problem = problem
        self._resolved_materials = resolve_design_materials(
            problem.design,
            overrides=getattr(problem, "materials", None),
        )

        workdir = (
            Path(str(self._options["workdir"]))
            if self._options["workdir"]
            else Path(tempfile.mkdtemp(prefix="qm_palace_"))
        )
        workdir.mkdir(parents=True, exist_ok=True)
        self._mesh_path = workdir / "model.msh"
        self._physical_groups = None
        self._mesh_stats = None

        gmsh_r = getattr(problem.design, "renderers", {}).get("gmsh")
        if gmsh_r is not None and not self._options.get("mock_output_dir"):
            try:
                open_pins = [
                    (o.pin.component, o.pin.pin)
                    for o in (problem.open_terminations or ())
                ]
                gmsh_r.render_design(
                    selection=list(problem.components or []) or None,
                    open_pins=open_pins or None,
                    mesh_geoms=True,
                )
                self._physical_groups = getattr(gmsh_r, "group_map", None) or getattr(
                    gmsh_r, "physical_groups", None
                )
                unit = str(self._options.get("mesh_unit", "m"))
                if hasattr(gmsh_r, "export_mesh_with_unit"):
                    gmsh_r.export_mesh_with_unit(str(self._mesh_path), unit=unit)
                else:
                    gmsh_r.export_mesh(str(self._mesh_path), scaling_factor=1e-3)
            except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
                self.logger.warning(
                    "QPalaceRenderer.prepare could not export live Gmsh mesh (%s); "
                    "continuing with symbolic physical group mapping.",
                    exc,
                )

    def build_config(self, study: Any) -> dict[str, Any]:
        """Construct Palace JSON configuration for *study*."""
        if self._problem is None:
            raise RuntimeError(
                "Call QPalaceRenderer.prepare(problem) before build_config()."
            )
        mesh_unit = str(self._options.get("mesh_unit", "m")).lower()
        l0 = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6}.get(mesh_unit, 1.0)
        workdir = (
            self._mesh_path.parent
            if self._mesh_path is not None
            else Path(tempfile.mkdtemp(prefix="qm_palace_"))
        )
        out_dir = str(workdir / "palace_out")
        cfg = build_palace_config(
            self._problem,
            study,
            mesh_path=str(self._mesh_path or "model.msh"),
            physical_groups=self._physical_groups,
            materials=self._resolved_materials,
            l0_meters=l0,
            device=str(self._options["device"]),
            order=int(getattr(study, "order", None) or self._options["order"]),
            amr_max_its=int(self._options["amr_max_its"]),
            amr_tol=float(self._options["amr_tol"]),
            output_dir=out_dir,
        )
        self.last_config = cfg
        return cfg

    def solve(self, study: Any) -> Any:
        """Execute *study* with Palace (or read from ``mock_output_dir``) and
        return the Stage-1 result object.
        """
        cfg = self.build_config(study)
        cfg_path_dir = Path(str(cfg["Model"]["Mesh"])).parent
        runner = PalaceRunner(
            executable=str(self._options["palace_executable"]),
            launcher=self._options["launcher"],
            n_procs=int(self._options["n_procs"]),
        )

        mock_dir = self._options.get("mock_output_dir")
        if mock_dir is not None:
            out_dir = Path(str(mock_dir))
            self.last_run = runner.run(cfg, workdir=cfg_path_dir, dry_run=True)
        elif self._options.get("dry_run"):
            self.last_run = runner.run(cfg, workdir=cfg_path_dir, dry_run=True)
            return self.last_run
        else:
            self.last_run = runner.run(cfg, workdir=cfg_path_dir, dry_run=False)
            out_dir = self.last_run.output_dir

        eff_order = int(cfg["Solver"]["Order"])
        study_kind = str(cfg["Problem"]["Type"]).lower()
        if study_kind == "eigenmode":
            return read_palace_eigenmode(
                out_dir,
                cfg,
                materials=self._resolved_materials,
                order=eff_order,
                mesh_stats=self._mesh_stats,
            )
        if study_kind == "electrostatic":
            return read_palace_electrostatic(
                out_dir,
                materials=self._resolved_materials,
                order=eff_order,
                mesh_stats=self._mesh_stats,
            )
        if study_kind == "magnetostatic" or isinstance(study, MagnetostaticStudy):
            return read_palace_magnetostatic(
                out_dir,
                materials=self._resolved_materials,
                order=eff_order,
                mesh_stats=self._mesh_stats,
            )
        if study_kind == "driven":
            port_names = [
                getattr(p, "name", f"port_{k}")
                for k, p in enumerate(self._problem.ports or (), start=1)
            ] or None
            return read_palace_driven(
                out_dir,
                port_names=port_names,
                materials=self._resolved_materials,
                order=eff_order,
                mesh_stats=self._mesh_stats,
            )
        raise TypeError(f"Unsupported Palace study type: {type(study).__name__}")

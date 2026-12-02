# quantum-metal-palace

[![CI](https://github.com/midhatn/quantum-metal-palace/actions/workflows/ci.yml/badge.svg)](https://github.com/midhatn/quantum-metal-palace/actions/workflows/ci.yml)

License-free open-source **AWS Palace** (MPI / CPU / GPU) finite-element
plugin for [Qiskit Metal](https://github.com/qiskit-community/qiskit-metal)
and [pyEPR](https://github.com/zlatko-minev/pyEPR).

## Features

- Auto-registered via the `qiskit_metal.renderers` entry point (`design.renderers.palace`)
- Supports all four AWS Palace physics formulations:
  - **Eigenmode** -> `EigenmodeResult` (parsed via `pyEPR.palace.parse_palace_output`, feeding `EPRanalysis.run_epr()`)
  - **Electrostatic** -> `Capacitance` (Maxwell capacitance matrix with synthesized ground row)
  - **Magnetostatic** -> `Inductance` (multi-terminal inductance matrix, addressing `#986`)
  - **Driven** -> `Network` (multi-port `S` / `Z` / `Y` parameters, feeding `Network.to_bbq()`)
- Supports higher-order curved Nedelec elements (`Solver.Order = 1..4`), AMR refinement (`Model.Refinement`), anisotropic permittivity tensors, TLS surface loss interfaces (`Boundaries.Postprocessing.Dielectric`), and portable `Solver.Device = "CPU" | "GPU"` MPI execution.

## Usage

```python
from qiskit_metal import designs
from qiskit_metal.analyses.simulation import EigenmodeSim
from qiskit_metal.analyses.quantization import EPRanalysis

design = designs.DesignPlanar()
sim = EigenmodeSim(design, "palace")
sim.run_sim()

epr = EPRanalysis(design)
epr.sim = sim
epr.run_epr()
```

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
"""Portable subprocess & MPI runner for AWS Palace (CPU / GPU)."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["PalaceRunResult", "PalaceRunner"]


@dataclass(frozen=True)
class PalaceRunResult:
    """Metadata returned after invoking (or dry-running) AWS Palace."""

    command: list[str]
    config_path: Path
    output_dir: Path
    returncode: int
    stdout: str = ""
    stderr: str = ""
    dry_run: bool = False


class PalaceRunner:
    """Resolve and execute AWS Palace on serial CPU, MPI, or GPU nodes.

    Args:
        executable: Name or path to the ``palace`` binary (default ``"palace"``).
        launcher: Optional MPI launcher (e.g. ``"mpirun"``, ``"mpiexec"``, ``"srun"``).
            When ``None`` and ``n_procs > 1``, searches for ``mpiexec`` / ``mpirun``.
        n_procs: Number of MPI ranks (``1`` runs serial ``palace config.json``).
        env: Optional extra environment variables merged with ``os.environ``.
    """

    def __init__(
        self,
        executable: str = "palace",
        *,
        launcher: str | None = None,
        n_procs: int = 1,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if int(n_procs) < 1:
            raise ValueError(f"n_procs must be >= 1, got {n_procs}.")
        self.executable = str(executable)
        self.launcher = launcher
        self.n_procs = int(n_procs)
        self.env = dict(env or {})

    def resolve_executable(self) -> str:
        """Locate the configured Palace binary or raise ``FileNotFoundError``."""
        path = shutil.which(self.executable)
        if path is None and Path(self.executable).is_file():
            path = str(Path(self.executable).resolve())
        if path is None:
            raise FileNotFoundError(
                f"AWS Palace binary {self.executable!r} not found on PATH. "
                "Install Palace or set QPalaceRenderer.options['palace_executable'] "
                "or options['mock_output_dir'] for offline postprocessing."
            )
        return path

    def resolve_launcher(self) -> str | None:
        """Locate the MPI launcher when ``n_procs > 1``."""
        if self.n_procs <= 1 and not self.launcher:
            return None
        candidates = [self.launcher] if self.launcher else ["mpiexec", "mpirun", "srun"]
        for cand in candidates:
            if not cand:
                continue
            hit = shutil.which(cand)
            if hit is not None:
                return hit
        if self.launcher:
            raise FileNotFoundError(
                f"Configured MPI launcher {self.launcher!r} not found on PATH."
            )
        raise FileNotFoundError(
            "n_procs > 1 requested for Palace, but no MPI launcher "
            "(mpiexec, mpirun, srun) was found on PATH."
        )

    def build_command(
        self,
        config_path: str | Path,
        *,
        extra_args: Sequence[str] = (),
        resolve: bool = True,
    ) -> list[str]:
        """Construct the argv list to launch AWS Palace."""
        exe = self.resolve_executable() if resolve else self.executable
        cfg_str = str(Path(config_path))
        cmd: list[str] = []
        if self.n_procs > 1 or self.launcher:
            launch = (
                self.resolve_launcher() if resolve else (self.launcher or "mpiexec")
            )
            if launch is not None:
                base = Path(launch).name.lower()
                if "srun" in base:
                    cmd.extend([launch, "-n", str(self.n_procs)])
                else:
                    cmd.extend([launch, "-np", str(self.n_procs)])
        cmd.append(exe)
        cmd.extend(str(a) for a in extra_args)
        cmd.append(cfg_str)
        return cmd

    def write_config(self, config: Mapping[str, Any], config_path: str | Path) -> Path:
        """Write Palace JSON configuration cleanly to *config_path*."""
        out = Path(config_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(config, indent=2), encoding="utf-8")
        return out

    def run(
        self,
        config_or_path: Mapping[str, Any] | str | Path,
        *,
        workdir: str | Path | None = None,
        config_filename: str = "palace_config.json",
        extra_args: Sequence[str] = (),
        dry_run: bool = False,
        timeout: float | None = None,
    ) -> PalaceRunResult:
        """Write config if mapping, and run AWS Palace (unless ``dry_run=True``)."""
        if isinstance(config_or_path, Mapping):
            base_dir = Path(workdir) if workdir is not None else Path.cwd()
            cfg_path = self.write_config(config_or_path, base_dir / config_filename)
            out_dir = Path(
                str(config_or_path.get("Problem", {}).get("Output", base_dir / "out"))
            )
            if not out_dir.is_absolute():
                out_dir = (cfg_path.parent / out_dir).resolve()
        else:
            cfg_path = Path(config_or_path).resolve()
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            raw_out = data.get("Problem", {}).get("Output", cfg_path.parent / "out")
            out_dir = Path(str(raw_out))
            if not out_dir.is_absolute():
                out_dir = (cfg_path.parent / out_dir).resolve()

        out_dir.mkdir(parents=True, exist_ok=True)

        if dry_run:
            cmd = self.build_command(cfg_path, extra_args=extra_args, resolve=False)
            return PalaceRunResult(
                command=cmd,
                config_path=cfg_path,
                output_dir=out_dir,
                returncode=0,
                dry_run=True,
            )

        import os

        cmd = self.build_command(cfg_path, extra_args=extra_args, resolve=True)
        merged_env = os.environ.copy()
        merged_env.update(self.env)
        proc = subprocess.run(
            cmd,
            cwd=str(cfg_path.parent),
            env=merged_env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Palace exited with code {proc.returncode}.\n"
                f"Command: {' '.join(cmd)}\n"
                f"Stderr:\n{proc.stderr[-2000:]}"
            )
        return PalaceRunResult(
            command=cmd,
            config_path=cfg_path,
            output_dir=out_dir,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            dry_run=False,
        )

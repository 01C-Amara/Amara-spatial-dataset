"""Figure 10: mesh-to-embodiment robotics figure via the AmaraRoboticsLab renderer."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from data import paths


DEFAULT_OUT = paths.FIGURES_DIR / "mesh_to_embodiment_notitle_transparent.png"
DEFAULT_PANELS = paths.FIGURES_DIR / "mesh_to_embodiment_panels"


def default_python(root: Path) -> Path:
    if os.name == "nt":
        return root / ".venv" / "Scripts" / "python.exe"
    return root / ".venv" / "bin" / "python"


def resolve_robotics_root(arg: str | None) -> Path:
    candidate = arg or os.environ.get("AMARA_ROBOTICS_ROOT")
    if not candidate:
        raise SystemExit("Set AMARA_ROBOTICS_ROOT or pass --robotics-root.")
    root = Path(candidate).expanduser().resolve()
    script = root / "scripts" / "render_figure_pbr.py"
    if not script.is_file():
        raise SystemExit(f"missing robotics renderer: {script}")
    return root


def run_renderer(args: argparse.Namespace) -> Path:
    root = resolve_robotics_root(args.robotics_root)
    python = Path(args.python or default_python(root)).expanduser().resolve()
    if not python.is_file():
        raise SystemExit(f"missing robotics Python: {python}")

    out = Path(args.out).expanduser().resolve()
    panels = Path(args.panels_dir).expanduser().resolve()
    cmd = [
        str(python),
        str(root / "scripts" / "render_figure_pbr.py"),
        "--asset", args.asset,
        "--mode", args.mode,
        "--samples", str(args.samples),
        "--width", str(args.width),
        "--height", str(args.height),
        "--background", args.background,
        "--out-dir", str(panels),
        "--out", str(out),
    ]
    if not args.with_title:
        cmd.append("--no-title")

    subprocess.run(cmd, cwd=root, check=True)
    if not out.is_file():
        raise RuntimeError(f"renderer did not write {out}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robotics-root", default=None,
                    help="Path to the AmaraRoboticsLab checkout.")
    ap.add_argument("--python", default=None,
                    help="Python executable for the AmaraRoboticsLab environment.")
    ap.add_argument("--asset", default="WatermelonFruitPop")
    ap.add_argument("--mode", choices=("vhacd", "convex"), default="vhacd")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--background", choices=("black", "white", "transparent"), default="transparent")
    ap.add_argument("--with-title", action="store_true")
    ap.add_argument("--panels-dir", default=str(DEFAULT_PANELS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    paths.ensure_output_dirs()
    out = run_renderer(args)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

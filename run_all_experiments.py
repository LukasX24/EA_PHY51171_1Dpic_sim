"""Execute all PIC simulations and generate all 8 presentation dashboards."""

from __future__ import annotations
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    scripts = [
        ROOT / "production" / "run_benchmarks.py",
        ROOT / "production" / "run_diagnostics.py",
        ROOT / "production" / "run_instabilities.py",
        ROOT / "analysis" / "plot_benchmarks.py",
        ROOT / "analysis" / "plot_diagnostics.py",
        ROOT / "analysis" / "plot_instabilities.py",
    ]
    for script in scripts:
        print(f"\n=== Running {script.relative_to(ROOT)} ===")
        subprocess.run([sys.executable, str(script)], check=True)


if __name__ == "__main__":
    main()
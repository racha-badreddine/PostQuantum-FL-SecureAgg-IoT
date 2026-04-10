from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Compatibility shim. Canonical Flower runtime is run_app.py",
	)
	parser.add_argument(
		"--config",
		default="./configs/app_config_initial.json",
		help="Path to app JSON config",
	)
	parser.add_argument(
		"--mode",
		choices=["python", "cli"],
		default="python",
		help="python: in-process run_simulation, cli: run 'flwr run'",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	repo_root = Path(__file__).resolve().parents[1]
	run_app_path = repo_root / "run_app.py"
	print(
		"[info] src.flower_workflow is deprecated. Delegating to run_app.py (canonical runtime).",
		flush=True,
	)
	subprocess.run(
		[
			sys.executable,
			str(run_app_path),
			"--mode",
			args.mode,
			"--config",
			args.config,
		],
		check=True,
	)


if __name__ == "__main__":
	main()

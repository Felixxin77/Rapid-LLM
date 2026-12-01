"""Regenerate the ECE 201C Project 4 presentation results."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "output/mtp_original/results.json"


def run_experiment(module, output_dir, *options):
    subprocess.run(
        [sys.executable, "-m", module, "--output-dir", str(output_dir), *options],
        cwd=ROOT,
        check=True,
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/reproduction")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1),
                        help="CPU workers for the case-study sweep (default: up to 6)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    from experiments.mtp.plot_case_studies import plot_acceptance, plot_case_studies
    from experiments.mtp.presentation_results import write_report

    original = read_json(BASELINE)
    out = args.output_dir.expanduser().resolve()
    required_dir = out / "mtp"
    public_dir = out / "mtp_public"
    studies_dir = out / "mtp_case_studies"

    run_experiment("experiments.mtp.run", required_dir)
    run_experiment("experiments.mtp.run", public_dir, "--public-check")
    run_experiment("experiments.mtp.case_studies", studies_dir, "--workers", str(args.workers))

    course = read_json(required_dir / "results.json")
    public = read_json(public_dir / "public_check.json")
    studies = read_json(studies_dir / "results.json")
    plot_acceptance(course["acceptance_study"], required_dir)
    plot_case_studies(studies, studies_dir)
    report = out / "presentation_results.md"
    write_report(report, course, original, studies, public)
    print(f"Presentation results written to {report}")


if __name__ == "__main__":
    main()

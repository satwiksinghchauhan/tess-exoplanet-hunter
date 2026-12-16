import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

PIPELINE_STAGES = [
    {
        "id": "1",
        "name": "Stage 1: Ephemeris, Radius & SNR Filtering",
        "script": "vet_candidates.py",
        "expected_output": "shortlist_candidates.csv",
    },
    {
        "id": "2",
        "name": "Stage 2: Multi-Sector Light Curve & Vetting Plots",
        "script": "deep_vet.py",
        "expected_output": "deep_vet_results.csv",
    },
    {
        "id": "3",
        "name": "Stage 3: Odd-Even Depth Consistency & CTOI Triage",
        "script": "stage3_vet.py",
        "expected_output": "stage3_ctoi_ready.csv",
    },
    {
        "id": "4",
        "name": "Stage 4: Gaia DR3 Isolation & Moment Centroids",
        "script": "stage4_final_vet.py",
        "expected_output": "stage3_ctoi_ready_tier_1.csv",
    },
    {
        "id": "5",
        "name": "Stage 5: TPF Aperture & Contamination Check",
        "script": "stage5_tpf_and_ctoi.py",
        "expected_output": "stage5_final_validation.csv",
    },
    {
        "id": "5.1",
        "name": "Stage 5.1: FFI Pixel Difference-Image Localization",
        "script": "stage5-1_ffi_tpf.py",
        "expected_output": "stage5_final_validation.csv",
    },
]


def count_csv_rows(csv_name: str) -> int:
    path = BASE_DIR / csv_name
    if not path.exists():
        return 0
    try:
        return len(pd.read_csv(path))
    except Exception:
        return 0


def run_script(script_name: str, label: str) -> bool:
    script_path = BASE_DIR / script_name
    if not script_path.exists():
        print(f"[ERROR] Missing script: {script_path}")
        return False

    print(f"\n{'=' * 72}")
    print(f"RUNNING {label} ({script_name})")
    print(f"{'=' * 72}")
    t0 = time.perf_counter()

    proc = subprocess.run(
        [sys.executable, "-u", str(script_path)],
        cwd=str(BASE_DIR),
    )
    elapsed = time.perf_counter() - t0

    if proc.returncode != 0:
        print(f"\n[FAILED] {script_name} exited with code {proc.returncode} after {elapsed:.1f}s.")
        return False

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Automated end-to-end exoplanet vetting funnel for planethunt."
    )
    parser.add_argument(
        "--start-stage",
        default="1",
        choices=["1", "2", "3", "4", "5", "5.1"],
        help="Stage ID to start from (default: 1).",
    )
    parser.add_argument(
        "--validate-top",
        action="store_true",
        help="Run TRICERATOPS (validate_fpp.py) and MCMC (mcmc_transit_fit.py) after Stage 5.1.",
    )
    args = parser.parse_args()

    stage_ids = [s["id"] for s in PIPELINE_STAGES]
    start_idx = stage_ids.index(args.start_stage)
    active_stages = PIPELINE_STAGES[start_idx:]

    pipeline_t0 = time.perf_counter()
    summary = []

    for stage in active_stages:
        ok = run_script(stage["script"], stage["name"])
        if not ok:
            print("\nPipeline halted due to stage failure.")
            sys.exit(1)

        out_csv = stage["expected_output"]
        n_surviving = count_csv_rows(out_csv)
        summary.append((stage["id"], stage["script"], out_csv, n_surviving))

        if n_surviving == 0 and out_csv != "stage5_final_validation.csv":
            print(f"\n[STOP] 0 candidates survived {stage['script']} ({out_csv}). Halting early.")
            break

    if args.validate_top:
        final_csv = BASE_DIR / "stage5_final_validation.csv"
        if final_csv.exists() and count_csv_rows("stage5_final_validation.csv") > 0:
            run_script("validate_fpp.py", "Stage 6A: TRICERATOPS Bayesian FPP Validation")
            run_script("mcmc_transit_fit.py", "Stage 6B: MCMC Mandel-Agol Transit Fit")
        else:
            print("\n[SKIP] No candidates in stage5_final_validation.csv for FPP/MCMC.")

    total_time = time.perf_counter() - pipeline_t0
    print(f"\n{'#' * 72}")
    print(f"AUTO-VET FUNNEL SUMMARY (Total runtime: {total_time / 60.0:.2f} min)")
    print(f"{'#' * 72}")
    for sid, script, out_csv, rows in summary:
        print(f"  Stage {sid:<3} | {script:<24} -> {out_csv:<30} ({rows} rows)")


if __name__ == "__main__":
    main()
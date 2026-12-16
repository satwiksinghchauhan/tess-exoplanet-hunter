# Distributed TESS Exoplanet Hunter

A small cross-platform setup for splitting a transit search across a few machines. It runs Box Least Squares (BLS) periodograms on NASA TESS light curves, looking for planet candidates around faint M-dwarfs. Once candidates turn up, a separate vetting pipeline tries to knock out the false positives.

## How it works

The search side has three parts:

* **Master node:** pulls faint M-dwarfs (`Tmag 11.5-15.5`, `Teff 2500-4200 K`) from the TESS Input Catalog through MAST TAP SQL, finds the direct SPOC/QLP light-curve `.fits` URLs, and fills a shared PostgreSQL queue.
* **PC worker (`pc_worker.py`):** takes one star at a time from the queue (`FOR UPDATE SKIP LOCKED`, and a claim is reclaimed after 2 hours). It skips stars with known TOIs or confirmed planets, uses up to 6 unique sectors, detrends them, runs BLS, and checks hits with Transit Least Squares (TLS).
* **Mobile worker (`mobile_worker.py`):** built for Android under Termux. It grabs single-sector stars in small batches, skips known hosts, and runs a detrended BLS search, pausing when the phone gets hot or the network drops.

A candidate is not a confirmed planet. Everything after the search is about trying to break it.

## Running a worker

### Windows
1. Install Python 3.10+ and tick **Add Python to PATH**.
2. Double-click `run_windows.bat`.
3. If you have a `venv` left over from an older version, run `venv\Scripts\pip.exe install -r requirements.txt` once.
4. The first time, it asks for the database password and a unique worker name.

### Linux
```bash
bash run_linux.sh
```

### Android (Termux from F-Droid)
```bash
termux-setup-storage
cd ~/storage/downloads/planethunt
bash run_android.sh
```

## Vetting the candidates

`auto_vet.py` runs the whole funnel in order and stops early if a stage leaves nothing behind:

```bash
python auto_vet.py
python auto_vet.py --start-stage 3
python auto_vet.py --validate-top
```

`--start-stage` picks up from a later stage (1, 2, 3, 4, 5 or 5.1) so you don't redo earlier ones. `--validate-top` adds the two heavy steps at the end.

| Stage | Script | What it does | Output |
|---|---|---|---|
| 1 | `vet_candidates.py` | Cross-matches against NASA's TOI and confirmed-planet lists, filters by SNR, makes phase-folded plots | `shortlist_candidates.csv` |
| 2 | `deep_vet.py` | Pulls stellar radii from the TIC, works out the planet size, runs an odd/even depth check, and flags likely eclipsing binaries | `deep_vet_results.csv` |
| 3 | `stage3_vet.py` | Looks for bright neighbours that could cause a blend, measures centroid shift during transit, recovers a proper T0 | `stage3_ctoi_ready.csv` |
| 4 | `stage4_final_vet.py` | Checks the ExoFOP TOI list, then draws a 4-panel diagnostic sheet per survivor | `stage3_ctoi_ready_tier_1.csv`, plots in `final_plots/` |
| 5 | `stage5_tpf_and_ctoi.py` | Difference image from the target pixel file, 1-pixel vs 3x3 depth comparison, CTOI and SPOC DV lookup | `stage5_final_validation.csv`, plots in `stage5_tpf_plots/` |
| 5.1 | `stage5-1_ffi_tpf.py` | Same idea using TESSCut full-frame cutouts, for stars with no target pixel file | `stage5_final_validation.csv` |
| 6A | `validate_fpp.py` | Gaia DR3 RUWE check, then a TRICERATOPS false-positive probability | `triceratops_probs_TIC247007337.csv` |
| 6B | `mcmc_transit_fit.py` | Mandel-Agol transit fit with emcee, plus the figures and parameter table | `paper_artifacts/` |

Each stage reads the previous stage's CSV, and falls back to a hardcoded target list if the CSV isn't there. Stages 6A and 6B are currently set up for TIC 247007337 only (the ID, ephemeris and stellar parameters are at the top of each script), so edit those if you want to validate something else. They also need `lightkurve`, `triceratops`, `emcee` and `corner` installed.

## Files

* `build_targets.py`: master catalog ingestion and FITS URL resolver
* `pc_worker.py`: desktop/laptop multi-sector BLS + TLS scanner
* `mobile_worker.py`: lightweight Android Termux scanner
* `vet_candidates.py`: stage 1 vetting, and where the candidate table is loaded from
* `deep_vet.py`, `stage3_vet.py`, `stage4_final_vet.py`, `stage5_tpf_and_ctoi.py`, `stage5-1_ffi_tpf.py`: stages 2 to 5.1
* `validate_fpp.py`, `mcmc_transit_fit.py`: stage 6 validation
* `auto_vet.py`: runs the stages in order
* `run_windows.bat` / `run_linux.sh` / `run_android.sh`: set up the environment and restart the worker if it dies
* `requirements.txt` / `requirements_mobile.txt` / `requirements_master.txt`: dependencies for the PC worker, the mobile worker and the master side

## License

MIT, see [LICENSE](LICENSE).
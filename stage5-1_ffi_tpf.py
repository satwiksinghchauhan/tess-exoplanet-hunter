import os
import io
import json
import zipfile
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from scipy.signal import medfilt

TARGETS = [
    {"tic_id": 247007337, "period_d": 7.787774,  "t0_btjd": 1797.471498, "dur_hr": 1.98, "depth_ppm": 1596.9,  "label": "Tier-1 Super-Earth (1.32 Re)"},
    {"tic_id": 54529963,  "period_d": 7.565080,  "t0_btjd": 1792.835337, "dur_hr": 5.50, "depth_ppm": 11058.3, "label": "Secondary Sub-Saturn (6.32 Re)"},
    {"tic_id": 265386046, "period_d": 9.871764,  "t0_btjd": 1793.067050, "dur_hr": 4.32, "depth_ppm": 4769.8,  "label": "Crowded-Field Check (4.09 Re)"},
    {"tic_id": 403434073, "period_d": 10.354309, "t0_btjd": 1793.834526, "dur_hr": 4.32, "depth_ppm": 16333.0, "label": "Crowded-Field Check (3.38 Re)"},
]

from pathlib import Path


def build_targets(fallback_targets, preferred_csvs=("stage3_ctoi_ready_tier_1.csv", "stage3_ctoi_ready.csv", "deep_vet_results.csv")):
    fb_map = {int(t["tic_id"]): t for t in fallback_targets if "tic_id" in t}

    deep_map = {}
    deep_path = Path(__file__).resolve().parent / "deep_vet_results.csv"
    if deep_path.exists():
        try:
            ddf = pd.read_csv(deep_path)
            if "tic_id" in ddf.columns:
                for _, r in ddf.iterrows():
                    deep_map[int(r["tic_id"])] = r.to_dict()
        except Exception:
            pass

    for csv_name in preferred_csvs:
        p = Path(__file__).resolve().parent / csv_name
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        id_col = next((c for c in ("tic_id", "TIC_ID", "TIC ID", "tic") if c in df.columns), None)
        if id_col is None or df.empty:
            continue

        if "stage3_status" in df.columns:
            ok = df[~df["stage3_status"].astype(str).str.contains("LIKELY NEB", case=False, na=False)]
            if not ok.empty:
                df = ok

        targets = []
        for _, row in df.iterrows():
            try:
                tid = int(row[id_col])
            except Exception:
                continue
            drow = deep_map.get(tid, {})
            fb = fb_map.get(tid, {})

            def pick(keys, default):
                for src in (row, drow, fb):
                    for k in keys:
                        if k in src and pd.notna(src[k]):
                            return src[k]
                return default

            period = float(pick(["period_d", "period_days", "period"], 5.0))
            t0 = float(pick(["t0_btjd", "t0"], 1797.471498))
            dur = float(pick(["dur_hr", "duration_hours", "dur"], 2.0))
            depth = float(pick(["depth_ppm", "depth"], 1500.0))
            lbl = str(pick(["label", "stage3_status", "verdict"], f"TIC {tid}"))

            targets.append({
                "tic_id": tid,
                "period_d": period,
                "t0_btjd": t0,
                "dur_hr": dur,
                "depth_ppm": depth,
                "label": lbl,
            })

        if targets:
            return targets

    return list(fallback_targets)

def check_ctoi_dv(tic_id):
    ctoi_status = "CLEAR (No CTOI logged yet)"
    try:
        ctoi_url = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
        r = requests.get(ctoi_url, timeout=25)
        if r.status_code == 200 and "TIC ID" in r.text:
            cdf = pd.read_csv(io.StringIO(r.text))
            m = cdf[cdf["TIC ID"].astype(int) == int(tic_id)]
            if not m.empty:
                periods = [f"{p:.4f}d" for p in m["Period (days)"].dropna()]
                ctoi_status = f"EXISTING CTOI ({len(m)} entry: P={','.join(periods)})"
    except Exception as e:
        ctoi_status = f"CTOI check skipped ({type(e).__name__})"

    dv_count = 0
    try:
        mast_url = "https://mast.stsci.edu/api/v0/invoke"
        req = {
            "service": "Mast.Caom.Filtered",
            "format": "json",
            "params": {
                "columns": "obs_id,dataproduct_type,obs_collection",
                "filters": [
                    {"paramName": "target_name", "values": [str(tic_id)]},
                    {"paramName": "obs_collection", "values": ["TESS"]},
                ],
            },
            "pagesize": 100,
            "page": 1,
        }
        r2 = requests.post(mast_url, data={"request": json.dumps(req)}, timeout=25)
        if r2.status_code == 200:
            obs = r2.json().get("data", [])
            dv_count = sum(
                1 for row in obs
                if "dvt" in str(row.get("obs_id", "")).lower()
                or "dv" in str(row.get("dataproduct_type", "")).lower()
            )
    except Exception:
        pass

    return ctoi_status, dv_count


def tic_coords(tic_id):
    url = "https://mast.stsci.edu/api/v0/invoke"
    req = {
        "service": "Mast.Catalogs.Filtered.Tic",
        "format": "json",
        "params": {
            "columns": "ID,ra,dec,Tmag",
            "filters": [{"paramName": "ID", "values": [str(tic_id)]}],
        },
        "pagesize": 5,
        "page": 1,
    }
    r = requests.post(url, data={"request": json.dumps(req)}, timeout=25)
    r.raise_for_status()
    rows = r.json().get("data", [])
    if not rows:
        return None
    return float(rows[0]["ra"]), float(rows[0]["dec"]), float(rows[0]["Tmag"])


def get_ffi_cubes(ra0, dec0, size=11):
    url = "https://mast.stsci.edu/tesscut/api/v0.1/astrocut"
    params = {"ra": float(ra0), "dec": float(dec0), "y": size, "x": size}
    r = requests.get(url, params=params, timeout=(15, 90))
    r.raise_for_status()
    cubes = []
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        for name in sorted(zf.namelist()):
            if name.endswith(".fits"):
                cubes.append((name, zf.read(name)))
    return cubes


def nearby_stars(ra0, dec0, tmag0, radius_deg=0.018):
    url = "https://mast.stsci.edu/api/v0/invoke"
    req = {
        "service": "Mast.Catalogs.Tic.Cone",
        "format": "json",
        "params": {"ra": float(ra0), "dec": float(dec0), "radius": radius_deg},
        "pagesize": 100,
        "page": 1,
    }
    r = requests.post(url, data={"request": json.dumps(req)}, timeout=30)
    r.raise_for_status()
    df = pd.DataFrame(r.json().get("data", []))
    if not df.empty:
        df["dtmag"] = df["Tmag"].astype(float) - tmag0
    return df


def run_ffi_check(target, out_dir="stage5_tpf_plots"):
    os.makedirs(out_dir, exist_ok=True)
    tic = int(target["tic_id"])
    period = float(target["period_d"])
    t0 = float(target["t0_btjd"])
    dur_d = float(target["dur_hr"]) / 24.0

    ctoi_status, dv_count = check_ctoi_dv(tic)
    coords = tic_coords(tic)
    if not coords:
        print(f"TIC {tic}: Could not resolve coordinates")
        return None
    ra0, dec0, tmag0 = coords

    cubes = get_ffi_cubes(ra0, dec0, size=11)
    if not cubes:
        print(f"TIC {tic}: No TESSCut FFI sectors available | {ctoi_status}")
        return None

    diff_stack = []
    out_stack = []
    all_t, all_1px, all_3x3 = [], [], []
    ref_wcs, tx, ty, cx_int, cy_int = None, 5.0, 5.0, 5, 5

    for fname, fbytes in cubes:
        with fits.open(io.BytesIO(fbytes), memmap=False) as hdul:
            data = hdul[1].data
            wcs = WCS(hdul[2].header)
            t = np.asarray(data["TIME"], dtype=float)
            flux_cube = np.asarray(data["FLUX"], dtype=float)
            q = np.asarray(data["QUALITY"], dtype=int)

            valid = (
                np.isfinite(t)
                & (q == 0)
                & np.all(np.isfinite(flux_cube), axis=(1, 2))
                & (np.nanmedian(flux_cube, axis=(1, 2)) > 0)
            )
            t, flux_cube = t[valid], flux_cube[valid]
            if len(t) < 50:
                continue

            border_mask = np.ones((flux_cube.shape[1], flux_cube.shape[2]), dtype=bool)
            border_mask[1:-1, 1:-1] = False
            sky_bg = np.nanmedian(flux_cube[:, border_mask], axis=1)[:, None, None]
            flux_cube = flux_cube - sky_bg

            cur_tx, cur_ty = wcs.world_to_pixel_values(ra0, dec0)
            ny, nx = flux_cube.shape[1], flux_cube.shape[2]
            c_x = int(np.clip(round(float(cur_tx)), 1, nx - 2))
            c_y = int(np.clip(round(float(cur_ty)), 1, ny - 2))

            if ref_wcs is None:
                ref_wcs, tx, ty, cx_int, cy_int = wcs, float(cur_tx), float(cur_ty), c_x, c_y

            dt_cad = np.median(np.diff(t))
            win = int(round(1.0 / max(dt_cad, 1e-4)))
            win = win + 1 if win % 2 == 0 else win
            win = max(11, min(win, len(t) - 1 if len(t) % 2 == 0 else len(t)))
            win = win - 1 if win % 2 == 0 else win

            lc1 = flux_cube[:, c_y, c_x]
            lc3 = np.sum(flux_cube[:, c_y - 1:c_y + 2, c_x - 1:c_x + 2], axis=(1, 2))
            if np.median(lc1) <= 0 or np.median(lc3) <= 0:
                continue

            lc1_n = lc1 / np.median(lc1)
            lc3_n = lc3 / np.median(lc3)
            med1 = np.where(medfilt(lc1_n, kernel_size=win) > 0.1, medfilt(lc1_n, kernel_size=win), 1.0)
            med3 = np.where(medfilt(lc3_n, kernel_size=win) > 0.1, medfilt(lc3_n, kernel_size=win), 1.0)

            all_t.append(t)
            all_1px.append(lc1_n / med1)
            all_3x3.append(lc3_n / med3)

            epoch = np.round((t - t0) / period).astype(int)
            dt = t - (t0 + epoch * period)
            in_tr = np.abs(dt) <= 0.4 * dur_d
            out_tr = (np.abs(dt) > 1.5 * dur_d) & (np.abs(dt) < 4.0 * dur_d)
            if np.sum(in_tr) >= 2 and np.sum(out_tr) >= 8:
                m_out = np.nanmedian(flux_cube[out_tr], axis=0)
                m_in = np.nanmedian(flux_cube[in_tr], axis=0)
                if m_out.shape == (11, 11):
                    out_stack.append(m_out)
                    diff = m_out - m_in
                    inner_diff = np.zeros_like(diff)
                    inner_diff[2:-2, 2:-2] = diff[2:-2, 2:-2]
                    diff_stack.append(inner_diff)

    if not all_t or not diff_stack:
        print(f"TIC {tic}: Insufficient FFI in-transit cadences across {len(cubes)} sector(s)")
        return None

    t_all = np.concatenate(all_t)
    f1_all = np.concatenate(all_1px)
    f3_all = np.concatenate(all_3x3)

    epoch = np.round((t_all - t0) / period).astype(int)
    dt = t_all - (t0 + epoch * period)
    in_tr = np.abs(dt) <= 0.4 * dur_d
    out_tr = (np.abs(dt) > 1.5 * dur_d) & (np.abs(dt) < 4.0 * dur_d)

    depth_1px = (np.median(f1_all[out_tr]) - np.mean(f1_all[in_tr])) * 1e6
    depth_3x3 = (np.median(f3_all[out_tr]) - np.mean(f3_all[in_tr])) * 1e6
    depth_ratio = depth_3x3 / depth_1px if depth_1px > 0 else np.nan

    mean_out = np.nanmedian(np.array(out_stack), axis=0)
    diff_img = np.nanmedian(np.array(diff_stack), axis=0)
    ny, nx = diff_img.shape

    peak_y, peak_x = np.unravel_index(np.argmax(diff_img), diff_img.shape)
    peak_offset_px = np.hypot(peak_x - tx, peak_y - ty)
    stars = nearby_stars(ra0, dec0, tmag0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle(
        f"Stage 5 FFI Cutout: TIC {tic} ({target['label']}) | {ctoi_status} | Sectors={len(diff_stack)} | SPOC DV={dv_count}",
        fontsize=10.5, fontweight="bold"
    )

    im0 = axes[0].imshow(mean_out, origin="lower", cmap="viridis")
    axes[0].scatter([tx], [ty], marker="*", s=180, color="red", edgecolors="white", label=f"TIC {tic}")
    axes[0].set_title("1. Out-of-Transit FFI Image (e-/s)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(diff_img, origin="lower", cmap="magma")
    axes[1].scatter([tx], [ty], marker="*", s=200, color="cyan", edgecolors="black", zorder=5, label="Target Star")
    axes[1].scatter([peak_x], [peak_y], marker="s", s=160, facecolors="none", edgecolors="lime", lw=2, label="Max Dip Pixel")
    if not stars.empty and ref_wcs is not None:
        others = stars[(stars["ID"].astype(int) != tic) & (stars["dtmag"] <= 5.5)]
        if not others.empty:
            sx, sy = ref_wcs.world_to_pixel_values(others["ra"].astype(float), others["dec"].astype(float))
            in_stamp = (sx >= -0.5) & (sx <= nx - 0.5) & (sy >= -0.5) & (sy <= ny - 0.5)
            axes[1].scatter(sx[in_stamp], sy[in_stamp], s=55, color="yellow", edgecolors="black", label="Neighbors (ΔT≤5.5)")
    axes[1].set_title(f"2. Stacked Difference Image (Offset: {peak_offset_px:.2f} px)")
    axes[1].legend(fontsize=7.5, loc="upper right")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    axes[2].bar(
        ["1x1 Core Pixel", "3x3 Pixel Box", "Catalog Depth"],
        [depth_1px, depth_3x3, target["depth_ppm"]],
        color=["steelblue", "darkorange", "seagreen"],
    )
    axes[2].set_ylabel("Measured Transit Depth (ppm)")
    axes[2].set_title(f"3. Aperture Blend Check (3x3 / 1x1 = {depth_ratio:.2f})")
    axes[2].grid(axis="y", alpha=0.3)

    for ax in axes[:2]:
        ax.set_xlabel("TESS Column (px)")
        ax.set_ylabel("TESS Row (px)")

    plt.tight_layout()
    out_file = os.path.join(out_dir, f"Stage5_FFI_TIC_{tic}.png")
    plt.savefig(out_file, dpi=160)
    plt.close(fig)

    verdict = "ON-TARGET / VERIFIED" if (peak_offset_px <= 1.2 and 0.4 <= depth_ratio <= 1.5) else "OFF-TARGET / BLENDED"
    print(
        f"TIC {tic} | {ctoi_status} | Sectors={len(diff_stack)} | 1px={depth_1px:.0f}ppm | "
        f"3x3={depth_3x3:.0f}ppm | PeakOff={peak_offset_px:.2f}px -> {verdict}"
    )
    return {
        "tic_id": tic,
        "ctoi_status": ctoi_status,
        "spoc_dv_reports": dv_count,
        "ffi_sectors": len(diff_stack),
        "depth_1px_ppm": round(depth_1px, 1),
        "depth_3x3_ppm": round(depth_3x3, 1),
        "ratio_3x3_to_1px": round(depth_ratio, 2),
        "peak_offset_px": round(peak_offset_px, 2),
        "stage5_verdict": verdict,
    }


def main():
    targets = build_targets(
        TARGETS,
        preferred_csvs=("stage3_ctoi_ready_tier_1.csv", "stage3_ctoi_ready.csv", "deep_vet_results.csv"),
    )
    summary = []
    for tgt in targets:
        res = run_ffi_check(tgt)
        if res:
            summary.append(res)
    if summary:
        df = pd.DataFrame(summary)
        df.to_csv("stage5_final_validation.csv", index=False)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
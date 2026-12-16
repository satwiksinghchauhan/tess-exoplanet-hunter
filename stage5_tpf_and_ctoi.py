import os
import io
import json
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from scipy.signal import medfilt

TARGETS = [
    {"tic_id": 247007337, "period_d": 7.787774, "t0_btjd": 1797.471498, "dur_hr": 1.98, "depth_ppm": 1596.9, "label": "Tier-1 Super-Earth (1.32 Re)"},
    {"tic_id": 54529963,  "period_d": 7.565080, "t0_btjd": 1792.835337, "dur_hr": 5.50, "depth_ppm": 11058.3, "label": "Secondary Sub-Saturn (6.32 Re)"},
    {"tic_id": 265386046, "period_d": 9.871764, "t0_btjd": 1793.067050, "dur_hr": 4.32, "depth_ppm": 4769.8, "label": "Crowded-Field Check (4.09 Re)"},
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
    ctoi_status = "None found"
    try:
        ctoi_url = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
        r = requests.get(ctoi_url, timeout=25)
        if r.status_code == 200 and "TIC ID" in r.text:
            cdf = pd.read_csv(io.StringIO(r.text))
            m = cdf[cdf["TIC ID"].astype(int) == int(tic_id)]
            if not m.empty:
                periods = [f"{p:.4f}d" for p in m["Period (days)"].dropna()]
                ctoi_status = f"EXISTING CTOI ({len(m)} entry: P={','.join(periods)})"
            else:
                ctoi_status = "CLEAR (No CTOI logged yet)"
    except Exception as e:
        ctoi_status = f"CTOI check skipped ({type(e).__name__})"

    dv_count = 0
    try:
        mast_url = "https://mast.stsci.edu/api/v0/invoke"
        req = {
            "service": "Mast.Caom.Filtered",
            "format": "json",
            "params": {
                "columns": "obs_id,dataproduct_type,obs_collection,project",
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
            dv_count = sum(1 for row in obs if "dvt" in str(row.get("obs_id", "")).lower() or "dv" in str(row.get("dataproduct_type", "")).lower())
    except Exception:
        pass

    return ctoi_status, dv_count


def find_tpf_uris(tic_id):
    mast_url = "https://mast.stsci.edu/api/v0/invoke"
    req = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": "obsid,obs_id,dataURL,t_exptime",
            "filters": [
                {"paramName": "target_name", "values": [str(tic_id)]},
                {"paramName": "obs_collection", "values": ["TESS"]},
                {"paramName": "dataproduct_type", "values": ["cube"]},
            ],
        },
        "pagesize": 50,
        "page": 1,
    }
    r = requests.post(mast_url, data={"request": json.dumps(req)}, timeout=30)
    r.raise_for_status()
    rows = r.json().get("data", [])
    tp_urls = [row["dataURL"] for row in rows if str(row.get("dataURL", "")).endswith("_tp.fits")]
    return sorted(set(tp_urls))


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


def run_tpf_check(target, out_dir="stage5_tpf_plots"):
    os.makedirs(out_dir, exist_ok=True)
    tic = target["tic_id"]
    period = target["period_d"]
    t0 = target["t0_btjd"]
    dur_d = target["dur_hr"] / 24.0

    ctoi_status, dv_count = check_ctoi_dv(tic)
    tp_uris = find_tpf_uris(tic)
    if not tp_uris:
        print(f"TIC {tic}: No 2-min TPF cubes found on MAST | {ctoi_status}")
        return None

    uri = tp_uris[0]
    dl_url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri={uri}"
    r = requests.get(dl_url, timeout=(15, 45))
    r.raise_for_status()

    with fits.open(io.BytesIO(r.content), memmap=False) as hdul:
        hdr0 = hdul[0].header
        ra0 = float(hdr0["RA_OBJ"])
        dec0 = float(hdr0["DEC_OBJ"])
        tmag0 = float(hdr0.get("TESSMAG", 12.0))

        data = hdul[1].data
        wcs = WCS(hdul[2].header)
        t = np.asarray(data["TIME"], dtype=float)
        flux_cube = np.asarray(data["FLUX"], dtype=float)
        q = np.asarray(data["QUALITY"], dtype=int)

        valid = np.isfinite(t) & (q == 0) & np.all(np.isfinite(flux_cube), axis=(1, 2))
        t, flux_cube = t[valid], flux_cube[valid]

    epoch = np.round((t - t0) / period).astype(int)
    dt = t - (t0 + epoch * period)
    in_tr = np.abs(dt) <= 0.4 * dur_d
    out_tr = (np.abs(dt) > 1.5 * dur_d) & (np.abs(dt) < 4.0 * dur_d)

    if np.sum(in_tr) < 3 or np.sum(out_tr) < 10:
        print(f"TIC {tic}: Insufficient in-transit cadences in sector TPF ({uri.split('/')[-1]})")
        return None

    mean_out = np.nanmedian(flux_cube[out_tr], axis=0)
    mean_in = np.nanmedian(flux_cube[in_tr], axis=0)
    diff_img = mean_out - mean_in

    tx, ty = wcs.world_to_pixel_values(ra0, dec0)
    cx_int, cy_int = int(round(float(tx))), int(round(float(ty)))
    ny, nx = diff_img.shape
    cx_int = np.clip(cx_int, 1, nx - 2)
    cy_int = np.clip(cy_int, 1, ny - 2)

    def aperture_depth(y_slice, x_slice):
        lc = np.sum(flux_cube[:, y_slice, x_slice], axis=(1, 2))
        lc_norm = lc / np.median(lc)
        dt_cad = np.median(np.diff(t))
        win = int(round(1.0 / max(dt_cad, 1e-4)))
        win = win + 1 if win % 2 == 0 else win
        win = max(11, min(win, len(lc_norm) - 1 if len(lc_norm) % 2 == 0 else len(lc_norm)))
        win = win - 1 if win % 2 == 0 else win
        lc_det = lc_norm / medfilt(lc_norm, kernel_size=win)
        base = np.median(lc_det[out_tr])
        return (base - np.mean(lc_det[in_tr])) * 1e6

    depth_1px = aperture_depth(slice(cy_int, cy_int + 1), slice(cx_int, cx_int + 1))
    depth_3x3 = aperture_depth(slice(cy_int - 1, cy_int + 2), slice(cx_int - 1, cx_int + 2))
    depth_ratio = depth_3x3 / depth_1px if depth_1px > 0 else np.nan

    peak_y, peak_x = np.unravel_index(np.argmax(diff_img), diff_img.shape)
    peak_offset_px = np.hypot(peak_x - tx, peak_y - ty)

    stars = nearby_stars(ra0, dec0, tmag0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle(
        f"Stage 5 TPF Check: TIC {tic} ({target['label']}) | {ctoi_status} | SPOC DV reports: {dv_count}",
        fontsize=11, fontweight="bold"
    )

    im0 = axes[0].imshow(mean_out, origin="lower", cmap="viridis")
    axes[0].scatter([tx], [ty], marker="*", s=180, color="red", edgecolors="white", label=f"TIC {tic}")
    axes[0].set_title("1. Out-of-Transit Flux (e-/s)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(diff_img, origin="lower", cmap="magma")
    axes[1].scatter([tx], [ty], marker="*", s=200, color="cyan", edgecolors="black", zorder=5, label="Target Star")
    axes[1].scatter([peak_x], [peak_y], marker="s", s=160, facecolors="none", edgecolors="lime", lw=2, label="Max Dip Pixel")
    if not stars.empty:
        others = stars[(stars["ID"].astype(int) != tic) & (stars["dtmag"] <= 5.5)]
        if not others.empty:
            sx, sy = wcs.world_to_pixel_values(others["ra"].astype(float), others["dec"].astype(float))
            in_stamp = (sx >= -0.5) & (sx <= nx - 0.5) & (sy >= -0.5) & (sy <= ny - 0.5)
            axes[1].scatter(sx[in_stamp], sy[in_stamp], s=55, color="yellow", edgecolors="black", label="Neighbors (ΔT≤5.5)")
    axes[1].set_title(f"2. Difference Image (Peak offset: {peak_offset_px:.2f} px)")
    axes[1].legend(fontsize=7.5, loc="upper right")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    axes[2].bar(["1x1 Core Pixel", "3x3 Pixel Box", "Catalog Depth"], [depth_1px, depth_3x3, target["depth_ppm"]], color=["steelblue", "darkorange", "seagreen"])
    axes[2].set_ylabel("Measured Transit Depth (ppm)")
    axes[2].set_title(f"3. Aperture Blend Check (3x3 / 1x1 = {depth_ratio:.2f})")
    axes[2].grid(axis="y", alpha=0.3)

    for ax in axes[:2]:
        ax.set_xlabel("TESS Column (px)")
        ax.set_ylabel("TESS Row (px)")

    plt.tight_layout()
    out_file = os.path.join(out_dir, f"Stage5_TPF_TIC_{tic}.png")
    plt.savefig(out_file, dpi=160)
    plt.close(fig)

    verdict = "ON-TARGET / VERIFIED" if (peak_offset_px <= 1.1 and 0.4 <= depth_ratio <= 1.45) else "OFF-TARGET / BLENDED"
    print(f"TIC {tic} | {ctoi_status} | SPOC_DV={dv_count} | 1px={depth_1px:.0f}ppm | 3x3={depth_3x3:.0f}ppm | PeakOff={peak_offset_px:.2f}px -> {verdict}")
    return {
        "tic_id": tic,
        "ctoi_status": ctoi_status,
        "spoc_dv_reports": dv_count,
        "depth_1px_ppm": round(depth_1px, 1),
        "depth_3x3_ppm": round(depth_3x3, 1),
        "ratio_3x3_to_1px": round(depth_ratio, 2),
        "peak_offset_px": round(peak_offset_px, 2),
        "stage5_verdict": verdict,
    }


def main():
    targets = build_targets(TARGETS)
    summary = []
    for tgt in targets:
        res = run_tpf_check(tgt)
        if res:
            summary.append(res)
    if summary:
        df = pd.DataFrame(summary)
        df.to_csv("stage5_final_validation.csv", index=False)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
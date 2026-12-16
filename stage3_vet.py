import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits
from scipy.signal import medfilt

BASE_DIR = Path(__file__).resolve().parent

TIER_2_TICS = [
    461579141, 202376043, 301741542, 184733245,
    184687644, 265386046, 218233676
]


def read_deep_tics(fallback_tics=TIER_2_TICS):
    csv_path = BASE_DIR / "deep_vet_results.csv"
    if csv_path.exists():
        try:
            ddf = pd.read_csv(csv_path)
            if not ddf.empty and "tic_id" in ddf.columns:
                if "verdict" in ddf.columns:
                    filtered = ddf[~ddf["verdict"].astype(str).str.contains("EB", case=False, na=False)]
                    use_df = filtered if not filtered.empty else ddf
                else:
                    use_df = ddf
                tics = pd.to_numeric(use_df["tic_id"], errors="coerce").dropna().astype(int).unique().tolist()
                if tics:
                    return tics
        except Exception as e:
            print(f"[WARN] Could not read deep_vet_results.csv ({e}); using fallback TIC list.")
    return list(fallback_tics)


def nearby_stars(tic_id, radius_deg=0.012):
    url = "https://mast.stsci.edu/api/v0/invoke"
    req_target = {
        "service": "Mast.Catalogs.Filtered.Tic",
        "format": "json",
        "params": {
            "columns": "ID,ra,dec,Tmag",
            "filters": [{"paramName": "ID", "values": [str(tic_id)]}],
        },
        "pagesize": 10,
        "page": 1,
    }
    r1 = requests.post(url, data={"request": json.dumps(req_target)}, timeout=30)
    r1.raise_for_status()
    t_rows = r1.json().get("data", [])
    if not t_rows:
        return None
    ra0, dec0, tmag0 = float(t_rows[0]["ra"]), float(t_rows[0]["dec"]), float(t_rows[0]["Tmag"])

    req_cone = {
        "service": "Mast.Catalogs.Tic.Cone",
        "format": "json",
        "params": {"ra": ra0, "dec": dec0, "radius": radius_deg},
        "pagesize": 100,
        "page": 1,
    }
    r2 = requests.post(url, data={"request": json.dumps(req_cone)}, timeout=30)
    r2.raise_for_status()
    neighbors = pd.DataFrame(r2.json().get("data", []))
    if neighbors.empty:
        return {"ra": ra0, "dec": dec0, "tmag": tmag0, "n_bright_neighbors": 0, "closest_neb_arcsec": np.nan, "closest_dtmag": np.nan}

    neighbors["ID"] = neighbors["ID"].astype(int)
    others = neighbors[neighbors["ID"] != int(tic_id)].copy()
    if others.empty:
        return {"ra": ra0, "dec": dec0, "tmag": tmag0, "n_bright_neighbors": 0, "closest_neb_arcsec": np.nan, "closest_dtmag": np.nan}

    dra = (others["ra"].astype(float) - ra0) * np.cos(np.deg2rad(dec0))
    ddec = others["dec"].astype(float) - dec0
    others["sep_arcsec"] = np.hypot(dra, ddec) * 3600.0
    others["dtmag"] = others["Tmag"].astype(float) - tmag0

    risky = others[(others["sep_arcsec"] <= 42.0) & (others["dtmag"] <= 5.0)].sort_values("sep_arcsec")
    if risky.empty:
        return {"ra": ra0, "dec": dec0, "tmag": tmag0, "n_bright_neighbors": 0, "closest_neb_arcsec": np.nan, "closest_dtmag": np.nan}

    top = risky.iloc[0]
    return {
        "ra": ra0,
        "dec": dec0,
        "tmag": tmag0,
        "n_bright_neighbors": int(len(risky)),
        "closest_neb_arcsec": round(float(top["sep_arcsec"]), 1),
        "closest_dtmag": round(float(top["dtmag"]), 2),
    }


def split_urls(raw):
    if isinstance(raw, (list, tuple, np.ndarray)):
        return [str(u).strip() for u in raw if u]
    s = str(raw).strip()
    if s.startswith("["):
        return [str(u).strip() for u in json.loads(s) if u]
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    return [u.strip().strip('"').strip("'") for u in s.split(",") if u.strip()]


def grab_lc(item):
    url = item if item.startswith("http") else f"https://mast.stsci.edu/api/v0.1/Download/file?uri={item}"
    try:
        r = requests.get(url, timeout=(10, 20))
        if r.status_code != 200:
            return None
        with fits.open(io.BytesIO(r.content), memmap=False) as hdul:
            data = hdul[1].data
            t = np.asarray(data["TIME"], dtype=float)
            f = np.asarray(data["PDCSAP_FLUX"], dtype=float)
            cx = np.asarray(data["MOM_CENTR1"], dtype=float)
            cy = np.asarray(data["MOM_CENTR2"], dtype=float)
            q = np.asarray(data["QUALITY"], dtype=int)
            mask = np.isfinite(t) & np.isfinite(f) & np.isfinite(cx) & np.isfinite(cy) & (q == 0)
            t, f, cx, cy = t[mask], f[mask], cx[mask], cy[mask]
            if len(t) < 200:
                return None
            f_norm = f / np.median(f)
            dt_days = np.median(np.diff(t))
            win = int(round(1.0 / max(dt_days, 1e-4)))
            win = win + 1 if win % 2 == 0 else win
            win = max(11, min(win, len(f_norm) - 1 if len(f_norm) % 2 == 0 else len(f_norm)))
            win = win - 1 if win % 2 == 0 else win
            trend = medfilt(f_norm, kernel_size=win)
            cx_det = cx - medfilt(cx, kernel_size=win)
            cy_det = cy - medfilt(cy, kernel_size=win)
            return t, f_norm / trend, cx_det, cy_det
    except Exception:
        return None


def centroid_and_t0(row):
    urls = split_urls(row["fits_urls"])
    parts = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(grab_lc, urls):
            if res is not None:
                parts.append(res)
    if not parts:
        return {"t0_btjd": np.nan, "centroid_shift_mpix": np.nan, "centroid_sigma": np.nan}

    t = np.concatenate([p[0] for p in parts])
    f = np.concatenate([p[1] for p in parts])
    cx = np.concatenate([p[2] for p in parts])
    cy = np.concatenate([p[3] for p in parts])
    order = np.argsort(t)
    t, f, cx, cy = t[order], f[order], cx[order], cy[order]

    period = float(row["period_days"])
    dur_days = float(row["duration_hours"]) / 24.0

    n_bins = int(np.clip(round(period / max(dur_days / 8.0, 1e-4)), 400, 4000))
    phase = (t - t[0]) % period
    bin_idx = (np.floor((phase / period) * n_bins).astype(int)) % n_bins
    dip = np.clip(1.0 - f, -0.05, 0.25)
    counts = np.bincount(bin_idx, minlength=n_bins).astype(float)
    dip_sum = np.bincount(bin_idx, weights=dip, minlength=n_bins)
    k = min(max(3, int(round((dur_days / period) * n_bins))), n_bins - 1)
    win_c = np.cumsum(np.concatenate([[0.0], counts, counts[:k]]))
    win_d = np.cumsum(np.concatenate([[0.0], dip_sum, dip_sum[:k]]))
    wc = win_c[k:k + n_bins] - win_c[:n_bins]
    wd = win_d[k:k + n_bins] - win_d[:n_bins]
    score = np.where(wc >= 5, wd / np.sqrt(np.maximum(wc, 1.0)), -np.inf)
    t0 = float(t[0] + (((int(np.argmax(score)) + 0.5 * k) % n_bins) / n_bins) * period)

    epoch = np.round((t - t0) / period).astype(int)
    dt = t - (t0 + epoch * period)
    in_tr = np.abs(dt) <= 0.4 * dur_days
    out_tr = (np.abs(dt) > 1.5 * dur_days) & (np.abs(dt) < 4.0 * dur_days)

    if np.sum(in_tr) < 5 or np.sum(out_tr) < 20:
        return {"t0_btjd": round(t0, 6), "centroid_shift_mpix": np.nan, "centroid_sigma": np.nan}

    dx = np.mean(cx[in_tr]) - np.mean(cx[out_tr])
    dy = np.mean(cy[in_tr]) - np.mean(cy[out_tr])
    shift_pix = np.hypot(dx, dy)

    err_x = np.hypot(np.std(cx[in_tr]) / np.sqrt(np.sum(in_tr)), np.std(cx[out_tr]) / np.sqrt(np.sum(out_tr)))
    err_y = np.hypot(np.std(cy[in_tr]) / np.sqrt(np.sum(in_tr)), np.std(cy[out_tr]) / np.sqrt(np.sum(out_tr)))
    comb_err = np.hypot(err_x, err_y)
    sigma = shift_pix / comb_err if comb_err > 0 else np.nan

    return {
        "t0_btjd": round(t0, 6),
        "centroid_shift_mpix": round(shift_pix * 1000.0, 2),
        "centroid_sigma": round(sigma, 2),
    }


def main():
    target_tics = read_deep_tics(TIER_2_TICS)
    from vet_candidates import fetch_candidates
    df = fetch_candidates()
    sub = df[df["tic_id"].isin(target_tics)].copy()
    deep_path = BASE_DIR / "deep_vet_results.csv"
    deep = pd.read_csv(deep_path).set_index("tic_id") if deep_path.exists() else pd.DataFrame()

    rows = []
    for _, row in sub.iterrows():
        tic = int(row["tic_id"])
        nb = nearby_stars(tic) or {}
        cen = centroid_and_t0(row)
        d_info = deep.loc[tic] if (not deep.empty and tic in deep.index) else {}

        c_sig = cen["centroid_sigma"]
        n_bright = nb.get("n_bright_neighbors", 0)
        if pd.notna(c_sig) and c_sig > 4.0:
            status = "CENTROID SHIFT (LIKELY NEB)"
        elif n_bright == 0 and (pd.isna(c_sig) or c_sig <= 3.0):
            status = "CLEAR / CTOI READY"
        else:
            status = "CROWDED FIELD / CHECK TPF"

        rows.append({
            "tic_id": tic,
            "RA": round(nb.get("ra", np.nan), 5),
            "Dec": round(nb.get("dec", np.nan), 5),
            "Tmag": round(nb.get("tmag", np.nan), 2),
            "period_d": round(float(row["period_days"]), 6),
            "t0_btjd": cen["t0_btjd"],
            "dur_hr": round(float(row["duration_hours"]), 2),
            "depth_ppm": round(float(row["depth_ppm"]), 1),
            "Rp_Re": d_info.get("Rp_Rearth", np.nan),
            "bright_nbrs": n_bright,
            "closest_arcsec": nb.get("closest_neb_arcsec", np.nan),
            "closest_dTmag": nb.get("closest_dtmag", np.nan),
            "cent_mpix": cen["centroid_shift_mpix"],
            "cent_sigma": c_sig,
            "stage3_status": status,
        })

    out = pd.DataFrame(rows).sort_values(["stage3_status", "Rp_Re"])
    out.to_csv(BASE_DIR / "stage3_ctoi_ready.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
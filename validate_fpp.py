import io
import json
import numpy as np
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits
from scipy.signal import medfilt
import lightkurve as lk
import triceratops.triceratops as tr

TIC_ID = 247007337
PERIOD_D = 7.787774
T0_BTJD = 1797.471498
DUR_HR = 1.98


def gaia_lookup(tic_id):
    url = "https://mast.stsci.edu/api/v0/invoke"
    req = {
        "service": "Mast.Catalogs.Filtered.Tic",
        "format": "json",
        "params": {
            "columns": "ID,GAIA,ra,dec,plx,e_plx,pmRA,pmDEC,Tmag,Teff,logg,rad,mass,d",
            "filters": [{"paramName": "ID", "values": [str(tic_id)]}],
        },
        "pagesize": 5,
        "page": 1,
    }
    r = requests.post(url, data={"request": json.dumps(req)}, timeout=30)
    r.raise_for_status()
    rows = r.json().get("data", [])
    if not rows:
        return {}
    info = rows[0]

    gaia_id = info.get("GAIA")
    if not gaia_id:
        return info

    try:
        esa_url = "https://gea.esac.esa.int/tap-server/tap/sync"
        adql = (
            f"SELECT source_id, ruwe, astrometric_excess_noise, astrometric_excess_noise_sig, "
            f"parallax, parallax_error, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag "
            f"FROM gaiadr3.gaia_source WHERE source_id = {gaia_id}"
        )
        resp = requests.post(
            esa_url,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
            timeout=15,
        )
        if resp.status_code == 200:
            tdata = resp.json().get("data", [])
            if tdata:
                info["DR3_RUWE"] = tdata[0][1]
                info["DR3_astrometric_excess_noise"] = tdata[0][2]
                info["DR3_excess_noise_sig"] = tdata[0][3]
                return info
    except Exception:
        pass

    try:
        tap_url = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
        adql = f'SELECT Source, RUWE, epsi, sepsi FROM "I/355/gaiadr3" WHERE Source = {gaia_id}'
        tr_resp = requests.post(
            tap_url,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
            timeout=10,
        )
        if tr_resp.status_code == 200:
            tdata = tr_resp.json().get("data", [])
            if tdata:
                info["DR3_RUWE"] = tdata[0][1]
                info["DR3_astrometric_excess_noise"] = tdata[0][2]
                info["DR3_excess_noise_sig"] = tdata[0][3]
    except Exception as e:
        info["DR3_RUWE_note"] = f"Mirror timeout ({type(e).__name__}) - continuing to TRICERATOPS"

    return info


def split_urls(raw):
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, (list, tuple, np.ndarray)):
        return [str(u).strip() for u in raw if u]
    s = str(raw).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            return [str(u).strip() for u in json.loads(s) if u]
        except Exception:
            pass
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    return [u.strip().strip('"').strip("'") for u in s.split(",") if u.strip()]


def load_clean_lightcurve(tic_id):
    from vet_candidates import fetch_candidates
    df = fetch_candidates()
    row = df[df["tic_id"] == tic_id].iloc[0]
    urls = split_urls(row["fits_urls"])

    def _one(item):
        u = item if item.startswith("http") else f"https://mast.stsci.edu/api/v0.1/Download/file?uri={item}"
        try:
            r = requests.get(u, timeout=(10, 25))
            if r.status_code != 200:
                return None
            with fits.open(io.BytesIO(r.content), memmap=False) as hdul:
                d = hdul[1].data
                sec = int(hdul[0].header.get("SECTOR", 0))
                t = np.asarray(d["TIME"], dtype=float)
                f = np.asarray(d["PDCSAP_FLUX"], dtype=float)
                fe = np.asarray(d["PDCSAP_FLUX_ERR"], dtype=float)
                q = np.asarray(d["QUALITY"], dtype=int)
                m = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe) & (q == 0)
                t, f, fe = t[m], f[m], fe[m]
                if len(t) < 100:
                    return None
                med = np.median(f)
                f_n, fe_n = f / med, fe / med
                dt_d = np.median(np.diff(t))
                win = int(round(1.0 / max(dt_d, 1e-4)))
                win = win + 1 if win % 2 == 0 else win
                win = max(11, min(win, len(f_n) - 1 if len(f_n) % 2 == 0 else len(f_n)))
                win = win - 1 if win % 2 == 0 else win
                trend = medfilt(f_n, kernel_size=win)
                return sec, t, f_n / trend, fe_n / trend
        except Exception:
            return None

    parts = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(_one, urls):
            if res is not None:
                parts.append(res)

    if not parts:
        raise RuntimeError(f"No valid FITS light curves downloaded from {len(urls)} URLs: {urls[:2]}")

    sectors = sorted(set(p[0] for p in parts if p[0] > 0))
    t = np.concatenate([p[1] for p in parts])
    f = np.concatenate([p[2] for p in parts])
    fe = np.concatenate([p[3] for p in parts])
    order = np.argsort(t)
    return sectors, t[order], f[order], fe[order]


def main():
    star_info = gaia_lookup(TIC_ID)
    for k, v in star_info.items():
        print(f"   {k}: {v}")

    sectors, t, f, fe = load_clean_lightcurve(TIC_ID)

    epoch = np.round((t - T0_BTJD) / PERIOD_D).astype(int)
    dt_days = t - (T0_BTJD + epoch * PERIOD_D)
    win_days = 3.0 * (DUR_HR / 24.0)
    m = np.abs(dt_days) <= win_days
    t_fold = dt_days[m]
    f_fold = f[m]
    flux_err = float(np.median(fe[m]))

    apertures = []
    valid_sectors = []
    for sec in sectors:
        search = lk.search_targetpixelfile(f"TIC {TIC_ID}", sector=sec, author="SPOC")
        if len(search) > 0:
            tpf = search[0].download()
            rows, cols = np.where(tpf.pipeline_mask)
            ap_coords = np.column_stack([tpf.column + cols, tpf.row + rows])
            apertures.append(ap_coords)
            valid_sectors.append(sec)

    target = tr.target(ID=TIC_ID, sectors=np.array(valid_sectors))
    target.calc_depths(tdepth=0.001589, all_ap_pixels=apertures)

    print("\n=== STARS IN/NEAR SPOC APERTURE ===")
    ap_cols = [c for c in target.stars.columns if c.startswith("in_ap") or "fluxratio" in c]
    cols_to_show = [c for c in ["ID", "Tmag", "sep (arcsec)"] + ap_cols if c in target.stars.columns]
    print(target.stars[cols_to_show].head(10).to_string(index=False))

    target.calc_probs(
        time=t_fold,
        flux_0=f_fold,
        flux_err_0=flux_err,
        P_orb=PERIOD_D,
        contrast_curve_file=None,
        parallel=True,
    )

    print("\n=== TRICERATOPS SCENARIO PROBABILITIES ===")
    print(target.probs.to_string(index=False))
    print(f"\nFPP  (False Positive Probability)        = {target.FPP:.5f}  (Threshold < 0.015)")
    print(f"NFPP (Nearby False Positive Probability) = {target.NFPP:.5f}  (Threshold < 0.001)")
    target.probs.to_csv("triceratops_probs_TIC247007337.csv", index=False)


if __name__ == "__main__":
    main()
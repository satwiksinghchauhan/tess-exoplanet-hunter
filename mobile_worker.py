import io, os, re, time
import numpy as np
import requests
import psycopg2
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from dotenv import load_dotenv

load_dotenv()
DB_URI = os.getenv("DB_URI")
if not DB_URI:
    raise RuntimeError("Missing DB_URI in .env file")

NAME = os.getenv("WORKER_NAME", "android-node")

# keep it light, its a phone
BATCH = 3
COOLDOWN = 5
MIN_SNR = 9.0


def new_session():
    s = requests.Session()
    r = Retry(total=3, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=r, pool_connections=2, pool_maxsize=2))
    s.headers.update({"User-Agent": "TESS-PlanetHunt-Mobile/%s" % NAME})
    return s


def db():
    return psycopg2.connect(DB_URI, connect_timeout=15)


def claim_batch():
    # single sector only, the pc takes the big ones
    conn = db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                WITH next_jobs AS (
                    SELECT tic_id FROM targets
                    WHERE (status = 'pending'
                       OR (status = 'processing' AND claimed_at < NOW() - INTERVAL '2 hours'))
                      AND sector_count = 1
                    ORDER BY sector_count ASC, tic_id ASC
                    LIMIT %s
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE targets t
                SET status = 'processing', claimed_by = %s, claimed_at = NOW()
                FROM next_jobs nj
                WHERE t.tic_id = nj.tic_id
                RETURNING t.tic_id, t.fits_urls;
            """, (BATCH, NAME))
            rows = cur.fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def save_result(tic, hit):
    conn = db()
    try:
        with conn.cursor() as cur:
            if hit:
                cur.execute("""
                    INSERT INTO candidates (tic_id, discovered_by, period_days, duration_hours, depth_ppm, snr, sectors_scanned)
                    VALUES (%s, %s, %s, %s, %s, %s, 1);
                """, (tic, NAME, hit["period_days"], hit["duration_hours"], hit["depth_ppm"], hit["snr"]))
            cur.execute("UPDATE targets SET status = 'done' WHERE tic_id = %s;", (tic,))
        conn.commit()
    finally:
        conn.close()


def mark_error(tic):
    conn = db()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE targets SET status = 'error' WHERE tic_id = %s;", (tic,))
        conn.commit()
    finally:
        conn.close()


def known_tics():
    # already has a TOI / planet
    known = set()
    for q in ("select tid from toi", "select tic_id from pscomppars"):
        r = requests.get("https://exoplanetarchive.ipac.caltech.edu/TAP/sync",
                         params={"query": q, "format": "csv"}, timeout=60)
        r.raise_for_status()
        for line in r.text.splitlines()[1:]:
            d = re.sub(r"\D", "", line)
            if d:
                known.add(int(d))
    return known


def roll_med(a, win):
    # numpy only, scipy is pain on termux
    padded = np.pad(a, win // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, win), axis=1)


def detrend(t, f, bin_days=10.0 / 1440.0, window=0.75):
    if len(t) < 50:
        return t, f

    idx = np.argsort(t)
    t, f = t[idx], f[idx]
    gaps = np.where(np.diff(t) > 0.5)[0] + 1
    ts, fs = [], []

    for tc, fc in zip(np.split(t, gaps), np.split(f, gaps)):
        if len(tc) < 20:
            continue
        b = np.floor((tc - tc[0]) / bin_days).astype(np.int64)
        _, inv, cnt = np.unique(b, return_inverse=True, return_counts=True)
        bt = np.bincount(inv, weights=tc) / cnt
        bf = np.bincount(inv, weights=fc) / cnt

        # 0.75 day window no matter the cadence
        step = np.median(np.diff(bt)) if len(bt) > 1 else bin_days
        win = max(11, int(round(window / step))) | 1

        if len(bf) > win:
            trend = roll_med(bf, win)
            good = trend > 0
            ts.append(bt[good])
            fs.append(bf[good] / trend[good])
        else:
            med = np.median(bf)
            if med > 0:
                ts.append(bt)
                fs.append(bf / med)

    if not ts:
        e = np.array([], dtype=np.float64)
        return e, e
    return np.concatenate(ts), np.concatenate(fs)


def scan(session, url, tic=""):
    print("[%s] Downloading TIC %s..." % (NAME, tic), flush=True)
    start = time.time()
    chunks = []
    with session.get(url, timeout=(10, 20), stream=True) as resp:
        resp.raise_for_status()
        for c in resp.iter_content(chunk_size=262144):
            if c:
                chunks.append(c)
            if time.time() - start > 45:   # give up, mobile data
                raise TimeoutError("TIC %s exceeded 45s download deadline" % tic)

    with fits.open(io.BytesIO(b"".join(chunks)), memmap=False) as hdul:
        data = hdul[1].data
        cols = data.columns.names
        if "PDCSAP_FLUX" in cols:
            col = "PDCSAP_FLUX"
        elif "KSPSAP_FLUX" in cols:
            col = "KSPSAP_FLUX"
        else:
            col = "SAP_FLUX"
        t = np.asarray(data["TIME"], dtype=np.float64)
        f = np.asarray(data[col], dtype=np.float64)
        ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
        if "QUALITY" in cols:
            ok &= np.asarray(data["QUALITY"]) == 0
        t, f = t[ok], f[ok]

    if len(t) < 150:
        return None

    f = f / np.median(f)
    keep = f < (1.0 + 4.5 * np.std(f))   # flares out
    t, f = detrend(t[keep], f[keep])
    if len(t) < 80:
        return None

    base = t[-1] - t[0]
    pmin = 0.5
    pmax = min(12.0, base / 2.2)
    if pmax <= 0.6:
        return None

    durs = np.geomspace(0.03, 0.18, 6)
    dlnp = 0.5 * durs[0] / base
    n = max(1500, int(np.ceil(np.log(pmax / pmin) / dlnp)))

    # needs real noise or snr is ~0
    noise = 1.4826 * np.median(np.abs(f - np.median(f))) + 1e-6
    bls = BoxLeastSquares(t, f, noise)
    pg = bls.power(np.geomspace(pmin, pmax, n), durs)
    P = float(pg.period[int(np.argmax(pg.power))])

    # zoom in
    half = 2.0 * dlnp
    fine = np.geomspace(max(pmin, P * np.exp(-half)), min(pmax, P * np.exp(half)), 150)
    pg2 = bls.power(fine, durs)
    k = int(np.argmax(pg2.power))
    P = float(pg2.period[k])
    dur = float(pg2.duration[k])
    t0 = float(pg2.transit_time[k])

    st = bls.compute_stats(P, dur, t0)
    depth = float(st["depth"][0])
    err = float(st["depth"][1]) if st["depth"][1] > 0 else 1e-6
    snr = depth / err

    if snr < MIN_SNR or depth <= 0.0002 or depth > 0.035:
        return None

    # odd/even mismatch -> binary
    odd, even = float(st["depth_odd"][0]), float(st["depth_even"][0])
    if odd > 0 and even > 0 and max(odd, even) / min(odd, even) > 1.6:
        return None

    sec = bls.compute_stats(P, dur, t0 + 0.5 * P)
    if float(sec["depth"][0]) > 0.4 * depth:
        return None

    # way too long for a transit
    if dur * 24.0 > 17.0 * (P / 365.0) ** (1.0 / 3.0):
        return None
    ph = ((t - t0 + 0.5 * P) % P) / P - 0.5
    inside = np.abs(ph * P) < 0.5 * dur
    # need 3 transits at least
    if len(np.unique(np.round((t[inside] - t0) / P))) < 3:
        return None
    oot = np.abs(ph * P) > 1.5 * dur
    bins = np.floor((ph[oot] + 0.5) * 24).astype(int)
    meds = [np.median(f[oot][bins == b]) for b in np.unique(bins) if np.sum(bins == b) >= 5]
    if len(meds) >= 8 and np.std(meds) > 0.2 * depth:
        return None

    return {"period_days": round(P, 6), "duration_hours": round(dur * 24.0, 3),
            "depth_ppm": round(depth * 1e6, 1), "snr": round(float(snr), 2)}


def heartbeat():
    try:
        with psycopg2.connect(DB_URI, connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO workers (worker_name, last_seen) VALUES (%s, NOW()) "
                    "ON CONFLICT (worker_name) DO UPDATE SET last_seen = NOW();",
                    (NAME,))
    except Exception:
        pass   # whatever


def main():
    print("[%s] Starting mobile exoplanet worker (%ds cooldown)..." % (NAME, COOLDOWN))
    session = new_session()
    known = known_tics()
    while True:
        try:
            heartbeat()
            batch = claim_batch()
            if not batch:
                print("[%s] No pending stars right now. Sleeping 30s..." % NAME)
                time.sleep(30)
                continue

            for tic, fits_urls in batch:
                url = fits_urls.split(",")[0].strip()
                if tic in known:
                    save_result(tic, None)
                    continue
                start = time.time()
                try:
                    hit = scan(session, url, tic)
                    save_result(tic, hit)
                    if hit:
                        print("*** HIT *** TIC %s | P=%sd | SNR=%s" % (tic, hit["period_days"], hit["snr"]))
                    print("[%s] Done TIC %s in %.1fs" % (NAME, tic, time.time() - start))
                except Exception as e:
                    try:
                        mark_error(tic)
                    except Exception:
                        pass
                    print("[%s] Skipped TIC %s: %s" % (NAME, tic, e))

            time.sleep(COOLDOWN)
        except Exception as e:
            print("[%s] Connection pause: %s. Retrying in 20s..." % (NAME, e))
            session = new_session()
            time.sleep(20)


if __name__ == "__main__":
    main()
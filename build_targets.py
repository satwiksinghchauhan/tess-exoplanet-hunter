import os, io, csv
import pandas as pd
import psycopg2
from astroquery.utils.tap.core import TapPlus
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
DB_URI = os.getenv("DB_URI")
if not DB_URI: raise RuntimeError("no DB_URI in .env")

# config
N = 100000
BS = 250
MAST = "https://mast.stsci.edu/vo-tap/api/v0.1/"


# m dwarfs only
def getstars(n=N):
    print("querying TIC...")
    q = """SELECT TOP %d ID, Tmag FROM dbo.catalogRecord
        WHERE Tmag BETWEEN 11.5 AND 15.5 AND Teff BETWEEN 2500 AND 4200
        AND rad BETWEEN 0.1 AND 0.65 AND contratio BETWEEN 0.0 AND 0.2
        AND objType = 'STAR'""" % n
    df = TapPlus(url=MAST + "tic").launch_job(q).get_results().to_pandas()
    # caps vary sometimes
    df.columns = [c.lower() for c in df.columns]
    df = df[["id", "tmag"]].dropna().drop_duplicates(subset=["id"])
    df["id"] = df["id"].astype("int64")
    print("got", len(df))
    return df


def geturls(df):
    tap = TapPlus(url=MAST + "caom")
    ids = df["id"].tolist()
    mags = dict(zip(df["id"], df["tmag"]))
    urls = {}

    # chunks, too big for one query
    for i in tqdm(range(0, len(ids), BS)):
        s = ",".join("'%s'" % x for x in ids[i:i+BS])
        q = """SELECT target_name, access_url FROM ivoa.obscore
            WHERE obs_collection = 'TESS' AND dataproduct_type = 'timeseries'
            AND target_name IN (%s)
            AND (access_url LIKE '%%-s_lc.fits' OR access_url LIKE '%%_llc.fits' OR access_url LIKE '%%-lc.fits')
            AND access_url NOT LIKE '%%_fast-lc.fits'""" % s
        # no fast lc
        try:
            res = tap.launch_job(q).get_results().to_pandas()
            if res.empty: continue
            res.columns = [c.lower() for c in res.columns]
            for _, r in res.iterrows():
                t = str(r["target_name"]).strip()
                u = str(r["access_url"]).strip()
                if t.isdigit() and u.startswith("http"):
                    urls.setdefault(int(t), []).append(u)
        except Exception as e:
            # only shows first one lol
            if i == 0: print("batch 0 error:", e)

    # dedupe + join
    out = []
    for t in urls:
        u = sorted(set(urls[t]))
        out.append({"tic_id": t, "sector_count": len(u), "tmag": mags.get(t, 13.5), "fits_urls": ",".join(u)})

    print("urls for", len(out), "stars")
    return pd.DataFrame(out)


def upload(df):
    if df.empty:
        print("nothing to upload")
        return

    # copy is way faster than inserts
    buf = io.StringIO()
    df[["tic_id", "sector_count", "tmag", "fits_urls"]].to_csv(buf, index=False, header=False, quoting=csv.QUOTE_MINIMAL)
    buf.seek(0)

    conn = psycopg2.connect(DB_URI)
    cur = conn.cursor()
    cur.execute("CREATE TEMP TABLE tmp (tic_id BIGINT, sector_count INT, tmag REAL, fits_urls TEXT) ON COMMIT DROP")
    cur.copy_expert("COPY tmp FROM STDIN WITH (FORMAT CSV)", buf)
    # skip ones already there
    cur.execute("""INSERT INTO targets (tic_id, sector_count, tmag, fits_urls)
        SELECT tic_id, sector_count, tmag, fits_urls FROM tmp
        ON CONFLICT (tic_id) DO NOTHING""")
    conn.commit()
    cur.close()
    conn.close()
    print("done")


if __name__ == "__main__":
    df = geturls(getstars())
    # backup first!!
    df.to_csv("tess_targets_backup.csv", index=False)
    upload(df)
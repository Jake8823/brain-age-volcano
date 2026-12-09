"""Build per-age differential-expression data for GTEx v8 brain regions.

For every brain region and every age bracket (20-29 ... 70-79) we fit, gene by gene,
    log2(normalised counts + 1) ~ in_bracket + sex + RIN + ischaemic time + Hardy scale
and report the in_bracket coefficient (log2 fold change vs all other ages),
its two-sided p-value and the Benjamini-Hochberg FDR.

Usage: python build_data.py <download_dir> <out_dir>
"""
import gzip, io, json, os, sys, urllib.request

import numpy as np
import pandas as pd
from scipy import stats

BUCKET = "https://storage.googleapis.com/adult-gtex"
COUNTS = "bulk-gex/v8/rna-seq/counts-by-tissue/gene_reads_2017-06-05_v8_{}.gct.gz"
META_PREFIX = "annotations/v8/metadata-files/"
AGES = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79"]
BASELINE = ["20-29", "30-39"]          # fixed young reference group
TARGETS = ["40-49", "50-59", "60-69", "70-79"]
REGIONS = {
    "brain_frontal_cortex_ba9": "Frontal Cortex (BA9)",
    "brain_cortex": "Cortex",
    "brain_anterior_cingulate_cortex_ba24": "Anterior Cingulate Cortex (BA24)",
    "brain_hippocampus": "Hippocampus",
    "brain_amygdala": "Amygdala",
    "brain_hypothalamus": "Hypothalamus",
    "brain_caudate_basal_ganglia": "Caudate (basal ganglia)",
    "brain_putamen_basal_ganglia": "Putamen (basal ganglia)",
    "brain_nucleus_accumbens_basal_ganglia": "Nucleus Accumbens (basal ganglia)",
    "brain_substantia_nigra": "Substantia Nigra",
    "brain_cerebellum": "Cerebellum",
    "brain_cerebellar_hemisphere": "Cerebellar Hemisphere",
    "brain_spinal_cord_cervical_c-1": "Spinal Cord (cervical C-1)",
}
MIN_GROUP = 3


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    print("downloading", url, flush=True)
    with urllib.request.urlopen(url, timeout=600) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def find_meta(dl):
    url = f"https://storage.googleapis.com/storage/v1/b/adult-gtex/o?prefix={META_PREFIX}&fields=items(name)"
    names = [i["name"] for i in json.load(urllib.request.urlopen(url, timeout=120))["items"]]
    subj = next(n for n in names if "SubjectPhenotypesDS" in n and n.endswith(".txt"))
    samp = next(n for n in names if "SampleAttributesDS" in n and n.endswith(".txt"))
    return (fetch(f"{BUCKET}/{subj}", os.path.join(dl, "subjects.txt")),
            fetch(f"{BUCKET}/{samp}", os.path.join(dl, "samples.txt")))


def read_gct(path):
    with gzip.open(path, "rt") as f:
        f.readline(); f.readline()
        df = pd.read_csv(f, sep="\t")
    df = df.drop(columns=[c for c in df.columns if c.lower() == "id"])
    df = df.set_index("Name")
    desc = df.pop("Description")
    return df, desc


def bh(p):
    p = np.asarray(p)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.minimum(ranked, 1)
    out[ok] = res
    return out


def zscore(x):
    x = np.asarray(x, float)
    m = np.nanmean(x)
    x = np.where(np.isnan(x), m, x)
    s = x.std()
    return (x - m) / s if s > 0 else x * 0


def prepare(counts, desc, subjects, samples):
    cols = [c for c in counts.columns if c.startswith("GTEX-")]
    counts = counts[cols]
    subj_id = pd.Series(["-".join(c.split("-")[:2]) for c in cols], index=cols)
    # one sample per donor
    keep = ~subj_id.duplicated()
    cols = list(subj_id.index[keep.values])
    counts = counts[cols]
    sid = subj_id[cols]
    meta = pd.DataFrame({"SUBJID": sid.values}, index=cols)
    meta = meta.join(subjects.set_index("SUBJID"), on="SUBJID")
    meta = meta.join(samples.set_index("SAMPID")[["SMRIN", "SMTSISCH"]], how="left")
    meta = meta[meta["AGE"].isin(AGES)]
    counts = counts[meta.index]

    X = counts.values.astype(float)
    lib = X.sum(0)
    cpm = X / lib * 1e6
    expressed = (cpm >= 1).mean(1) >= 0.2
    X = X[expressed]
    genes = counts.index[expressed]
    sym = desc.loc[genes].values

    # DESeq-style median-of-ratios size factors
    with np.errstate(divide="ignore"):
        logX = np.log(X)
    with np.errstate(invalid="ignore"):
        geo = logX.mean(1)
    fin = np.isfinite(geo)
    sf = np.exp(np.median((logX[fin] - geo[fin, None]), axis=0))
    Y = np.log2(X / sf + 1).T.astype(np.float32)  # samples x genes
    return Y, list(genes), list(sym), meta


def analyse(counts, desc, subjects, samples):
    Y, genes, sym, meta = prepare(counts, desc, subjects, samples)
    meta = meta.copy()
    meta["rin_z"] = zscore(meta["SMRIN"].values)
    meta["isch_z"] = zscore(meta["SMTSISCH"].values)
    return fit(Y, genes, sym, meta)


def fit(Y, genes, sym, meta):
    Y = np.asarray(Y, dtype=np.float64)
    n = Y.shape[0]
    sex = (meta["SEX"].values == 2).astype(float)
    rin = meta["rin_z"].values
    isch = meta["isch_z"].values
    hardy = meta["DTHHRDY"].fillna(-1).astype(int).astype(str)
    hd = pd.get_dummies(hardy, drop_first=True).values.astype(float)
    cov = np.column_stack([np.ones(n), sex, rin, isch, hd])

    age = meta["AGE"].values
    base = np.isin(age, BASELINE)
    res = {"fc": [], "p": [], "q": [], "n": []}
    for a in TARGETS:
        tgt = age == a
        res["n"].append(int(tgt.sum()))
        if tgt.sum() < MIN_GROUP or base.sum() < MIN_GROUP:
            res["fc"].append(None); res["p"].append(None); res["q"].append(None)
            continue
        keep = base | tgt
        g = tgt[keep].astype(float)
        C = cov[keep]
        D = np.column_stack([C[:, :1], g, C[:, 1:]])
        # drop constant / rank-deficient covariate columns (never the intercept or group)
        _, r_ = np.linalg.qr(D)
        ok = np.abs(np.diag(r_)) > 1e-8
        ok[:2] = True
        D = D[:, ok]
        Yk = Y[keep]
        XtX_inv = np.linalg.pinv(D.T @ D)
        B = XtX_inv @ D.T @ Yk
        resid = Yk - D @ B
        dof = D.shape[0] - D.shape[1]
        s2 = (resid ** 2).sum(0) / dof
        se = np.sqrt(s2 * XtX_inv[1, 1])
        t = B[1] / se
        p = 2 * stats.t.sf(np.abs(t), dof)
        res["fc"].append(B[1]); res["p"].append(p); res["q"].append(bh(p))

    means = np.vstack([Y[age == a].mean(0) if (age == a).sum() else np.full(Y.shape[1], np.nan) for a in AGES]).T

    def enc(arr, nd):
        if arr is None:
            return None
        return [None if not np.isfinite(v) else round(float(v), nd) for v in arr]

    def nlog(arr):
        if arr is None:
            return None
        return enc(-np.log10(np.maximum(arr, 1e-300)), 3)

    return {
        "ages": TARGETS,
        "baseline": "20-39",
        "n": res["n"],
        "n_base": int(base.sum()),
        "ages_all": AGES,
        "n_all": [int((age == a).sum()) for a in AGES],
        "n_total": int(n),
        "genes": [str(s) for s in sym],
        "ids": [g.split(".")[0] for g in genes],
        "fc": [enc(f, 3) for f in res["fc"]],
        "nlp": [nlog(p) for p in res["p"]],
        "nlq": [nlog(q) for q in res["q"]],
        "mean": [[None if not np.isfinite(v) else round(float(v), 2) for v in row] for row in means],
    }


ALL_KEY = "all_brain"
ALL_LABEL = "All brain regions (pooled per donor)"


def write(out, key, label, data, index, first=False):
    data["region"] = label
    with open(os.path.join(out, "data", key + ".json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))
    entry = {"key": key, "label": label, "n": data["n"], "n_total": data["n_total"], "n_genes": len(data["genes"])}
    if first:
        index.insert(0, entry)
    else:
        index.append(entry)
    print("done", key, data["n_total"], "donors", len(data["genes"]), "genes", data["n"], flush=True)


def pooled(pool):
    """Average each donor's region-centred expression over all brain regions they gave.

    Genes must be expressed in at least half of the regions; a donor's value is the mean
    over the regions where that gene was tested. One value per donor, so donors are independent.
    """
    from collections import Counter
    counts = Counter(g for yc, _, _ in pool for g in yc.columns)
    genes = sorted(g for g, c in counts.items() if c >= len(pool) / 2)
    sym = {}
    for _, _, m in pool:
        sym.update(m)
    total = None
    nobs = None
    for yc, _, _ in pool:
        part = yc.reindex(columns=genes)
        s_ = part.groupby(level=0).sum(min_count=1)
        c_ = part.notna().groupby(level=0).sum()
        total = s_ if total is None else total.add(s_, fill_value=0)
        nobs = c_ if nobs is None else nobs.add(c_, fill_value=0)
    mean = (total / nobs.replace(0, np.nan)).astype(np.float32)
    meta = pd.concat([m for _, m, _ in pool])
    donor = meta.groupby("SUBJID").agg({"SEX": "first", "AGE": "first", "DTHHRDY": "first", "rin_z": "mean", "isch_z": "mean"})
    donor = donor.loc[mean.index]
    # genes missing for a donor (region not sampled) -> donor's overall gene mean is unknown; fill with 0 (= region average)
    Y = mean.fillna(0).values
    return fit(Y, genes, [sym[g] for g in genes], donor.reset_index())


def main():
    dl, out = sys.argv[1], sys.argv[2]
    os.makedirs(dl, exist_ok=True)
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    subj_path, samp_path = find_meta(dl)
    subjects = pd.read_csv(subj_path, sep="\t")
    samples = pd.read_csv(samp_path, sep="\t", usecols=["SAMPID", "SMRIN", "SMTSISCH"], low_memory=False)
    index = []
    pool = []
    for key, label in REGIONS.items():
        try:
            path = fetch(f"{BUCKET}/{COUNTS.format(key)}", os.path.join(dl, key + ".gct.gz"))
            counts, desc = read_gct(path)
            Y, genes, sym, meta = prepare(counts, desc, subjects, samples)
            meta = meta.copy()
            meta["rin_z"] = zscore(meta["SMRIN"].values)
            meta["isch_z"] = zscore(meta["SMTSISCH"].values)
            data = fit(Y, genes, sym, meta)
            # keep region-centred expression for the pooled all-brain analysis
            yc = pd.DataFrame(Y - Y.mean(0), index=meta["SUBJID"].values, columns=genes)
            pool.append((yc, meta[["SUBJID", "SEX", "AGE", "DTHHRDY", "rin_z", "isch_z"]].copy(), dict(zip(genes, sym))))
            del counts, Y
        except Exception as e:  # keep going with the other regions
            print("FAILED", key, repr(e), flush=True)
            continue
        write(out, key, label, data, index)
    if len(pool) > 1:
        try:
            data = pooled(pool)
            write(out, ALL_KEY, ALL_LABEL, data, index, first=True)
        except Exception as e:
            print("FAILED pooled", repr(e), flush=True)
    if not index:
        sys.exit("no regions built")
    with open(os.path.join(out, "data", "index.json"), "w") as f:
        json.dump({"source": "GTEx Analysis v8 (gene read counts, adult-gtex public bucket)", "regions": index}, f)


if __name__ == "__main__":
    main()

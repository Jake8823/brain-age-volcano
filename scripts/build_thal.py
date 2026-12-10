"""Build data for the thalassaemia mutation viewer.

- ClinVar (NCBI E-utilities): every variant record for HBB, HBA2 and HBA1.
- PDB 2HHB (human deoxyhaemoglobin, 1.74 Å): structure for the 3D view, plus per-residue
  context computed here: helix position, haem contact, α1β1 / α1β2 interface, solvent exposure.

Writes <out>/data/variants.json, <out>/data/structure.json and <out>/data/2HHB.pdb.
Usage: python build_thal.py <out_dir>
"""
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
from scipy.spatial import cKDTree

UA = {"User-Agent": "jakede.net thalassaemia viewer (github.com/Jake8823/brain-age-volcano)"}
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

GENES = {
    # chain: PDB chain used for residue context; partner chains for interface naming
    "HBB": {"protein": "β-globin", "disease": "β-thalassaemia", "chain": "B", "utr5": 50, "cds": 444,
            "nm": "NM_000518"},
    "HBA2": {"protein": "α-globin (α2 gene)", "disease": "α-thalassaemia", "chain": "A", "utr5": 37, "cds": 429,
             "nm": "NM_000517"},
    "HBA1": {"protein": "α-globin (α1 gene)", "disease": "α-thalassaemia", "chain": "A", "utr5": 37, "cds": 429,
             "nm": "NM_000558"},
}

# Well-known variants (HGVS c. on the RefSeq transcript) with their traditional names and notes.
FAMOUS = {
    "HBB": {
        "c.20A>T": ("HbS (β6 Glu→Val)", "The sickle-cell mutation. A surface valine makes deoxy-haemoglobin polymerise into fibres. Not a thalassaemia allele itself, but HbS/β-thalassaemia is a common form of sickle cell disease."),
        "c.19G>A": ("HbC (β6 Glu→Lys)", "Makes red cells dehydrate and form crystals; HbC/β-thalassaemia causes a mild to moderate anaemia."),
        "c.79G>A": ("HbE (β26 Glu→Lys)", "Very common in South-East Asia. As well as changing the amino acid, it activates a cryptic splice site in exon 1, so less normal mRNA is made: it behaves like a mild β+ allele. HbE/β-thalassaemia is a major cause of severe thalassaemia in Asia."),
        "c.118C>T": ("Codon 39 C>T (CD39)", "Turns glutamine codon CAG into the stop codon TAG. The premature stop in exon 2 triggers nonsense-mediated decay, so no β-globin is made (β0). Common around the Mediterranean, especially Sardinia."),
        "c.92+1G>A": ("IVS-I-1 G>A", "Destroys the GT at the start of intron 1, abolishing normal splicing (β0). Common in the Mediterranean and Middle East."),
        "c.92+5G>C": ("IVS-I-5 G>C", "Weakens the intron 1 donor splice site; a little normal mRNA is still made (severe β+). One of the commonest alleles in South Asia."),
        "c.92+6T>C": ("IVS-I-6 T>C", "Mildly weakens the intron 1 donor site (mild β+). Common in the Mediterranean."),
        "c.93-21G>A": ("IVS-I-110 G>A", "Creates a new acceptor splice site 19 bases before the normal one, so about 90% of mRNA keeps intron sequence and is useless (severe β+). The commonest β-thalassaemia allele in the Eastern Mediterranean."),
        "c.316-197C>T": ("IVS-II-654 C>T", "Creates a cryptic donor site deep in intron 2, inserting extra sequence into most transcripts (β0/severe β+). Common in southern China and South-East Asia."),
        "c.316-106C>G": ("IVS-II-745 C>G", "Creates a cryptic splice site in intron 2 (β+). Found in the Mediterranean."),
        "c.-78A>G": ("−28 A>G (TATA box)", "Changes the TATA box where the transcription machinery assembles, reducing transcription (β+). Common in southern China."),
        "c.-138C>A": ("−88 C>A (CACCC box)", "Weakens the proximal CACCC box, a promoter element bound by the red-cell transcription factor KLF1, so transcription is reduced (mild β+)."),
        "c.-137C>G": ("−87 C>G", "Promoter mutation in the CACCC box (mild β+). Mediterranean."),
        "c.126_129del": ("Codons 41/42 −TTCT", "Deleting four bases shifts the reading frame, creating a premature stop (β0). One of the commonest alleles in China, Taiwan and South-East Asia."),
        "c.27dup": ("Codons 8/9 +G", "Inserting one G shifts the reading frame (β0). Common in South Asia."),
        "c.17_18del": ("Codon 5 −CT", "Two-base deletion causing a frameshift (β0). Mediterranean."),
        "c.52A>T": ("Codon 17 A>T", "Turns lysine codon AAG into stop TAG (β0). Common in China and South-East Asia."),
        "c.2T>C": ("Initiation codon ATG>ACG", "Destroys the start codon so translation can't begin (β0)."),
        "c.*110T>C": ("PolyA AATAAA>AACAAA", "Damages the polyadenylation signal, so the mRNA's 3′ end is processed poorly (β+)."),
        "c.25_26del": ("Codon 8 −AA", "Frameshift (β0). Mediterranean and Middle East."),
        "c.47G>A": ("Codon 15 TGG>TAG", "Nonsense mutation (β0). South Asia."),
    },
    "HBA2": {
        "c.427T>C": ("Hb Constant Spring", "Changes the stop codon TAA to CAA (glutamine), so the ribosome reads on into the 3′UTR and adds 31 extra amino acids. The mRNA is unstable and little chain is made, so it acts like a non-deletion α-thalassaemia allele. Common in South-East Asia."),
        "c.427T>A": ("Hb Icaria", "Stop codon TAA becomes AAA (lysine): another elongated α-chain variant behaving like α-thalassaemia."),
        "c.377T>C": ("Hb Quong Sze (α125 Leu→Pro)", "A proline in the H helix breaks the helix, making a very unstable α-chain (α+ thalassaemia)."),
    },
    "HBA1": {},
}

# residue notes in traditional (mature protein) numbering
SPECIAL = {
    "B": {
        1: "N-terminal valine: binds 2,3-BPG in the central cavity and helps carry CO2 as carbamate.",
        2: "Lines the 2,3-BPG binding pocket in the central cavity.",
        6: "The site of the HbS and HbC mutations, on the molecule's surface.",
        63: "The distal histidine (E7): it hydrogen-bonds to bound O2 and helps stop the iron being oxidised.",
        67: "Valine E11 sits over the haem pocket and controls how easily O2 gets in.",
        82: "Lysine that binds 2,3-BPG in the central cavity.",
        92: "The proximal histidine (F8): its side chain bonds directly to the haem iron.",
        143: "Histidine that lines the 2,3-BPG binding pocket.",
        146: "C-terminal histidine: in the deoxy state it forms a salt bridge with Asp94. It is a major contributor to the Bohr effect.",
    },
    "A": {
        1: "N-terminal valine: contributes to the Bohr effect and binds CO2.",
        58: "The distal histidine (E7): it hydrogen-bonds to bound O2.",
        87: "The proximal histidine (F8): its side chain bonds directly to the haem iron.",
        141: "C-terminal arginine: forms salt bridges that stabilise the deoxy (T) state.",
    },
}

MAXASA = {"ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167, "GLN": 225, "GLU": 223, "GLY": 104, "HIS": 224,
          "ILE": 197, "LEU": 201, "LYS": 236, "MET": 224, "PHE": 240, "PRO": 159, "SER": 155, "THR": 172, "TRP": 285,
          "TYR": 263, "VAL": 174}
RADII = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8, "FE": 1.4}


def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(3 + 4 * i)


# ----------------------------------------------------------------- ClinVar
def cls_code(desc):
    d = (desc or "").lower()
    if d.startswith("pathogenic/likely pathogenic") or d == "pathogenic" or d.startswith("pathogenic;") or d.startswith("pathogenic,"):
        return "P"
    if d.startswith("likely pathogenic"):
        return "LP"
    if "conflicting" in d:
        return "C"
    if d.startswith("uncertain"):
        return "VUS"
    if "benign" in d:
        return "B"
    return "O"


def stars(review):
    r = (review or "").lower()
    if "practice guideline" in r:
        return 4
    if "expert panel" in r:
        return 3
    if "multiple submitters, no conflicts" in r:
        return 2
    if "criteria provided" in r:
        return 1
    return 0


POS = re.compile(r"c\.([-*]?)(\d+)([+-]\d+)?")


def categorise(c, p, utr5, cds):
    """Return (category, base, offset, region) from HGVS c. and p. strings."""
    m = POS.match(c)
    if not m:
        return "other", None, 0, None
    sign, num, off = m.group(1), int(m.group(2)), int(m.group(3) or 0)
    base = -num if sign == "-" else (cds + num if sign == "*" else num)
    region = "utr3" if sign == "*" else ("upstream" if sign == "-" else "cds")
    span = re.match(r"c\.([-*]?\d+)[+-]?\d*_([-*]?\d+)", c)
    if span:
        a, b = span.group(1), span.group(2)
        try:
            if a.startswith("-") and b.startswith("*") or (abs(int(b.lstrip("*-"))) - abs(int(a.lstrip("*-"))) > 60):
                return "large", base, off, region
        except ValueError:
            pass
    p = p or ""
    if "fs" in p:
        return "frameshift", base, off, region
    if p.startswith("p.Ter") or p.startswith("p.*"):
        return ("stoploss" if ("ext" in p or "=" not in p) else "synonymous"), base, off, region
    if p.startswith("p.Met1") and p != "p.Met1=":
        return "startloss", base, off, region
    if re.search(r"(Ter|\*)$", p) or "Ter" in p:
        return "nonsense", base, off, region
    if p.endswith("="):
        return "synonymous", base, off, region
    if re.fullmatch(r"p\.[A-Z][a-z]{2}\d+[A-Z][a-z]{2}", p):
        return "missense", base, off, region
    if p and re.search(r"(del|ins|dup)", p):
        return "inframe", base, off, region
    # no protein consequence parsed
    if off:
        a = abs(off)
        if a <= 2:
            return "splice", base, off, region
        if a <= 10:
            return "spliceregion", base, off, region
        return "intronic", base, off, region
    if sign == "-":
        return ("promoter" if num > utr5 else "utr5"), base, off, region
    if sign == "*":
        return "utr3", base, off, region
    if 1 <= num <= 3:
        return "startloss", base, off, region
    if num > cds - 3:
        return "stoploss", base, off, region
    return "other", base, off, region


AA3 = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|Ter|\*|=|fs|del|dup|ins)?")


def fetch_gene(gene, meta):
    q = urllib.parse.urlencode({"db": "clinvar", "term": f"{gene}[gene]", "retmode": "json", "retmax": 10000, "usehistory": "y"})
    s = json.loads(get(EUTILS + "esearch.fcgi?" + q))["esearchresult"]
    total = int(s["count"])
    webenv, qk = s["webenv"], s["querykey"]
    out, large_other = [], 0
    pat = re.compile(r"\((%s)\):(c\.[^ ]+)(?: \((p\.[^)]+)\))?" % gene)
    for start in range(0, total, 400):
        q = urllib.parse.urlencode({"db": "clinvar", "retmode": "json", "query_key": qk, "WebEnv": webenv, "retstart": start, "retmax": 400})
        res = json.loads(get(EUTILS + "esummary.fcgi?" + q))["result"]
        for uid in res.get("uids", []):
            r = res[uid]
            title = r.get("title", "")
            m = pat.search(title)
            if not m or meta["nm"] not in title:
                large_other += 1
                continue
            c, p = m.group(2), m.group(3) or ""
            g = r.get("germline_classification") or r.get("clinical_significance") or {}
            cat, base, off, region = categorise(c, p, meta["utr5"], meta["cds"])
            aliases = []
            for vs in r.get("variation_set", []):
                for a in vs.get("aliases", []) or []:
                    if a and a not in aliases and len(a) < 60:
                        aliases.append(a)
            traits = []
            for t in g.get("trait_set", []) or []:
                n = t.get("trait_name")
                if n and n not in traits and n.lower() not in ("not provided", "not specified"):
                    traits.append(n)
            hg = AA3.match(p) if p else None
            v = {
                "id": int(uid), "c": c, "p": p, "cat": cat, "cls": cls_code(g.get("description")),
                "desc": g.get("description", ""), "st": stars(g.get("review_status")), "tr": traits[:6],
                "al": aliases[:5], "b": base, "o": off,
            }
            if hg and cat in ("missense", "nonsense", "synonymous", "inframe", "frameshift", "startloss"):
                v["aa"] = int(hg.group(2)) - 1          # traditional numbering (no initiator Met)
                v["from"] = hg.group(1)
                if cat == "missense":
                    v["to"] = hg.group(3)
            fam = FAMOUS.get(gene, {}).get(c)
            if fam:
                v["name"], v["note"] = fam
            out.append(v)
        time.sleep(0.4)
    print(gene, "records", total, "parsed", len(out), "other/large", large_other, flush=True)
    return out, large_other


def exon_boundaries(vs):
    don = {}
    acc = {}
    for v in vs:
        if v["o"] > 0 and v["b"] is not None and v["b"] > 0:
            don[v["b"]] = don.get(v["b"], 0) + 1
        if v["o"] < 0 and v["b"] is not None and v["b"] > 0:
            acc[v["b"]] = acc.get(v["b"], 0) + 1
    pairs = [[x, x + 1] for x in sorted(don) if x + 1 in acc and don[x] + acc[x + 1] >= 2]
    return pairs


# ----------------------------------------------------------------- structure
def parse_pdb(text):
    atoms, helices = [], []
    for l in text.splitlines():
        if l.startswith("HELIX"):
            hid = l[11:14].strip()
            helices.append({"chain": l[19], "start": int(l[21:25]), "end": int(l[33:37]), "letter": hid[-1]})
        if l.startswith(("ATOM", "HETATM")):
            res = l[17:20].strip()
            if res in ("HOH", "PO4"):
                continue
            el = (l[76:78].strip() or l[12:14].strip()).upper()
            atoms.append({"name": l[12:16].strip(), "res": res, "chain": l[21], "num": int(l[22:26]),
                          "xyz": (float(l[30:38]), float(l[38:46]), float(l[46:54])), "el": el, "het": l.startswith("HETATM")})
    return atoms, helices


def sasa(xyz, radii, probe=1.4, n=96):
    idx = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * idx / n)
    th = np.pi * (1 + 5 ** 0.5) * idx
    sph = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    R = radii + probe
    tree = cKDTree(xyz)
    out = np.zeros(len(xyz))
    rmax = R.max()
    for i in range(len(xyz)):
        pts = xyz[i] + sph * R[i]
        nb = [j for j in tree.query_ball_point(xyz[i], R[i] + rmax) if j != i]
        if not nb:
            out[i] = 4 * np.pi * R[i] ** 2
            continue
        d = np.linalg.norm(pts[:, None, :] - xyz[nb][None, :, :], axis=2)
        free = np.all(d >= R[nb][None, :], axis=1)
        out[i] = 4 * np.pi * R[i] ** 2 * free.mean()
    return out


def structure(out, text=None):
    text = text or get("https://files.rcsb.org/download/2HHB.pdb").decode()
    atoms, helices = parse_pdb(text)
    xyz = np.array([a["xyz"] for a in atoms])
    radii = np.array([RADII.get(a["el"], 1.7) for a in atoms])
    acc = sasa(xyz, radii)
    tree = cKDTree(xyz)
    # residue table
    res = {}
    for i, a in enumerate(atoms):
        if a["het"]:
            continue
        k = (a["chain"], a["num"])
        r = res.setdefault(k, {"res": a["res"], "idx": [], "ca": None})
        r["idx"].append(i)
        if a["name"] == "CA":
            r["ca"] = a["xyz"]
    heme_idx = {c: [i for i, a in enumerate(atoms) if a["res"] == "HEM" and a["chain"] == c] for c in "ABCD"}
    chain_of = np.array([a["chain"] for a in atoms])
    het = np.array([a["het"] for a in atoms])
    # α1β1 = A–B (and C–D); α1β2 = A–D (and B–C)
    pair11 = {"A": "B", "B": "A", "C": "D", "D": "C"}
    pair12 = {"A": "D", "D": "A", "B": "C", "C": "B"}
    contexts = {}
    for chain in ("A", "B"):
        hel = [h for h in helices if h["chain"] == chain]
        rows = {}
        hz = cKDTree(xyz[heme_idx[chain]]) if heme_idx[chain] else None
        for (c, num), r in sorted(res.items()):
            if c != chain:
                continue
            ids = r["idx"]
            rel = acc[ids].sum() / MAXASA.get(r["res"], 200) * 100
            heme = bool(hz is not None and min(hz.query(xyz[ids])[0]) < 4.0)
            near = set()
            for j in ids:
                for k in tree.query_ball_point(xyz[j], 4.0):
                    if not het[k] and chain_of[k] != chain:
                        near.add(chain_of[k])
            h = next((x for x in hel if x["start"] <= num <= x["end"]), None)
            lab = f"{h['letter']}{num - h['start'] + 1}" if h else None
            rows[num] = {"r": r["res"], "h": lab, "sa": round(min(rel, 100), 0), "hm": heme,
                         "i11": pair11[chain] in near, "i12": pair12[chain] in near, "sp": SPECIAL[chain].get(num)}
        contexts[chain] = rows
        print("chain", chain, "residues", len(rows), "haem contacts", sum(v["hm"] for v in rows.values()),
              "a1b1", sum(v["i11"] for v in rows.values()), "a1b2", sum(v["i12"] for v in rows.values()), flush=True)
    print("check: β92", contexts["B"].get(92, {}).get("h"), "β63", contexts["B"].get(63, {}).get("h"),
          "α87", contexts["A"].get(87, {}).get("h"), "α58", contexts["A"].get(58, {}).get("h"), flush=True)
    keep = [l for l in text.splitlines() if l.startswith(("HELIX", "SHEET", "CRYST1", "ATOM", "TER", "END"))
            or (l.startswith("HETATM") and l[17:20] == "HEM")]
    with open(os.path.join(out, "data", "2HHB.pdb"), "w") as f:
        f.write("\n".join(keep) + "\n")
    return {"pdb": "2HHB", "title": "Human deoxyhaemoglobin, 1.74 Å (Fermi et al., 1984)",
            "chains": {"A": "α1", "B": "β1", "C": "α2", "D": "β2"},
            "residues": {c: {str(k): v for k, v in rows.items()} for c, rows in contexts.items()}}


def main():
    out = sys.argv[1]
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    st = structure(out)
    with open(os.path.join(out, "data", "structure.json"), "w") as f:
        json.dump(st, f, separators=(",", ":"), ensure_ascii=False)
    genes = {}
    for gene, meta in GENES.items():
        vs, other = fetch_gene(gene, meta)
        cats = {}
        for v in vs:
            cats[v["cat"]] = cats.get(v["cat"], 0) + 1
        print(gene, "categories", cats, "boundaries", exon_boundaries(vs), flush=True)
        found = [c for c in FAMOUS.get(gene, {}) if any(v["c"] == c for v in vs)]
        print(gene, "famous matched", len(found), "of", len(FAMOUS.get(gene, {})), "missing:",
              [c for c in FAMOUS.get(gene, {}) if c not in found], flush=True)
        genes[gene] = {**{k: meta[k] for k in ("protein", "disease", "chain", "utr5", "cds")},
                       "exons": exon_boundaries(vs), "other": other, "variants": vs}
    with open(os.path.join(out, "data", "variants.json"), "w") as f:
        json.dump({"updated": dt.date.today().isoformat(), "genes": genes}, f, separators=(",", ":"), ensure_ascii=False)
    print("done", {g: len(v["variants"]) for g, v in genes.items()})


if __name__ == "__main__":
    main()

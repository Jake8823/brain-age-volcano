"""Build site/data/news.json: recent papers and news that mention genes in the dataset.

Sources
- PubMed (NCBI E-utilities): recent papers on brain ageing / neurodegeneration gene expression.
  Genes are taken from PubTator3's annotations (NCBI's gene tagger), with a title-match fallback.
- Google News RSS: recent news stories; genes are matched from the headline.

Only items that mention at least one gene present in the volcano data are kept.
Usage: python build_news.py <site_dir>
"""
import datetime as dt
import email.utils
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = {"User-Agent": "brain-age-volcano/1.0 (https://jakede.net; github.com/Jake8823/brain-age-volcano)"}
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
PUBTATOR = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson?pmids="
PUBMED_QUERIES = [
    '(brain[tiab] OR cortex[tiab] OR hippocampus[tiab] OR neuron*[tiab] OR microglia[tiab] OR astrocyte*[tiab]) '
    'AND (aging[tiab] OR ageing[tiab] OR "age-related"[tiab] OR senescence[tiab]) '
    'AND (gene[tiab] OR expression[tiab] OR transcriptom*[tiab]) AND humans[mh]',
    '(Alzheimer*[ti] OR Parkinson*[ti] OR neurodegenerat*[ti] OR dementia[ti]) AND (gene[ti] OR variant[ti] OR expression[ti])',
]
NEWS_QUERIES = [
    "brain ageing gene",
    "brain aging gene study",
    "Alzheimer's gene",
    "Parkinson's gene",
    "dementia gene research",
    "neuroscience gene expression",
]
# symbols that are also everyday words or common acronyms in headlines
BLOCK = set("""
AND THE FOR NEW WAS HAS HIS HER SHE CAN NOT ALL ARE BUT ONE TWO SIX TEN OUR OUT USE ITS
DNA RNA MRI USA NHS FDA NIH CDC WHO CEO COVID PET CSF BBB GWAS CRISPR ADHD ALS PTSD OCD IVF
MAP SET MET CAT REST ACE CLOCK MAX IMPACT TANK CAPS PAH SPAST BAD BID BAK FAT RAN GAL LAMP
POLE MARS SUN MAL CAR HOT TOP AIM COIL CHOP SHARP MAGI MINT GRASP PIGS NEAT STAR TRIP WARS
SHH ATM APEX MALT MICA PAX PROC SEPT CASP DOCK TRIO TACC GAP LIME NOV MAY JUN AUG OCT DEC
ARC AGO LIN BOK MUG GEM PAD PAK PIP ROCK SAFB SLIT SNAP SPIN STAT TEC TOR VIP WAS ANG TAU
""".split())


def get(url, data=None, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(2 + 3 * i)


def load_symbols(site):
    syms = set()
    d = os.path.join(site, "data")
    for f in os.listdir(d):
        if f.endswith(".json") and f not in ("index.json", "news.json"):
            syms.update(json.load(open(os.path.join(d, f)))["genes"])
    return {s.upper(): s for s in syms if s and not s.startswith(("RP11-", "RP1-", "RP3-", "RP4-", "RP5-", "AC0", "AL", "AP0", "CTD-", "CTC-", "CTB-", "LINC"))}


NOTICE = re.compile(r"^(expression of concern|retraction|retracted|erratum|correction|corrigendum|withdrawn)\b", re.I)
TOKEN = re.compile(r"(?<![A-Za-z0-9-])([A-Z][A-Z0-9]{1,9}(?:-[A-Z0-9]{1,4})?)(?![A-Za-z0-9])")


def match_title(text, symbols):
    hits = []
    for tok in TOKEN.findall(text or ""):
        cand = tok.upper()
        if cand in BLOCK or len(cand) < 3:
            continue
        if cand in symbols:
            hits.append(symbols[cand])
        elif re.fullmatch(r"APOE[234]", cand):
            hits.append(symbols.get("APOE", "APOE"))
    # APOE ε4 style
    if re.search(r"APOE\s*[εe]?\s*[234]", text or "") and "APOE" in symbols:
        hits.append(symbols["APOE"])
    out = []
    for h in hits:
        if h not in out:
            out.append(h)
    return out


def pubmed(symbols):
    ids = []
    for q in PUBMED_QUERIES:
        url = EUTILS + "esearch.fcgi?" + urllib.parse.urlencode(
            {"db": "pubmed", "term": q, "reldate": 60, "datetype": "edat", "retmax": 120, "sort": "pub_date", "retmode": "json"})
        ids += json.loads(get(url))["esearchresult"]["idlist"]
        time.sleep(0.4)
    ids = list(dict.fromkeys(ids))[:200]
    if not ids:
        return []
    summ = {}
    for i in range(0, len(ids), 100):
        url = EUTILS + "esummary.fcgi?" + urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids[i:i + 100]), "retmode": "json"})
        r = json.loads(get(url))["result"]
        for pid in r.get("uids", []):
            summ[pid] = r[pid]
        time.sleep(0.4)

    # gene annotations from PubTator3 (NCBI gene IDs + mention text)
    tagged = {}
    try:
        for i in range(0, len(ids), 50):
            raw = json.loads(get(PUBTATOR + ",".join(ids[i:i + 50])))
            docs = raw.get("PubTator3", raw if isinstance(raw, list) else [])
            for doc in docs:
                pid = str(doc.get("pmid") or doc.get("id"))
                ments = []
                for p in doc.get("passages", []):
                    for a in p.get("annotations", []):
                        inf = a.get("infons", {})
                        if inf.get("type") == "Gene":
                            ments.append((a.get("text", ""), inf.get("normalized_id") or inf.get("identifier")))
                tagged[pid] = ments
            time.sleep(0.5)
    except Exception as e:  # noqa: BLE001
        print("PubTator unavailable:", repr(e))

    items = []
    for pid, s in summ.items():
        title = re.sub(r"<[^>]+>", "", s.get("title", "")).strip()
        genes = []
        for text, _ in tagged.get(pid, []):
            cand = text.strip().upper()
            if cand in symbols and cand not in BLOCK and symbols[cand] not in genes:
                genes.append(symbols[cand])
        for g in match_title(title, symbols):
            if g not in genes:
                genes.append(g)
        if not genes or NOTICE.match(title):
            continue
        # date the paper by when it appeared in PubMed (journal issue dates can be months ahead)
        hist = {h.get("pubstatus"): h.get("date", "") for h in s.get("history", [])}
        date = hist.get("entrez") or hist.get("pubmed") or s.get("epubdate") or s.get("sortpubdate") or ""
        try:
            d0 = dt.datetime.strptime(date[:10], "%Y/%m/%d").date()
        except ValueError:
            d0 = dt.date.today()
        iso = min(d0, dt.date.today()).isoformat()
        items.append({"type": "paper", "title": title, "url": f"https://pubmed.ncbi.nlm.nih.gov/{pid}/",
                      "source": s.get("fulljournalname") or s.get("source", "PubMed"), "date": iso, "genes": genes[:6]})
    return items


def news(symbols):
    items = {}
    for q in NEWS_QUERIES:
        url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": q + " when:30d", "hl": "en-GB", "gl": "GB", "ceid": "GB:en"})
        try:
            root = ET.fromstring(get(url))
        except Exception as e:  # noqa: BLE001
            print("news query failed", q, repr(e))
            continue
        for it in root.iter("item"):
            title = (it.findtext("title") or "").strip()
            src = (it.findtext("source") or "").strip()
            if src and title.endswith(" - " + src):
                title = title[: -len(" - " + src)]
            genes = match_title(title, symbols)
            if not genes:
                continue
            try:
                iso = email.utils.parsedate_to_datetime(it.findtext("pubDate")).date().isoformat()
            except Exception:  # noqa: BLE001
                iso = dt.date.today().isoformat()
            key = title.lower()
            if key not in items:
                items[key] = {"type": "news", "title": title, "url": it.findtext("link"), "source": src or "News",
                              "date": iso, "genes": genes[:6]}
        time.sleep(1)
    return list(items.values())


def main():
    site = sys.argv[1]
    symbols = load_symbols(site)
    out = []
    for fn in (news, pubmed):
        try:
            got = fn(symbols)
            print(fn.__name__, len(got), "items with genes")
            out += got
        except Exception as e:  # noqa: BLE001
            print("FAILED", fn.__name__, repr(e))
    out.sort(key=lambda x: x["date"], reverse=True)
    # keep a mix: at most 40 items, news first within the same day
    feed = {"updated": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ"), "items": out[:40]}
    with open(os.path.join(site, "data", "news.json"), "w") as f:
        json.dump(feed, f, separators=(",", ":"))
    print("wrote", len(feed["items"]), "feed items")


if __name__ == "__main__":
    main()

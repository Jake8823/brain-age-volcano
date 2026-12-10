# Brain gene expression across age

Interactive volcano plot of genes whose expression in the human brain is higher or lower in each adult age group (40–49 … 70–79) than in donors aged 20–39, from public **GTEx v8** RNA-seq read counts. Live at **https://jakede.net**.

- Slider: age bracket, compared against all other donors in that brain region
- Scroll/drag to zoom, click a gene for function, pathways and GO terms (live from MyGene.info) plus its trend across all ages
- 13 GTEx brain regions

## How it's built

`scripts/build_data.py` runs in GitHub Actions on every push to `main`. It downloads the GTEx counts and annotations from the public `adult-gtex` bucket, then for each region and bracket fits
`log2(normalised counts + 1) ~ in_bracket + sex + RIN + ischaemic time + Hardy scale`
per gene (median-of-ratios normalisation, genes with CPM ≥ 1 in ≥ 20% of samples, Benjamini–Hochberg FDR). It writes JSON to `site/data/`, and the workflow then deploys `site/` to GitHub Pages.

Run it locally: `pip install numpy pandas scipy && python scripts/build_data.py gtex_cache site`, then serve `site/`.

Data: GTEx Consortium, *Science* 2020 (v8). The analysis shows association, not cause. Older brackets have few donors.

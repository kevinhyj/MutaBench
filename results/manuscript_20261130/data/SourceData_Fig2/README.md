# Figure 2 source data

Version: 2026-11-30; figure SHA-256: 2837cc7d38bb3eaddb6ccc30a2a6e67f027619abcbf830e2389ec6c32513ed6e.

Panels a and g are schematics. Each of the five groups below has one detail CSV and one summary CSV.

| Panels | Detail suffix | Summary suffix | Metric and cohort |
| --- | --- | --- | --- |
| b–c | Fig2bc_per_episode.csv | Fig2bc_plot_summary.csv | signed Spearman; exact-order cohorts vary; Protein order 4 n=10 |
| d–f | Fig2def_per_assay.csv | Fig2def_plot_summary.csv | signed Spearman; Protein/RNA/PPI n=64/27/14 |
| h–j | Fig2hij_per_assay.csv | Fig2hij_round_summary.csv | hit rate in percent; Protein/RNA/PPI n=47/18/36 |
| k | Fig2k_per_assay.csv | Fig2k_plot_summary.csv | signed Spearman; Protein/RNA/PPI/PRNA/PDNA/PL n=50/29/19/6/13/6 |
| l | Fig2l_per_assay.csv | Fig2l_plot_summary.csv | signed Spearman; Protein/RNA/PPI/PRNA/PDNA/PL n=158/28/29/9/18/8 |

## Fields and aggregation

`assay` identifies the experimental assay; `domain`/`system` identifies the molecular system. Each row in a detail file is an assay–configuration result (b–c: assay–exact-test-order–support configuration). `n` in a summary counts assays; `N`, `n_expected` and `query_variants_n` describe query counts where supplied. `mean` is the equally weighted assay mean; `sem` is the sample standard deviation divided by sqrt(n). SEM is undefined when n=1 and is left blank. Missing values are never replaced by zero. Metric values are unrounded; rounding occurs only for display.

For b–c, `test_exact_order` is the query mutation order; `support_max_order` is the maximum support mutation order (1/2/3). All three support conditions share each assay's frozen queries. For d–f, `condition=0/1/2` means zero-shot/support order <=1/support order <=2. These are cumulative support compositions, not equal label budgets. Flash in b–f is Gemini 3.8 Flash, high effort. The one-hot condition-0 values are the recorded random control.

For h–j, `round=1..5`; `hit_rate_percent` is 100 times the selected fraction in the experimental top decile. `shown_as_trajectory` identifies plotted trajectories. `gemini` is a legacy series; `random`, `esm3b_zero` and `rnafm_zero` are auxiliary round records. Their round means must not be substituted for the fixed horizontal reference lines in the figure. Protein 30.9% to 44.8% is Argon high. Flash is `flash_high`; separate medium-effort cost records retain their original run identity.

For k, `arm` is sequence, msa, structure or msa+structure; `thinking` and `model_name` retain the frozen model configuration. `query_sha256` and `query_identity_basis` distinguish direct frozen-query hashes from reference-hash plus saved candidate-order/lineage checks; these are different provenance mechanisms. For l, `arm=joint` means MSA+structure; `thinking=low/medium/high` and model Gemini 3.8 Flash. Every one of its 250 assay records has all 12 arm–effort combinations. The historical snapshot contains assay IDs and scores but no query hashes; it supports the reported assay-paired statistics, not a claim of independently verified request-byte identity. No hashes have been invented.

## Provenance

b–j: A100 paper_source_data_reconciliation_20261129_v1 v8, checked against frozen ordinary and feedback archives and plotted cells. k: pipeline/fig/final/_source/six_system_high_complete_20261021_v1, with input-ablation SVG manifest verification. l: thinking_scale_remove_n_20261018_v1/snapshot, checked against frozen means and plotted SVG. All 476 summary groups are reproducible from the detail CSVs. Cohorts for k and l are independent of the 206-record zero-shot benchmark inventory.

## Legacy files

The independent Fig. 2 files in this folder are authoritative for current panel lettering. Existing SourceData_ED*.csv retain their historical analysis names; ED5/ED9/ED10 contain related feedback/strict/static records and do not redefine current panel letters. data/versions/legacy_figure_source_data.csv is an archived older figure layout, including old panels 2a/2b, and must not be used for the current figures. See data/README.md for the current figure index.

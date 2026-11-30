# Manuscript source tables: 30 November 2026

This dated supplement fixes the source-table version used by the manuscript. It is separate from the five historical figure packets elsewhere in this repository.

- The final common inventory contains 206 benchmark records, including 93 Protein assays. Protein comprises the original 48 plus 45 additional assays complete across all five LLMs; nine incomplete supplementary assays are excluded.
- `data/SourceData_ED1.csv` contains assay-level values, with 930 Protein model–assay points (ten models x 93 assays). The Protein component is also in `SourceData_Fig1_protein_per_assay.csv`. `SourceData_Fig1a.csv` contains category means.
- `data/SourceData_Fig2/README.md` indexes the ten Fig. 2 detail/summary CSVs, the independent cohorts, aggregation rules, model labels and provenance limits.
- `data/SupplementaryTable1_final_cohorts.csv` and `data/SupplementaryTable3_assay_categories.csv` define the current membership and category mapping. Broader source inventories are not interchangeable with this common cohort.
- Other ED-named files preserve their historical analysis identities. Their names are not a mapping to current Fig. 2 panel letters. Resource accounting uses its own recorded run cohorts and effort settings.

Run `python results/manuscript_20261130/verify_source_tables.py` from the repository root. It checks every distributed file hash, cohort counts, all 70 Protein category means and all 476 Fig. 2 mean/SEM/n groups, using Python's standard library. No API, credentials, GPU or network connection is needed.

## Scope of this supplement

These are saved evaluation statistics and figure-source tables, not raw per-candidate responses, full reasoning traces, experimental data-curation workbooks or structure-generation attempt logs. They do not change the underlying historical evaluations or the original gated dataset release. Fig. 2l retains assay IDs and paired scores but lacks query hashes in the historical snapshot; no request-byte identity is claimed for that panel. Fig. 2h–j auxiliary round controls are distinct from the fixed horizontal references in the figure. Table 9 labels identify frozen plotted series and must not be interpreted as uniform native API settings across historical runs.

The original dataset release and download protocol remain documented in the repository's data guide. That archive and the historical overview plots have their own versions and cohort sizes. Cite the immutable Git commit containing this directory for the manuscript tables. This supplement does not introduce new RNA/CASP17 scoring or model runs.

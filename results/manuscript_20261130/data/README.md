# Current figure data index

- Figure 1a: SourceData_Fig1a.csv, category-level signed Spearman or ADMET AUROC means. Protein uses 93 assays per model; all other current system cohorts are preserved.
- Extended Data Fig. 1: SourceData_ED1.csv, assay-level points. Its Protein component is also provided separately as SourceData_Fig1_protein_per_assay.csv (10 models x 93 assays). SourceData_Fig1_provenance.json records the frozen source and model means.
- Membership and categories: SupplementaryTable1_final_cohorts.csv and SupplementaryTable3_assay_categories.csv contain 206 records, including 93 Protein assays. SupplementaryTable1_zero_shot_inventory.csv is the broader historical inventory, not the final common cohort.
- Figure 2: SourceData_Fig2/README.md indexes all ten authoritative detail and summary CSVs and documents fields, cohort sizes, aggregation and provenance limits.
- Other SourceData_ED*.csv retain the analysis identities recorded in the manuscript; panel numbers in their filenames are historical names and are not current Fig. 2 panel letters.
- Historical *_protein48.csv exports and the older generic figure-layout table are preserved under data/versions/ in the manuscript project; they are excluded from this current-table supplement.

The 93-assay Protein cohort consists of the original 48 plus 45 complete common assays. The remaining nine supplementary assays with incomplete Sol results are excluded. Scores are retained with their signs; missing predictions are not filled with zero. Statistical source tables summarize saved evaluations and are distinct from raw per-candidate responses.

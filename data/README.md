# Datasets

The two datasets are not redistributed. Put them here before running the experiments.

## CIC-MalMem-2022

- Source: Canadian Institute for Cybersecurity, <https://www.unb.ca/cic/datasets/malmem-2022.html>
- Reference: T. Carrier, P. Victor, A. Tekeoglu, A. H. Lashkari, *Detecting Obfuscated Malware using Memory Feature Engineering*, ICISSP 2022, doi:10.5220/0010908200003120.
- Expected file: `data/Obfuscated-MalMem2022.csv` (58,596 rows, 57 columns). Do not sort or edit it: check C1 relies on the order of the rows.

## MLRan

- Source: Zenodo record 23403681, <https://zenodo.org/records/23403681>
- Reference: F. C. Onwuegbuche, S. O. Adelodun, A. D. Jurcut, L. Pasquale, *MLRan: A Behavioural Dataset for Ransomware Analysis and Detection*, Journal of Network and Computer Applications 250 (2026) 104475, doi:10.1016/j.jnca.2026.104475.
- Expected folder: `data/MLRan/` with

```
MLRan_X_train_MI_01.csv      MLRan_X_test_MI_01.csv      MI_selected_feature_names_dic.json
MLRan_X_train_RFE.csv        MLRan_X_test_RFE.csv        RFE_selected_feature_names_dic.json
mlran_dataset_metadata.csv
```

The first run converts the feature matrices to a compressed cache in `mlran/data/cache/`.

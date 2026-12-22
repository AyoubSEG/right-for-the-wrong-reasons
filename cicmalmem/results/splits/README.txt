Frozen splits for CIC-MalMem-2022 (Obfuscated-MalMem2022.csv, 58,596 rows).
raw_index = 0-based row position in the original CSV (header excluded).
provenance.csv: origin = real | synthetic. Benign rows from raw_index 1535 on are
  interpolations (their 'average' columns are not ratios of their integer counts);
  kept = False marks the 534 exact duplicates removed before any experiment.
folds_<task>_seed<s>.csv: fold 0-4 of the binary-disjoint 5-fold CV; all snapshots of a
  malware binary (its hash, whatever the family label) share one fold. Benign rows have no
  identifier and are assigned per row.
Tasks: binary, multiclass (Benign/Spyware/Ransomware/Trojan), ransomware_vs_malware
  (malware rows only), ransomware_family (ransomware rows only).
Default seed of the experiments: 42.

# Model card: AWID-CLS-R deauthentication detector

## Summary

This repository includes a Random Forest classifier trained on the AWID-CLS-R Wi-Fi intrusion dataset. It predicts one of the dataset's traffic classes for packets represented using the project's extracted feature schema. The classifier is intended for educational experiments and offline analysis, not for production security decisions or automated response.

## Data and training

- Dataset: [AWID-CLS-R on Kaggle](https://www.kaggle.com/datasets/zhiqingcui/awidclsr), downloaded through KaggleHub.
- Model: scikit-learn `RandomForestClassifier`, 100 estimators, `random_state=42`, parallelized with `n_jobs=-1`.
- Preprocessing: sparse and identifier/environment features are filtered; numeric features are imputed using the most-frequent value; labels are encoded using the training split.
- Reproduction: run `python train_model.py`. Dataset access, terms, and available system memory may affect whether training succeeds.

## Recorded evaluation

The recorded AWID-CLS-R test-split run reported 95.48% accuracy and 0.59 macro F1. Class recall was 0.49 for `flooding` and 0.07 for `impersonation`, despite much higher overall accuracy. The test data is imbalanced, and these metrics do not establish generalization to other networks, devices, or packet-capture configurations.

## Intended use and limitations

- Intended for research, coursework, and offline experiments on captures the user is authorized to inspect.
- Not intended as a live monitoring, blocking, or incident-response system.
- False negatives and false positives are possible. Validate against representative local data and review per-class metrics before drawing conclusions.
- `tshark` feature extraction can vary by version and capture source.
- The model and preprocessing objects are serialized using `joblib`; load only trusted artifacts.

## Distribution and licensing

The included model artifacts were generated from AWID-CLS-R. The repository's MIT License applies to the project's code and documentation, not to the underlying dataset or any third-party materials. Consult the dataset page for provenance, citation instructions, access requirements, and applicable terms.

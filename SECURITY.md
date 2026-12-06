# Security policy

## Supported versions

Security fixes are applied to the latest code on the `main` branch. Model predictions are for research and education and must not be used as the sole basis for security decisions.

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting feature for this repository when available. Do not include packet captures, MAC addresses, SSIDs, credentials, or other sensitive traffic data in a public issue.

## Handling model files and traffic data

`joblib` model files use Python object serialization. Load only model artifacts obtained from a trusted source. Packet captures and extracted fields can contain personal or sensitive network identifiers; sanitize them before sharing or submitting bug reports.

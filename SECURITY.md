# Security Policy

## Supported Versions
Security fixes land on `main` and the newest published release on the GitHub Releases page.

## Reporting a Vulnerability
Do **not** open a public issue for security vulnerabilities (including unsafe `pickle` deserialization in `ml_ready_data.pkl`, dependency CVEs, or dataset poisoning scripts). Report privately via GitHub Security Advisories (**Security → Report a vulnerability**).

> Note: Replace `pickle.load` with Parquet or `joblib` inside trusted pipelines before deploying in multi-user environments; untrusted pickle files can execute arbitrary code.

# Security

## Reporting a problem

Please use GitHub's **private vulnerability reporting** for this repository (Security tab → "Report a vulnerability") rather than a public issue. This is a student project maintained in spare time, so there's no guaranteed response time.

## What's in place

- CI runs ruff's security rules (flake8-bandit) and `pip-audit` on the installed dependencies.
- Price files are read with pandas as data only and checked for required columns, duplicate dates, missing values and non-positive prices before use; dates are sorted.

Dependabot checks for updates to dependencies and GitHub Actions every week.

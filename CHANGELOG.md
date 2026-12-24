# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [SemVer 2.0](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial scaffold with Goldsky subgraph ingest, Polymarket Gamma client,
  subjectivity scorer, Bayesian logistic model, refusal gate, Streamlit
  dashboard.
- Tests for the two ingest clients, including live ones marked `network`.

### Changed
- `gql` 4.0 or newer is required.

### Fixed
- `scikit-learn` and the HTTP/2 extra of `httpx` are declared. Without them
  `polymarket_oracle_risk.backtest` could not be imported and `GammaClient()`
  raised `ImportError`.
- The default UMA subgraph addresses and the query. The old addresses returned
  404, and the field `requests` is now `optimisticPriceRequests`.

## 0.1.0 (never released)

Planned for 2026-05-15. No release was made, and the package is not on PyPI
(checked 2026-12-25).

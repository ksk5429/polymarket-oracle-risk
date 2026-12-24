# polymarket-oracle-risk

Risk analyzer for **Polymarket oracle (UMA Optimistic Oracle v2)** resolutions.
Holds a Bayesian logistic model of manipulation/governance-attack risk over
subjective-resolution, whale-concentration, and liveness features. The code is
here; a model fitted on real disputes is not.

## Status

| | |
|---|---|
| Stage | Alpha research code. Not on PyPI, no release yet. Features unchanged since April 2026. |
| Works today | Installing from this repository, the command line, the subjectivity rule, the refusal gate, fitting the model to data you bring, reading raw markets (Polymarket Gamma) and oracle requests (UMA subgraphs). |
| Not yet | No fitted posterior and no dispute data are included. **Without a posterior every market gets the same score** (mean 0.0474, interval 0.02 to 0.20), whatever its features, and the gate lets it pass. Nothing turns the raw API records into model inputs. In this repository the backtest code is only tested on random data. |
| Last checked | 25 Dec 2026, by an AI agent (29 offline tests on Python 3.11 to 3.14, 3 live tests, and every example below); no person has checked this. |

## Install

```bash
pip install "git+https://github.com/ksk5429/polymarket-oracle-risk"
```

Needs Python 3.11 or newer. `pip install polymarket-oracle-risk` does not work:
the package was never published on PyPI.

## Usage

```python
from polymarket_oracle_risk import OracleFeatures, score_market

features = OracleFeatures(
    resolution_type="UMA_OOV2",
    liveness_seconds=7200,
    bond_usdc=750.0,
    subjectivity_score=0.20,
    resolution_source_concreteness=0.8,
    hhi_uma_top10=0.18,
    market_volume_usd=500_000.0,
    max_single_wallet_position_usd=25_000.0,
    price_distance_from_extremes=0.10,
    hours_to_resolution=48.0,
    price_moved_pct_24h=0.03,
    proposer_whitelisted=True,
    similar_market_dispute_rate=0.02,
    llm_grok_disagrees_with_market=False,
)
risk = score_market(market_id="0x...", features=features)
print(round(risk.mean, 4), risk.ci_95, risk.model_version)
# 0.0474 (0.02, 0.2) v0.1.0-prior
```

`-prior` in the version means that no data went into the number. For a score that
depends on the features, fit a posterior on your own labelled markets:

```python
from polymarket_oracle_risk import PosteriorModel, fit_posterior
from polymarket_oracle_risk.features import feature_matrix

# markets: list of OracleFeatures; disputed: numpy array, 1 = disputed, 0 = not
summary = fit_posterior(feature_matrix(markets), disputed)
risk = score_market(market_id="0x...", features=features, posterior=PosteriorModel(summary))
```

The subjectivity rule works on any resolution text:

```bash
polymarket-oracle-risk subjectivity --text "Resolves at the discretion of moderators."
```

`polymarket-oracle-risk score` and `demo` only show the output format. They use
example features and no posterior, so the risk never changes.

## Methodology

The model has 13 inputs per market (`features.py`), among them:

- `subjectivity_score` — from the built-in rule, or from a language model you
  connect with `score_subjectivity(text, client=...)`; no client is included.
  A regression test holds the Zelenskyy-suit wording at 0.75 or higher.
- `hhi_uma_top10` — voter-concentration Herfindahl
- `market_volume_usd` + `max_single_wallet_position_usd` — attack incentive
- `price_distance_from_extremes`, `hours_to_resolution`, etc.

`resolution_type` (UMA_OOV2, UMA_MOOV2 after UMIP-189, CHAINLINK) is stored with
the features, but the model does not use it.

`fit_posterior` runs NumPyro NUTS with `Normal(0, 1)` weight priors and a
`Normal(-3, 2)` intercept (low base rate).

Planned, not in the code: per-category dispute rates from a `Beta(1, 50)`
beta-binomial prior (today you supply `similar_market_dispute_rate`), and a
backtest over Q3 2024 – Q1 2026. `run_backtest` has the out-of-time split and the
metrics, but this repository holds no market data and no backtest result.

Design notes: [Oracle risk](https://ksk5429.github.io/quant-notes/architecture/oracle-risk/).

## Refusal gate

`gate(signal, risk, capital)` caps the position size. Default thresholds (tune to
your risk appetite):

| `risk.mean` | Largest position, as a share of `capital` × (1 − `risk.mean`) |
|---|---|
| ≤ 0.15 | 100% |
| ≤ 0.25 | 30% |
| ≤ 0.35 | 10% |
| > 0.35 | **refuse** |

It also refuses when the 95% interval is wider than 0.50.

## Limitations

- <50 high-profile dispute observations → wide posteriors
- Managed Proposer (UMIP-189, Aug 2025) is a regime change; segment training
- No HIP-4 market has been used here — scores for HIP-4 markets are low confidence
- UMA top-10 voter numbers are community-derived; re-verify from the subgraph

## License

MIT © Kyeong Sun Kim

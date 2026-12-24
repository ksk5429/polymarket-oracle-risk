# Contributing

Thanks for considering a contribution. This project scores manipulation risk on
Polymarket markets; correctness matters, because users make position-sizing
decisions from the output.

## Getting set up

```bash
git clone https://github.com/ksk5429/polymarket-oracle-risk
cd polymarket-oracle-risk
uv sync --extra dev
```

## Development loop

```bash
uv run pytest -m "not network"   # offline
uv run pytest -m network         # asks the live Polymarket and UMA services
uv run pyright src tests
uv run ruff check --fix .
uv run ruff format .
```

## Pull-request checklist

- [ ] Conventional-commit title (`feat:`, `fix:`, `docs:`, …)
- [ ] New public API has a type hint and a docstring
- [ ] Backtest Brier/ECE unchanged or improved (report in PR body), once a
      backtest exists
- [ ] Zelenskyy-suit regression test still scores ≥ 0.75 subjectivity
- [ ] No new runtime dependency without a justification
- [ ] `CHANGELOG.md` updated under `## [Unreleased]`

## Backtest

There is no recipe to reproduce yet. `run_backtest` takes a table with one row per
market: the model inputs (`FEATURE_NAMES`), a `ts` timestamp and a `disputed`
label. Code that builds such a table from the Goldsky subgraphs and Polymarket's
Gamma API has not been written.

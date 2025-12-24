# Changelog — Recent Updates

This document summarizes the recent changes made to the project `strategia`.

## Key updates

- Added robust risk management and execution realism to the trading environment (`env/trading_env.py`):
  - `position_fraction`, `max_position_fraction`, and `min_trade_capital` to control per-trade sizing and enforce upper/lower bounds.
  - Commission and slippage applied consistently to both entry and exit (commission calculated on executed notional).
  - Stop-loss (`stop_loss_pct`) and profit target (`profit_target_pct`) parameters.
  - Partial close behavior (`partial_close_fraction`) that closes a fraction of the position when the first profit target is reached and moves the stop to breakeven.
  - New internal helpers: `_close_partial()` and runtime management of `stop_price`, `first_target_price`, and `partial_done`.

- Improved backtest tooling (`scripts/backtest.py`):
  - Backtest now saves a JSON report with metrics plus a CSV of individual trades for easier analysis.
  - New CLI arguments to override environment risk parameters at runtime: `--position-fraction`, `--max-position-fraction`, `--min-trade-capital`.
  - A wrapper to run a backtest with custom env overrides without changing source code.

- Small fixes and cleanup:
  - Removed duplicate imports and fixed indentation issues in `env/trading_env.py`.
  - Ensured project root is added to `sys.path` in scripts so `import env.trading_env` works reliably.

## How to use the new features

- Quick backtest with reduced risk:

```bash
./.venv/bin/python scripts/backtest.py \
  --model models/ppo_quick_v2.zip \
  --data data/candles.csv \
  --report reports/backtest_quick_v2_risk_reduced.json \
  --position-fraction 0.01 \
  --max-position-fraction 0.02 \
  --min-trade-capital 10
```

- Train with the updated environment (example):

```bash
./.venv/bin/python train/train.py --timesteps 20000 --save-path ppo_updated --tensorboard-log runs/updated
```

## Files changed

- `env/trading_env.py` — major updates (risk mgmt, stop-loss, partial close)
- `scripts/backtest.py` — trade export and env override support
- `docs/CHANGELOG_EN.md` — this file

## Next recommended steps

- Re-train the agent for a longer period (20k–50k timesteps) using the updated environment.
- Run parameter sweeps over `position_fraction`, `stop_loss_pct`, and `profit_target_pct` to find robust settings.
- Improve reporting: include per-trade context (surrounding candles) in the exports for deeper analysis.

If you want, I will now commit these changes and push them to GitHub, then create an Italian PDF report summarizing the same updates.

import argparse
import os
import sys
import pathlib
import json
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

# Ensure project root is on sys.path so `import env.trading_env` works
root = pathlib.Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from env.trading_env import TradingEnv


def max_drawdown(equity_curve):
    peak = equity_curve[0]
    max_dd = 0.0
    peak_idx = 0
    for i, v in enumerate(equity_curve):
        if v > peak:
            peak = v
            peak_idx = i
        dd = (peak - v)
        if dd > max_dd:
            max_dd = dd
    return max_dd


def run_backtest(model_path, data_path, deterministic=True, report_path=None):
    df = pd.read_csv(data_path)
    # default env param values will be overridden by CLI when needed
    env = TradingEnv(df)

    # load model
    model = PPO.load(model_path)

    obs, _ = env.reset()
    done = False

    equity = []
    trades = []
    step = 0
    initial_balance = env.balance

    while not done:
        action, _states = model.predict(obs, deterministic=deterministic)
        obs, reward, done, trunc, info = env.step(int(action))

        price = env.df.iloc[env.step_idx - 1]['close']
        # compute unrealized
        unreal = 0.0
        if env.position != 0:
            unreal = (price - env.entry_price) * env.position
        equity_val = env.balance + unreal
        equity.append(equity_val)

        # record trade when a close happens (reward non-zero)
        if reward != 0:
            trades.append({'step': step, 'pnl': float(reward), 'price': float(price)})

        step += 1

    total_pnl = env.balance - initial_balance
    returns_pct = (total_pnl / initial_balance) * 100
    num_trades = len(trades)
    wins = sum(1 for t in trades if t['pnl'] > 0)
    win_rate = (wins / num_trades * 100) if num_trades > 0 else 0.0
    mdd = max_drawdown(equity) if equity else 0.0

    report = {
        'model': model_path,
        'data': data_path,
        'initial_balance': float(initial_balance),
        'final_balance': float(env.balance),
        'total_pnl': float(total_pnl),
        'returns_pct': float(returns_pct),
        'num_trades': int(num_trades),
        'win_rate_pct': float(win_rate),
        'max_drawdown': float(mdd),
    }

    # attach trades to report
    report['trades'] = trades

    print('Backtest report:')
    for k, v in report.items():
        print(f'{k}: {v}')

    if report_path:
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        print('Report saved to', report_path)

        # also save trades separately for easier analysis
        trades_csv = os.path.splitext(report_path)[0] + '_trades.csv'
        if trades:
            pd.DataFrame(trades).to_csv(trades_csv, index=False)
            print('Trades saved to', trades_csv)

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=False, default='models/ppo_smoke.zip')
    parser.add_argument('--data', required=False, default='data/candles.csv')
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--report', required=False, default='reports/backtest_report.json')
    parser.add_argument('--position-fraction', type=float, default=None,
                        help='fraction of balance to use per trade (overrides env default)')
    parser.add_argument('--max-position-fraction', type=float, default=None,
                        help='max fraction of balance allowed per trade (overrides env default)')
    parser.add_argument('--min-trade-capital', type=float, default=None,
                        help='minimum capital to open a trade (overrides env default)')
    args = parser.parse_args()

    # create env with optional risk overrides
    # to keep run_backtest signature stable we will monkey-patch TradingEnv creation inside run
    # but simpler: call run_backtest and set environment params after creation by reloading file

    # load data to construct env with custom params
    df = pd.read_csv(args.data)
    # supply overrides when constructing TradingEnv
    env_kwargs = {}
    if args.position_fraction is not None:
        env_kwargs['position_fraction'] = float(args.position_fraction)
    if args.max_position_fraction is not None:
        env_kwargs['max_position_fraction'] = float(args.max_position_fraction)
    if args.min_trade_capital is not None:
        env_kwargs['min_trade_capital'] = float(args.min_trade_capital)

    # Small wrapper to call run_backtest with a TradingEnv built from env_kwargs
    def run_with_overrides():
        # recreate local run_backtest logic but inject env kwargs
        df_local = df.copy()
        env_local = TradingEnv(df_local, **env_kwargs) if env_kwargs else TradingEnv(df_local)

        model = PPO.load(args.model)

        obs, _ = env_local.reset()
        done = False

        equity = []
        trades = []
        step = 0
        initial_balance = env_local.balance

        while not done:
            action, _states = model.predict(obs, deterministic=args.deterministic)
            obs, reward, done, trunc, info = env_local.step(int(action))

            price = env_local.df.iloc[env_local.step_idx - 1]['close']
            unreal = 0.0
            if env_local.position != 0:
                unreal = (price - env_local.entry_price) * env_local.position
            equity_val = env_local.balance + unreal
            equity.append(equity_val)

            if reward != 0:
                trades.append({'step': step, 'pnl': float(reward), 'price': float(price)})

            step += 1

        total_pnl = env_local.balance - initial_balance
        returns_pct = (total_pnl / initial_balance) * 100
        num_trades = len(trades)
        wins = sum(1 for t in trades if t['pnl'] > 0)
        win_rate = (wins / num_trades * 100) if num_trades > 0 else 0.0
        mdd = max_drawdown(equity) if equity else 0.0

        report = {
            'model': args.model,
            'data': args.data,
            'initial_balance': float(initial_balance),
            'final_balance': float(env_local.balance),
            'total_pnl': float(total_pnl),
            'returns_pct': float(returns_pct),
            'num_trades': int(num_trades),
            'win_rate_pct': float(win_rate),
            'max_drawdown': float(mdd),
        }

        # attach trades and save
        report['trades'] = trades
        os.makedirs(os.path.dirname(args.report), exist_ok=True)
        with open(args.report, 'w') as f:
            json.dump(report, f, indent=2)
        print('Report saved to', args.report)
        trades_csv = os.path.splitext(args.report)[0] + '_trades.csv'
        if trades:
            pd.DataFrame(trades).to_csv(trades_csv, index=False)
            print('Trades saved to', trades_csv)

        return report

    run_with_overrides()


if __name__ == '__main__':
    main()

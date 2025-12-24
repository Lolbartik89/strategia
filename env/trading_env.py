import gymnasium as gym
from gymnasium import spaces
import numpy as np


class TradingEnv(gym.Env):
    """
    Simple trading environment with commission, slippage and position sizing.

    Observations: [close, rsi, fib_0_5, fib_0_618, ema, position, balance, tf_id]
    Actions: Discrete(4) -> 0 hold, 1 buy, 2 sell, 3 close
    """

    def __init__(self, df, initial_balance: float = 1000.0,
                 commission_pct: float = 0.001,  # 0.1% per trade
                 slippage_pct: float = 0.0005,   # 0.05% slippage
                 position_fraction: float = 0.1,  # fraction of balance to use per trade
                 max_position_fraction: float = 0.25,  # upper cap on fraction
                 min_trade_capital: float = 1.0,  # minimum capital to open a trade
                 stop_loss_pct: float = 0.02,
                 profit_target_pct: float = 0.03,
                 partial_close_fraction: float = 0.5
                 ):
        self.df = df.reset_index()
        self.step_idx = 0

        self.initial_balance = float(initial_balance)
        self.balance = float(initial_balance)
        # position: 0 = flat, 1 = long, -1 = short
        self.position = 0
        self.entry_price = 0.0
        # size in units (e.g., contracts) used to compute PnL
        self.position_size = 0.0

        # execution params
        self.commission_pct = float(commission_pct)
        self.slippage_pct = float(slippage_pct)
        self.position_fraction = float(position_fraction)
        self.max_position_fraction = float(max_position_fraction)
        self.min_trade_capital = float(min_trade_capital)
        # risk management params
        self.stop_loss_pct = float(stop_loss_pct)
        self.profit_target_pct = float(profit_target_pct)
        # fraction of the position to close when the profit target is reached
        self.partial_close_fraction = float(partial_close_fraction)

        # runtime trade management
        self.stop_price = None
        self.first_target_price = None
        self.partial_done = False

        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Box(
            low=-1e9, high=1e9, shape=(8,), dtype=np.float32
        )

    def _get_state(self):
        row = self.df.iloc[self.step_idx]
        return np.array([
            row['close'],
            row.get('rsi', 0.0),
            row.get('fib_0_5', 0.0),
            row.get('fib_0_618', 0.0),
            row.get('ema', 0.0),
            float(self.position),
            float(self.balance),
            float(row.get('tf_id', 0))
        ], dtype=np.float32)

    def reset(self, seed=None):
        self.step_idx = 0
        self.balance = float(self.initial_balance)
        self.position = 0
        self.entry_price = 0.0
        self.position_size = 0.0
        return self._get_state(), {}

    def _execute_market_order(self, side: int, price: float):
        """Execute a market order: side=1 (buy/long open), side=-1 (sell/short open)"""
        # apply slippage
        exec_price = price * (1 + self.slippage_pct * side)

        # compute available capital and enforce upper/lower bounds
        requested_capital = self.balance * self.position_fraction
        max_allowed_capital = self.balance * self.max_position_fraction
        capital = min(requested_capital, max_allowed_capital)

        # if capital too small, do not open position
        if capital < self.min_trade_capital or exec_price <= 0:
            return

        size = capital / exec_price

        # apply commission on the executed notional (exec_price * size)
        commission = (exec_price * size) * self.commission_pct
        self.balance -= commission

        # set position
        self.position = int(side)
        self.entry_price = exec_price
        self.position_size = size

    def _close_position(self, price: float):
        # apply slippage
        exec_price = price * (1 - self.slippage_pct * self.position)
        # pnl = (exit - entry) * size * position_sign
        pnl = (exec_price - self.entry_price) * self.position_size * self.position
        # commission on closing
        commission = (exec_price * self.position_size) * self.commission_pct
        self.balance += pnl
        self.balance -= commission
        # reset
        self.position = 0
        self.entry_price = 0.0
        self.position_size = 0.0
        self.stop_price = None
        self.first_target_price = None
        self.partial_done = False
        return pnl

    def _close_partial(self, price: float, fraction: float):
        """Close a fraction of the current position and return pnl for that portion."""
        if self.position == 0 or self.position_size <= 0 or fraction <= 0:
            return 0.0

        exec_price = price * (1 - self.slippage_pct * self.position)
        close_size = self.position_size * float(fraction)
        pnl = (exec_price - self.entry_price) * close_size * self.position
        commission = (exec_price * close_size) * self.commission_pct
        self.balance += pnl
        self.balance -= commission

        # reduce remaining position
        self.position_size -= close_size

        # if remaining size is negligible, fully close
        if self.position_size <= 1e-8:
            # reset all
            self.position = 0
            self.entry_price = 0.0
            self.position_size = 0.0
            self.stop_price = None
            self.first_target_price = None
            self.partial_done = False

        return pnl

    def step(self, action):
        reward = 0.0
        row = self.df.iloc[self.step_idx]
        price = float(row['close'])

        # Actions
        if action == 1 and self.position == 0:  # buy / open long
            self._execute_market_order(side=1, price=price)

        elif action == 2 and self.position == 0:  # sell / open short
            self._execute_market_order(side=-1, price=price)

        elif action == 3 and self.position != 0:  # close
            pnl = self._close_position(price=price)
            reward = float(pnl)

        # After taking the (agent) action, enforce automatic risk rules:
        # 1) If stop price is breached -> close full position
        # 2) If first profit target reached and we haven't partially closed -> close fraction and move stop to breakeven
        if self.position != 0:
            # stop-loss check
            if (self.position == 1 and self.stop_price is not None and price <= self.stop_price) or \
               (self.position == -1 and self.stop_price is not None and price >= self.stop_price):
                pnl = self._close_position(price=price)
                reward = float(pnl)

            # partial take-profit
            elif (not self.partial_done) and self.first_target_price is not None:
                if (self.position == 1 and price >= self.first_target_price) or \
                   (self.position == -1 and price <= self.first_target_price):
                    pnl_part = self._close_partial(price=price, fraction=self.partial_close_fraction)
                    self.partial_done = True
                    # move stop to breakeven (entry price)
                    self.stop_price = self.entry_price
                    reward = float(pnl_part)
        # advance
        self.step_idx += 1
        done = self.step_idx >= len(self.df) - 1

        # small shaping: penalize idle if no trades for long time? (not applied here)

        return self._get_state(), reward, done, False, {}

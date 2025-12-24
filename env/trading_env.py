import gymnasium as gym
from gymnasium import spaces
import numpy as np


class TradingEnv(gym.Env):
    def __init__(self, df):
        self.df = df.reset_index()
        self.step_idx = 0

        self.balance = 1000
        self.position = 0
        self.entry_price = 0

        self.action_space = spaces.Discrete(4)
        # 0 hold, 1 buy, 2 sell, 3 close

        self.observation_space = spaces.Box(
            low=-1e9, high=1e9, shape=(8,), dtype=np.float32
        )

    def _get_state(self):
        row = self.df.iloc[self.step_idx]
        return np.array([
            row['close'],
            row['rsi'],
            row['fib_0_5'],
            row['fib_0_618'],
            row['ema'],
            self.position,
            self.balance,
            row['tf_id']
        ], dtype=np.float32)

    def reset(self, seed=None):
        self.step_idx = 0
        self.balance = 1000
        self.position = 0
        return self._get_state(), {}

    def step(self, action):
        reward = 0
        price = self.df.iloc[self.step_idx]['close']

        if action == 1 and self.position == 0:  # buy
            self.position = 1
            self.entry_price = price

        elif action == 2 and self.position == 0:  # sell
            self.position = -1
            self.entry_price = price

        elif action == 3 and self.position != 0:  # close
            pnl = (price - self.entry_price) * self.position
            reward = pnl
            self.balance += pnl
            self.position = 0

        self.step_idx += 1
        done = self.step_idx >= len(self.df) - 1

        return self._get_state(), reward, done, False, {}

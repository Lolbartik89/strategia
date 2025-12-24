import sys
import pathlib
import argparse
import os

# Ensure project root is on sys.path so `import env.trading_env` works
root = pathlib.Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from env.trading_env import TradingEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=200_000)
    parser.add_argument('--checkpoint-interval', type=int, default=50_000,
                        help='Steps between checkpoints (0 to disable)')
    parser.add_argument('--save-path', type=str, default='ppo_bybit')
    parser.add_argument('--tensorboard-log', type=str, default='runs')
    args = parser.parse_args()

    df = pd.read_csv('data/candles.csv')
    env = TradingEnv(df)

    os.makedirs('models', exist_ok=True)

    checkpoint_callback = None
    if args.checkpoint_interval and args.checkpoint_interval > 0:
        checkpoint_callback = CheckpointCallback(save_freq=args.checkpoint_interval,
                                                 save_path='./models/',
                                                 name_prefix='ppo_chk')

    model = PPO(
        'MlpPolicy',
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        tensorboard_log=args.tensorboard_log
    )

    callbacks = [cb for cb in (checkpoint_callback,) if cb is not None]

    model.learn(total_timesteps=args.timesteps, callback=callbacks)
    model.save(os.path.join('models', args.save_path))


if __name__ == '__main__':
    main()

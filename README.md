# Strategia — RL Trading Prototype

Небольшой проект‑прототип для обучения агента подкреплением (PPO) для торговли на свечных данных.

Ключевые компоненты:
- `data/download_candels.py` — скачивает свечи (Bybit, pybit) и сохраняет `data/candles.csv`.
- `env/trading_env.py` — кастомная среда `gymnasium` с наблюдениями (цена, RSI, EMA, уровни Fibonacci) и действиями (hold/buy/sell/close).
- `train/train.py` — скрипт тренировки (поддерживает CLI, чекпоинты и TensorBoard).

Быстрый старт:
1. Создать виртуальное окружение и активировать его:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Установить зависимости:

```bash
pip install -r requirements.txt
```

3. Скачать данные:

```bash
./.venv/bin/python data/download_candels.py
```

4. Запустить тренировку (пример):

```bash
./.venv/bin/python train/train.py --timesteps 200000 --checkpoint-interval 50000 --save-path ppo_bybit --tensorboard-log runs
```

Примечание: `data/` и `models/` по умолчанию игнорируются в репозитории.


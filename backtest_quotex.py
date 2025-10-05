"""
Starter backtest scaffold for a realistic, research-first strategy suitable for
binary/options-style platforms (e.g., Quotex). This does NOT guarantee profits or
win rates; it focuses on process, testing rigor, and risk control.

Usage:
  - Place your CSV in the same folder, e.g., data.csv with columns:
      timestamp,open,high,low,close,volume
    timestamp in ISO format or epoch seconds.

  - Run a quick test:
      python backtest_quotex.py --data data.csv --timeframe 60 --hold 5 \
        --risk_mode kelly --kelly_fraction 0.25 --slippage 0.0005 --latency_ms 150

  - Extend indicators or rules within StrategyRules.

Dependencies: pandas, numpy, scipy (optional for Kelly), matplotlib (optional for charts)
Install: pip install pandas numpy scipy matplotlib
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd


# ----------------------------- Data Utilities ----------------------------- #

def load_data(csv_path: str, timeframe_sec: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if 'timestamp' not in df.columns or 'close' not in df.columns:
        raise ValueError('CSV must include timestamp, close and ideally open/high/low/volume')
    # Parse timestamp
    try:
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    except Exception:
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s', utc=True)
    df = df.sort_values('timestamp').set_index('timestamp')
    # Resample to desired timeframe
    rule = f'{timeframe_sec}s'
    ohlcv = df[['open','high','low','close','volume']].resample(rule).agg({
        'open':'first','high':'max','low':'min','close':'last','volume':'sum'
    }).dropna()
    return ohlcv


# ----------------------------- Strategy Rules ----------------------------- #

@dataclass
class StrategyParams:
    rsi_period: int = 14
    rsi_lower: float = 35.0
    rsi_upper: float = 65.0
    ema_fast: int = 9
    ema_slow: int = 21
    hold_bars: int = 5  # expiry horizon for binary-style outcome


class StrategyRules:
    @staticmethod
    def rsi(series: pd.Series, period: int) -> pd.Series:
        delta = series.diff()
        up = delta.clip(lower=0.0)
        down = -delta.clip(upper=0.0)
        roll_up = up.ewm(alpha=1/period, adjust=False).mean()
        roll_down = down.ewm(alpha=1/period, adjust=False).mean()
        rs = roll_up / (roll_down.replace(0, np.nan))
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50.0)

    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        return series.ewm(span=period, adjust=False).mean()

    @staticmethod
    def generate_signals(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
        out = df.copy()
        out['rsi'] = StrategyRules.rsi(out['close'], p.rsi_period)
        out['ema_fast'] = StrategyRules.ema(out['close'], p.ema_fast)
        out['ema_slow'] = StrategyRules.ema(out['close'], p.ema_slow)
        # Basic regime filter: trend alignment
        out['trend_up'] = out['ema_fast'] > out['ema_slow']
        # Entry conditions (binary-style):
        out['long_signal'] = (out['rsi'] > p.rsi_upper) & out['trend_up']
        out['short_signal'] = (out['rsi'] < p.rsi_lower) & (~out['trend_up'])
        return out


# ----------------------------- Risk Sizing ----------------------------- #

@dataclass
class RiskParams:
    risk_mode: str = 'fixed'  # 'fixed' | 'kelly' | 'vol_target'
    fixed_risk: float = 0.01  # fraction of equity per trade
    kelly_fraction: float = 0.25  # scale down full Kelly
    vol_target: float = 0.10  # annualized volatility target (for reference systems)


def kelly_fraction_from_stats(win_rate: float, payout: float) -> float:
    """Approximate Kelly for binary payoff with payout (e.g., 0.8 means 80%)."""
    b = payout
    p = win_rate
    q = 1 - p
    edge = (b * p - q)
    denom = b
    if denom <= 0:
        return 0.0
    f = max(0.0, edge / denom)
    return f


# ----------------------------- Backtester ----------------------------- #

@dataclass
class Trade:
    entry_idx: int
    direction: int  # +1 long, -1 short
    entry_price: float
    expiry_idx: int
    payout: float
    result: Optional[float] = None  # +payout or -1 (stake)


class BinaryBacktester:
    def __init__(self, df: pd.DataFrame, payout: float = 0.8, slippage: float = 0.0, latency_ms: int = 0):
        self.df = df
        self.payout = payout
        self.slippage = slippage
        self.latency_bars = max(0, int(round(latency_ms / 1000.0)))
        self.trades: List[Trade] = []

    def run(self, signals: pd.DataFrame, p: StrategyParams, r: RiskParams, seed: int = 42) -> Dict[str, float]:
        random.seed(seed)
        equity = 1_000.0
        peak_equity = equity
        max_dd = 0.0
        wins = 0
        losses = 0
        stakes: List[float] = []
        pnl_list: List[float] = []

        prices = signals['close'].values
        long_sig = signals['long_signal'].values
        short_sig = signals['short_signal'].values

        for i in range(len(signals)):
            # Sizing
            if r.risk_mode == 'fixed':
                stake = equity * r.fixed_risk
            elif r.risk_mode == 'kelly':
                # Use rolling empirical win rate estimate to modulate Kelly
                recent = pnl_list[-100:]
                if recent:
                    wr = sum(1 for x in recent if x > 0) / len(recent)
                else:
                    wr = 0.5
                f_kelly = kelly_fraction_from_stats(wr, self.payout)
                stake = equity * min(0.5, max(0.0, f_kelly * r.kelly_fraction))
            else:
                stake = equity * r.fixed_risk

            # Entry logic with latency and slippage
            if long_sig[i] or short_sig[i]:
                direction = 1 if long_sig[i] else -1
                entry_idx = min(i + self.latency_bars, len(signals) - 1)
                entry_price = prices[entry_idx] * (1 + self.slippage * direction)
                expiry_idx = min(entry_idx + p.hold_bars, len(signals) - 1)

                # Outcome at expiry
                exit_price = prices[expiry_idx]
                won = (exit_price > entry_price) if direction == 1 else (exit_price < entry_price)
                result = stake * (self.payout if won else -1.0)
                pnl_list.append(result)
                equity += result
                stakes.append(stake)

                if won:
                    wins += 1
                else:
                    losses += 1

                peak_equity = max(peak_equity, equity)
                dd = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0
                max_dd = max(max_dd, dd)

        num_trades = wins + losses
        win_rate = (wins / num_trades) if num_trades > 0 else 0.0
        avg_stake = float(np.mean(stakes)) if stakes else 0.0
        expectancy = float(np.mean(pnl_list)) if pnl_list else 0.0
        ret_total = (equity / 1000.0) - 1.0

        return {
            'trades': num_trades,
            'win_rate': win_rate,
            'max_drawdown': max_dd,
            'final_equity': equity,
            'total_return': ret_total,
            'avg_stake': avg_stake,
            'avg_trade_pnl': expectancy,
        }

    def monte_carlo(self, pnl_list: List[float], runs: int = 5000) -> Dict[str, float]:
        if not pnl_list:
            return {'p05': 0.0, 'p50': 0.0, 'p95': 0.0}
        sims = []
        for _ in range(runs):
            draws = np.random.choice(pnl_list, size=len(pnl_list), replace=True)
            sims.append(np.sum(draws))
        return {
            'p05': float(np.percentile(sims, 5)),
            'p50': float(np.percentile(sims, 50)),
            'p95': float(np.percentile(sims, 95)),
        }


# ----------------------------- Walk-Forward ----------------------------- #

def walk_forward(df: pd.DataFrame, base_params: StrategyParams, risk: RiskParams, kfolds: int = 4) -> Dict[str, float]:
    folds = np.array_split(df, kfolds)
    metrics: List[Dict[str, float]] = []
    for i in range(kfolds - 1):
        train = pd.concat(folds[:i+1])
        test = folds[i+1]
        # Signals
        sig_train = StrategyRules.generate_signals(train, base_params)
        sig_test = StrategyRules.generate_signals(test, base_params)

        bt_train = BinaryBacktester(train)
        bt_test = BinaryBacktester(test)
        _ = bt_train.run(sig_train, base_params, risk)
        res = bt_test.run(sig_test, base_params, risk)
        metrics.append(res)
    # Aggregate simple stats
    if not metrics:
        return {}
    out: Dict[str, float] = {}
    keys = metrics[0].keys()
    for k in keys:
        out[k] = float(np.mean([m[k] for m in metrics]))
    return out


# ----------------------------- Parameter Grid ----------------------------- #

def parameter_grid() -> List[StrategyParams]:
    grid: List[StrategyParams] = []
    for rsi_period in [8, 14, 21]:
        for rsi_lower, rsi_upper in [(30,70), (35,65), (40,60)]:
            for ema_fast in [5, 9, 12]:
                for ema_slow in [21, 26, 30]:
                    for hold_bars in [3, 5, 8]:
                        grid.append(StrategyParams(
                            rsi_period=rsi_period,
                            rsi_lower=float(rsi_lower),
                            rsi_upper=float(rsi_upper),
                            ema_fast=ema_fast,
                            ema_slow=ema_slow,
                            hold_bars=hold_bars,
                        ))
    return grid


# ----------------------------- CLI ----------------------------- #

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Backtest scaffold for binary/options-style strategies (research-first).')
    ap.add_argument('--data', type=str, required=True, help='CSV path with columns timestamp, open, high, low, close, volume')
    ap.add_argument('--timeframe', type=int, default=60, help='Bar timeframe in seconds (default 60)')
    ap.add_argument('--hold', type=int, default=5, help='Bars to hold until expiry (binary-style)')
    ap.add_argument('--payout', type=float, default=0.8, help='Payout ratio (e.g., 0.8 = 80%)')
    ap.add_argument('--slippage', type=float, default=0.0005, help='Proportional slippage per entry')
    ap.add_argument('--latency_ms', type=int, default=150, help='Assumed latency in milliseconds')
    ap.add_argument('--risk_mode', type=str, default='fixed', choices=['fixed','kelly','vol_target'])
    ap.add_argument('--fixed_risk', type=float, default=0.01, help='Fraction of equity per trade if fixed risk')
    ap.add_argument('--kelly_fraction', type=float, default=0.25, help='Scale factor on Kelly fraction')
    ap.add_argument('--grid', action='store_true', help='Run simple parameter grid search (in-sample)')
    return ap.parse_args()


def main():
    args = parse_args()
    df = load_data(args.data, args.timeframe)
    base_params = StrategyParams(hold_bars=int(args.hold))
    risk = RiskParams(risk_mode=args.risk_mode, fixed_risk=args.fixed_risk, kelly_fraction=args.kelly_fraction)

    if args.grid:
        best: Tuple[Optional[StrategyParams], float, Dict[str,float]] = (None, -1e9, {})
        for p in parameter_grid():
            sig = StrategyRules.generate_signals(df, p)
            bt = BinaryBacktester(df, payout=args.payout, slippage=args.slippage, latency_ms=args.latency_ms)
            res = bt.run(sig, p, risk)
            score = res['total_return'] - 0.5 * res['max_drawdown']  # simple penalized score
            if score > best[1]:
                best = (p, score, res)
        p, score, res = best
        print('Best params:', p)
        print('Metrics:', res)
    else:
        sig = StrategyRules.generate_signals(df, base_params)
        bt = BinaryBacktester(df, payout=args.payout, slippage=args.slippage, latency_ms=args.latency_ms)
        res = bt.run(sig, base_params, risk)
        print('In-sample metrics:', res)
        wfm = walk_forward(df, base_params, risk)
        print('Walk-forward averages:', wfm)

    print('\nDisclaimers: This is research code. Markets are risky; no guarantees. Use paper trading and risk controls.')


if __name__ == '__main__':
    main()



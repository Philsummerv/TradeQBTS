import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class QBTSStrategyConfig:
    ticker: str = "QBTS"
    support_floor: float = 11.35
    stop_price: float = 11.10
    vix_max_threshold: float = 22.0
    rvol_min_mean_reversion: float = 1.3
    rvol_min_breakout: float = 2.2
    max_days_to_earnings: int = 2

class QBTSFeatureEngine:
    def __init__(self, data: pd.DataFrame):
        self.df = data

    def compute_technical_factors(self) -> pd.DataFrame:
        df = self.df.copy()
        
        # 1. Normalized ATR
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr_14'] = tr.rolling(window=14).mean()
        df['natr'] = (df['atr_14'] / df['close']) * 100.0

        # 2. Bollinger Band Z-Score and %B
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['std_20'] = df['close'].rolling(window=20).std()
        df['z_score'] = (df['close'] - df['sma_20']) / df['std_20']
        upper_band = df['sma_20'] + (2.0 * df['std_20'])
        lower_band = df['sma_20'] - (2.0 * df['std_20'])
        df['pct_b'] = (df['close'] - lower_band) / (upper_band - lower_band)

        # 3. Relative Volume (RVOL)
        df['vol_sma_20'] = df['volume'].rolling(window=20).mean()
        df['rvol'] = df['volume'] / df['vol_sma_20']

        # 4. On-Balance Volume (OBV)
        obv_direction = np.where(df['close'] > df['close'].shift(1), 1, 
                                 np.where(df['close'] < df['close'].shift(1), -1, 0))
        df['obv'] = (obv_direction * df['volume']).cumsum()

        return df

    @staticmethod
    def calculate_anchored_vwap(df: pd.DataFrame, anchor_idx: int) -> pd.Series:
        anchor_df = df.iloc[anchor_idx:].copy()
        pv = anchor_df['close'] * anchor_df['volume']
        avwap = pv.cumsum() / anchor_df['volume'].cumsum()
        return avwap

class QBTSExecutionAgent:
    def __init__(self, config: QBTSStrategyConfig):
        self.config = config

    def evaluate_entry(self, current_bar: Dict[str, Any], vix_value: float, days_to_earnings: int) -> str:
        # Check Global Regime Safety Gates
        if days_to_earnings <= self.config.max_days_to_earnings:
            return "HOLD_CASH_EARNINGS_RISK"
        if vix_value > self.config.vix_max_threshold:
            return "RESTRICT_LONG_HIGH_VOLATILITY"

        # Signal Logic A: 52-Week Support Mean Reversion
        near_floor = self.config.support_floor <= current_bar['close'] <= (self.config.support_floor * 1.04)
        oversold = current_bar['z_score'] <= -1.85 and current_bar['pct_b'] <= 0.05
        vol_confirmed = current_bar['rvol'] >= self.config.rvol_min_mean_reversion

        if near_floor and oversold and vol_confirmed:
            return "ENTER_LONG_MEAN_REVERSION"

        # Signal Logic B: Trend Breakout
        breakout = current_bar['close'] > current_bar['sma_20']
        expansion_vol = current_bar['rvol'] >= self.config.rvol_min_breakout

        if breakout and expansion_vol:
            return "ENTER_LONG_BREAKOUT"

        return "NO_SIGNAL"
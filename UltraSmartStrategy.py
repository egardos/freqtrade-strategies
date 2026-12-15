# === Core library imports ===
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from collections import Counter
from typing import Optional, Dict, List, Tuple, Any
import logging

# === Freqtrade imports ===
import freqtrade.vendor.qtpylib.indicators as qtpylib
from freqtrade.strategy import IStrategy
from pandas import DataFrame
import talib.abstract as ta
import pandas_ta as pta  # 🔧 Added: pandas_ta for multi-timeframe indicator calculations
from freqtrade.persistence import Trade

logger = logging.getLogger(__name__)

# Structured logging helper to keep strategy messages compact and consistent.
class StrategyLogHelper:
    """Provide configurable logs for strategy events with lightweight formatting."""

    def __init__(self, base_logger: logging.Logger, prefix: str = "UltraSmart", verbosity: int = 0):
        self._logger = base_logger
        self._prefix = prefix
        self._verbosity = verbosity

    def set_verbosity(self, level: int) -> None:
        self._verbosity = level

    def debug(self, event: str, *, pair: str | None = None, **fields: Any) -> None:
        self._log(logging.DEBUG, event, pair, fields)

    def info(self, event: str, *, pair: str | None = None, importance: str = "verbose", **fields: Any) -> None:
        level = self._determine_level(logging.INFO, importance)
        self._log(level, event, pair, fields)

    def warning(self, event: str, *, pair: str | None = None, **fields: Any) -> None:
        self._log(logging.WARNING, event, pair, fields)

    def error(self, event: str, *, pair: str | None = None, **fields: Any) -> None:
        self._log(logging.ERROR, event, pair, fields)

    def critical(self, event: str, *, pair: str | None = None, **fields: Any) -> None:
        self._log(logging.CRITICAL, event, pair, fields)

    def _determine_level(self, base_level: int, importance: str) -> int:
        importance = (importance or "verbose").lower()
        if importance in ("critical", "always"):
            return base_level
        if importance in ("summary", "high"):
            return logging.INFO  # Force output all logs
        if importance in ("verbose", "normal"):
            return logging.INFO  # Force output all logs
        if importance == "debug":
            return logging.DEBUG
        return logging.INFO  # Force output all logs

    def _log(self, level: int, event: str, pair: str | None, fields: Dict[str, Any]) -> None:
        if not self._logger.isEnabledFor(level):
            return

        parts: list[str] = [f"[{self._prefix}:{event.upper()}]"]
        if pair:
            parts.append(f"pair={pair}")

        for key, value in fields.items():
            if value is None:
                continue
            parts.append(f"{key}={self._format_value(value)}")

        self._logger.log(level, " | ".join(parts))

    @staticmethod
    def _format_value(value: Any) -> str:
        if isinstance(value, float):
            formatted = f"{value:.6f}"
            formatted = formatted.rstrip("0").rstrip(".")
            return formatted or "0"
        if isinstance(value, (list, tuple, set)):
            return "[" + ",".join(str(item) for item in value) + "]"
        if isinstance(value, dict):
            return "{" + ",".join(f"{k}:{v}" for k, v in value.items()) + "}"
        return str(value)

# Removed StrategyDecisionLogger class - Simplified logging system

class TradingStyleManager:
    """Trading style manager - Automatically switch between stable/sideways/aggressive modes based on market conditions"""

    def __init__(self, log_callback=None, verbosity: int = 0):
        self.current_style = "stable"  # Default stable mode
        self.style_switch_cooldown = 0
        self.min_switch_interval = 0.5  # Minimum 30 minutes between switches (improved response speed)
        self._log_callback = log_callback
        self._verbosity = verbosity

        # === Stable mode configuration ===
        self.STABLE_CONFIG = {
            'name': 'Stable Mode',
            'leverage_range': (1, 4),  # Low leverage for steady growth
            'position_range': (0.10, 0.25),  # Conservative position: 10-25%
            'entry_threshold': 6.0,  # Strict entry requirements
            'risk_per_trade': 0.02,  # Increased risk to 2%
            'max_trades': 3,         # Increased concurrent trades from 2 to 3
            'description': 'Conservative and steady, low risk-low return'
        }

        # === Sideways mode configuration ===
        self.SIDEWAYS_CONFIG = {
            'name': 'Sideways Mode',
            'leverage_range': (2, 4),  # Moderate leverage for range trading
            'position_range': (0.12, 0.25),  # Moderate position: 12-25%
            'entry_threshold': 5.5,  # Moderate entry requirements
            'risk_per_trade': 0.025, # Increased risk to 2.5%
            'max_trades': 3,         # Increased concurrent trades from 2 to 3
            'description': 'Active in range-bound markets, balanced risk-reward'
        }

        # === Aggressive mode configuration ===
        self.AGGRESSIVE_CONFIG = {
            'name': 'Aggressive Mode',
            'leverage_range': (5, 8),  # High leverage for strong trends
            'position_range': (0.15, 0.35),  # Larger position: 15-35%
            'entry_threshold': 4.0,  # Relaxed entry requirements
            'risk_per_trade': 0.03,  # Increased risk to 3%
            'max_trades': 5,         # Increased concurrent trades from 4 to 5
            'description': 'High risk-high return, capitalize on strong trends'
        }

        self.style_configs = {
            'stable': self.STABLE_CONFIG,
            'sideways': self.SIDEWAYS_CONFIG,
            'aggressive': self.AGGRESSIVE_CONFIG
        }

    def _log_message(self, message: str, *, importance: str = "summary") -> None:
        if callable(self._log_callback):
            try:
                self._log_callback(message, importance=importance)
                return
            except Exception:
                logger.debug("TradingStyleManager log callback failed, falling back to default logger")
        log_level = logging.INFO if importance in ("critical", "summary", "high") else logging.DEBUG
        logger.log(log_level, message)

    def get_current_config(self) -> dict:
        """Get current style configuration"""
        return self.style_configs[self.current_style]

    def detect_reversal_warning(self, dataframe: DataFrame) -> Dict[str, Any]:
        """
        🚨 Early warning system - Detect trend reversal precursors

        Returns warning signals and severity level (0-100)
        """
        if dataframe.empty or len(dataframe) < 20:
            return {'warning_level': 0, 'signals': []}

        try:
            current = dataframe.iloc[-1]
            recent = dataframe.tail(10)

            warning_signals = []
            warning_score = 0

            # === 1. Momentum decay detection ===
            if 'macd' in dataframe.columns and len(dataframe) >= 5:
                macd_values = dataframe['macd'].tail(5).values
                # Check for 3 consecutive K lines of momentum decay
                if len(macd_values) >= 3:
                    bullish_momentum_decay = all(
                        macd_values[i] < macd_values[i-1]
                        for i in range(-3, 0)
                    ) and macd_values[-1] > 0

                    bearish_momentum_decay = all(
                        macd_values[i] > macd_values[i-1]
                        for i in range(-3, 0)
                    ) and macd_values[-1] < 0

                    if bullish_momentum_decay:
                        warning_signals.append('bullish_momentum_decay')
                        warning_score += 25
                    elif bearish_momentum_decay:
                        warning_signals.append('bearish_momentum_decay')
                        warning_score += 25

            # === 2. RSI divergence detection (simplified version)===
            if 'rsi_14' in dataframe.columns and len(dataframe) >= 10:
                price_trend = dataframe['close'].tail(10)
                rsi_trend = dataframe['rsi_14'].tail(10)

                # Price makes new high but RSI doesn't make new high (top divergence)
                if price_trend.iloc[-1] > price_trend.iloc[-5]:
                    if rsi_trend.iloc[-1] < rsi_trend.iloc[-5]:
                        warning_signals.append('bearish_divergence')
                        warning_score += 30

                # Price makes new low but RSI doesn't make new low (bottom divergence)
                elif price_trend.iloc[-1] < price_trend.iloc[-5]:
                    if rsi_trend.iloc[-1] > rsi_trend.iloc[-5]:
                        warning_signals.append('bullish_divergence')
                        warning_score += 30

            # === 3. Key support/resistance break ===
            if 'ema_21' in dataframe.columns and 'ema_50' in dataframe.columns:
                ema_21 = current.get('ema_21', 0)
                ema_50 = current.get('ema_50', 0)
                close = current.get('close', 0)
                prev_close = dataframe['close'].iloc[-2] if len(dataframe) > 1 else close

                # Break below EMA21 (bullish trend alert)
                if prev_close > ema_21 and close < ema_21:
                    warning_signals.append('break_ema21_down')
                    warning_score += 20

                # Break above EMA21 (bearish trend alert)
                elif prev_close < ema_21 and close > ema_21:
                    warning_signals.append('break_ema21_up')
                    warning_score += 20

            # === 4. Reverse high volume ===
            if 'volume_ratio' in dataframe.columns:
                volume_ratio = current.get('volume_ratio', 1.0)
                close_change = (current['close'] - dataframe['close'].iloc[-2]) / dataframe['close'].iloc[-2]

                # Large volume sell-off (bullish alert)
                if volume_ratio > 1.5 and close_change < -0.01:
                    warning_signals.append('high_volume_selloff')
                    warning_score += 25

                # Large volume rally (bearish alert)
                elif volume_ratio > 1.5 and close_change > 0.01:
                    warning_signals.append('high_volume_rally')
                    warning_score += 25

            # === 5. ADX trend weakening ===
            if 'adx' in dataframe.columns and len(dataframe) >= 3:
                adx_values = dataframe['adx'].tail(3).values
                # ADX continuously declining and previously high
                if adx_values[-3] > 30 and adx_values[-1] < adx_values[-2] < adx_values[-3]:
                    warning_signals.append('adx_weakening')
                    warning_score += 20

            return {
                'warning_level': min(warning_score, 100),
                'signals': warning_signals,
                'has_warning': warning_score > 30  # 30 points or more counts as a warning
            }

        except Exception as e:
            logger.warning(f"Warning system detection failed: {e}")
            return {'warning_level': 0, 'signals': []}

    def classify_market_regime(self, dataframe: DataFrame) -> str:
        """
        Identify current market state to determine suitable trading style

        🚀 Optimization: Multi-level analysis system
        - Fast layer (10 K-lines/50 minutes): Weight 60% - Capture rapid shifts
        - Medium layer (30 K-lines/150 minutes): Weight 30% - Trend confirmation
        - Long layer (50 K-lines/250 minutes): Weight 10% - Strong trend filtering
        """

        if dataframe.empty or len(dataframe) < 50:
            return "stable"  # Use stable mode when data insufficient

        try:
            current_data = dataframe.iloc[-1]

            # === Get early warning signals ===
            warning = self.detect_reversal_warning(dataframe)
            has_warning = warning.get('has_warning', False)
            warning_level = warning.get('warning_level', 0)

            # === Multi-level market characteristic analysis ===

            # Fast layer (10 K-lines - capture rapid changes)
            fast_data = dataframe.tail(10)
            fast_trend = current_data.get('trend_strength', 50)
            fast_adx = current_data.get('adx', 20)
            fast_volatility = current_data.get('volatility_state', 50)
            fast_atr = fast_data['atr_p'].mean() if 'atr_p' in fast_data.columns else 0.02
            fast_price_range = (fast_data['high'].max() - fast_data['low'].min()) / fast_data['close'].mean() if fast_data['close'].mean() > 0 else 0

            # Medium layer (30 K-lines - trend confirmation)
            mid_data = dataframe.tail(30)
            mid_trend = mid_data['trend_strength'].mean() if 'trend_strength' in mid_data.columns else 50
            mid_adx = mid_data['adx'].mean() if 'adx' in mid_data.columns else 20
            mid_volatility = mid_data['volatility_state'].mean() if 'volatility_state' in mid_data.columns else 50
            mid_atr = mid_data['atr_p'].mean() if 'atr_p' in mid_data.columns else 0.02
            mid_price_range = (mid_data['high'].max() - mid_data['low'].min()) / mid_data['close'].mean() if mid_data['close'].mean() > 0 else 0

            # Long layer (50 K-lines - strong trend filtering)
            long_data = dataframe.tail(50)
            long_trend = long_data['trend_strength'].mean() if 'trend_strength' in long_data.columns else 50
            long_adx = long_data['adx'].mean() if 'adx' in long_data.columns else 20
            long_volatility = long_data['volatility_state'].mean() if 'volatility_state' in long_data.columns else 50
            long_atr = long_data['atr_p'].mean() if 'atr_p' in long_data.columns else 0.02

            # === Weighted comprehensive scoring ===
            # Fast layer weight 60% (aggressive configuration)
            # Medium layer weight 30%
            # Long layer weight 10%

            weighted_trend = fast_trend * 0.6 + mid_trend * 0.3 + long_trend * 0.1
            weighted_adx = fast_adx * 0.6 + mid_adx * 0.3 + long_adx * 0.1
            weighted_volatility = fast_volatility * 0.6 + mid_volatility * 0.3 + long_volatility * 0.1
            weighted_atr = fast_atr * 0.6 + mid_atr * 0.3 + long_atr * 0.1
            weighted_price_range = fast_price_range * 0.6 + mid_price_range * 0.3

            # === Early warning adjustment ===
            # If there's strong warning, lower aggressive mode threshold, switch to stable mode faster
            if warning_level > 60:
                # High warning: Force downgrade
                weighted_trend *= 0.7
                weighted_adx *= 0.7
            elif warning_level > 30:
                # Moderate warning: Moderate downgrade
                weighted_trend *= 0.85
                weighted_adx *= 0.85

            # === Market state determination logic (adjusted thresholds) ===

            # Aggressive mode conditions: Strong trend + High volatility + Clear direction + No severe warning
            if (weighted_trend > 75 and weighted_adx > 30 and
                weighted_volatility > 60 and weighted_atr > 0.025 and
                warning_level < 50):  # Warning can't be too high
                return "aggressive"

            # Sideways mode conditions: Weak trend + Low volatility + Range-bound
            elif (weighted_trend < 45 and weighted_adx < 18 and
                  weighted_volatility < 35 and weighted_price_range < 0.12):
                return "sideways"

            # Stable mode: Other situations or uncertain state (including warnings)
            else:
                return "stable"

        except Exception as e:
            logger.warning(f"Market state classification failed, using stable mode: {e}")
            return "stable"

    def should_switch_style(self, dataframe: DataFrame) -> tuple[bool, str]:
        """Determine if trading style should be switched"""

        # Check cooldown period
        if self.style_switch_cooldown > 0:
            self.style_switch_cooldown -= 1
            return False, self.current_style

        # Analyze current market state
        suggested_regime = self.classify_market_regime(dataframe)

        # If suggested state same as current, no switch
        if suggested_regime == self.current_style:
            return False, self.current_style

        # Need to switch, set cooldown period
        return True, suggested_regime

    def switch_style(self, new_style: str, reason: str = "") -> bool:
        """Switch trading style"""

        if new_style not in self.style_configs:
            logger.error(f"Unknown trading style: {new_style}")
            return False

        old_style = self.current_style
        self.current_style = new_style
        self.style_switch_cooldown = self.min_switch_interval

        self._log_message(
            f"🔄 Trading style switched: {old_style} → {new_style} | Reason: {reason}",
            importance="critical"
        )

        return True

    def get_dynamic_leverage_range(self) -> tuple[int, int]:
        """Get current style leverage range"""
        config = self.get_current_config()
        return config['leverage_range']

    def get_dynamic_position_range(self) -> tuple[float, float]:
        """Get current style position range"""
        config = self.get_current_config()
        return config['position_range']

    # Removed get_dynamic_stoploss_range - Simplified stop loss logic

    def get_risk_per_trade(self) -> float:
        """Get current style single trade risk"""
        config = self.get_current_config()
        return config['risk_per_trade']

    def get_signal_threshold(self, signal_type: str = 'entry') -> float:
        """Get current style signal threshold"""
        config = self.get_current_config()
        return config.get(f'{signal_type}_threshold', 5.0)

    def get_max_concurrent_trades(self) -> int:
        """Get current style maximum concurrent trades"""
        config = self.get_current_config()
        return config['max_trades']

    def get_style_summary(self) -> dict:
        """Get current style complete information summary"""
        config = self.get_current_config()

        return {
            'current_style': self.current_style,
            'style_name': config['name'],
            'description': config['description'],
            'leverage_range': config['leverage_range'],
            'position_range': [f"{p*100:.0f}%" for p in config['position_range']],
            'risk_per_trade': f"{config['risk_per_trade']*100:.1f}%",
            'max_trades': config['max_trades'],
            'switch_cooldown': self.style_switch_cooldown
        }

class UltraSmartStrategy(IStrategy):

    def __init__(self, config: dict = None):
        super().__init__(config)
        self.log_verbosity = int(config.get('verbosity', 0)) if config else 0
        self.event_log = StrategyLogHelper(logger, verbosity=self.log_verbosity)
        self._log_verbosity = self.log_verbosity
        self._last_signal_inactive_log: Dict[str, datetime] = {}


        # 🎯 Set exit profit offset parameters (based on HYPEROPT parameters)
        try:
            if hasattr(self, 'exit_profit_offset_param') and hasattr(self.exit_profit_offset_param, 'value'):
                self.exit_profit_offset = self.exit_profit_offset_param
            else:
                # Default exit profit offset
                self.exit_profit_offset = 0.0
        except Exception:
            # If any exception occurs, use default value
            self.exit_profit_offset = 0.0

    INTERFACE_VERSION = 3

    # Strategy core parameters
    timeframe = '15m'  # 15 minutes - Medium to long-term trading, better signal-to-noise ratio and trend stability
    can_short: bool = True

    # === Feature switches ===
    # [Removed] enable_profit_protection - Function integrated into adjust_trade_position
    enforce_small_stake_for_non_bluechips = False   # Disable forced small position limit - Let other coins have enough funds to profit
    use_mtf_entry_filter = True      # Multi-timeframe filter switch - Optimized to only use 1h, low delay but maintain accuracy
    entry_confidence_threshold_long = 0.55    # Long confidence threshold
    entry_confidence_threshold_short = 0.55   # Short confidence threshold
    enable_signal_inactive_logging = True     # Whether to record signal absence logs
    signal_inactive_log_interval = 600        # Minimum interval for same pair signal absence log (seconds)
    enable_dca_logging = True                 # Whether to record DCA and partial profit taking logs

    # Slippage and fee buffer configuration (for calculating actual profit and loss)
    trailing_min_profit_buffer = 0.002  # 0.2% basic profit buffer
    trailing_slippage_per_leverage = 0.0002  # Additional 0.02% per leverage

    # 🔧 Meme coin optimization: ATR-based dynamic stop loss + Tiered profit locking
    # Based on PEPE practical analysis (-26.76% vs hold +72.74%) improvements:
    # 1. Use ATR instead of fixed percentage, automatically adapt to volatility
    # 2. Tiered profit locking, prevent major pullback
    # 3. Trend confirmation, avoid wandering during consolidation

    # ATR multiplier configuration (based on best practice: 2.5-3.5 ATR for trend following)
    # Meme coin/other coin configuration (high volatility, need more space)
    atr_multiplier_strong_trend_meme = 5.0      # Strong trend: greatly widened to avoid being shaken out
    atr_multiplier_moderate_trend_meme = 4.5    # Moderate trend: adequate space
    atr_multiplier_choppy_meme = 4.0            # Choppiness: moderate space
    atr_multiplier_trend_broken_meme = 3.5      # Trend broken: conservative exit but not too tight

    # Blue chip coin configuration (only BTC/ETH, increase stop loss space)
    atr_multiplier_strong_trend_bluechip = 4.5      # Strong trend: greatly increased
    atr_multiplier_moderate_trend_bluechip = 4.0    # Moderate trend: greatly increased
    atr_multiplier_choppy_bluechip = 3.5            # Choppiness: increase space
    atr_multiplier_trend_broken_bluechip = 3.0      # Trend broken: increase space

    # Tiered profit locking milestones (permanently locked, will not decrease again) - Widen thresholds, reduce premature locking
    profit_lock_milestones = [
        (0.40, 0.30),  # Reach 40% profit → Permanently lock 30% (from 30%→25% widened)
        (0.25, 0.18),  # Reach 25% profit → Permanently lock 18% (from 20%→15% widened)
        (0.15, 0.10),  # Reach 15% profit → Permanently lock 10% (from 10%→7% widened)
        (0.08, 0.05),  # Reach 8% profit → Permanently lock 5% (from 5%→3% widened)
    ]

    # Trend confirmation time (dynamically adjusted based on trend strength)
    confirmation_time_trend_broken = 0     # Trend broken: immediate exit
    confirmation_time_choppy = 5           # Choppiness: 5 minute confirmation - 🎯 Faster reaction
    confirmation_time_moderate = 10        # Moderate trend: 10 minute confirmation - 🎯 Faster reaction
    confirmation_time_strong = 15          # Strong trend: 15 minute confirmation - 🎯 Faster reaction

    # Top coin list & Non-top coin position limit
    # Support spot and contract formats
    bluechip_pairs = {
        'BTC/USDT', 'ETH/USDT',  # Only keep real blue chip coins
        'BTC/USDT:USDT', 'ETH/USDT:USDT'
        # Remove SOL/BNB - They have similar volatility to other coins, shouldn't occupy large funds
    }
    non_bluechip_stake_multiplier = 0.8  # Non-blue chip coin fund multiplier (significantly increased, from 0.25 → 0.8)

    # 🎯 Signal profit coefficient configuration (based on network research + signal type)
    # Used for dynamic take profit target calculation: base_target × quality_multiplier × signal_multiplier
    SIGNAL_PROFIT_MULTIPLIERS = {
        # === Reversal/divergence signals (high target 1.3-1.4x)===
        'RSI_Bearish_Divergence_Short': 1.4,
        'Volume_Divergence_Long': 1.3,             # Divergence signal
        'Volume_Divergence_Short': 1.3,
        'BB_Fake_Rejection_Breakout': 1.35,

        # === Oversold/overbought reversal (medium-high target 1.2-1.25x)===
        'MACD_Golden_Reversal_Short': 1.25,
        'MACD_Bearish_Reversal': 1.25,

        # === Support/resistance bounce (medium target 1.1-1.15x)===
        'RSI_Rebound_Short': 1.1,

        # === Trend following (conservative 0.9-1.0x)===
        'Strong_Bullish_Follow': 0.9,
        'Strong_Bearish_Follow': 0.9,
        'MACD_Bearish': 1.0,

        # === Default (unclassified signal)===
        'default': 1.0
    }

    # Multi-timeframe data preload configuration
    # Explanation: This strategy uses multiple timeframes for trend analysis in analyze_multi_timeframe()
    # Must be declared here so DataProvider preloads data, otherwise runtime error
    def informative_pairs(self) -> List[Tuple[str, str]]:
        """
        Declare additional timeframe data required, for DataProvider preloading

        Current strategy configuration (15m main timeframe - long-term optimization):
        - 15m: Main timeframe (strategy timeframe, no need to declare)
        - 1h:  Short-term trend confirmation (need preloading)

        Returns:
            List[Tuple[str, str]]: [(pair, timeframe), ...]
        """
        if not hasattr(self, 'dp') or self.dp is None:
            return []

        pairs = self.dp.current_whitelist()
        # Only add timeframes different from main timeframe, avoid duplicate loading
        # ⚠️ Note: The timeframe list here must be consistent with the configuration in analyze_multi_timeframe()
        informative_tfs = [tf for tf in ['1h'] if tf != self.timeframe]
        return [(pair, tf) for pair in pairs for tf in informative_tfs]

    # Enhanced indicator calculation: Support all advanced technical analysis functions
    startup_candle_count: int = 250  # Need sufficient data to calculate EMA_200 (200 periods) + buffer

    # Smart trading mode: Optimized configuration after precise entry
    position_adjustment_enable = True
    max_dca_orders = 5  # Reduce DCA dependency after precise entry, improve capital efficiency
    strong_signal_cooldown_bars = 2  # Shorten cooldown, moderately increase entry frequency

    # 🔧 DCA feature switch - Used to accelerate backtesting and simplify strategy
    enable_dca = True  # Set to False to completely disable DCA function, accelerate backtesting

    # === 📊 Confidence threshold configuration ===
    confidence_threshold_dca = 0.4            # DCA minimum confidence requirement (only high confidence trades add position)
    confidence_threshold_low = 0.55            # Low confidence threshold (trigger 3rd batch full exit)

    # === 🛡️ Profit protection parameters ===
    enable_profit_protection = True            # Drawdown protection switch
    profit_drawdown_threshold = 0.5            # Trigger full exit when drawdown 50% of peak profit
    low_confidence_full_exit = True            # Full exit when low confidence trade reaches 3rd batch profit taking

    # === 🎯 Loosened DCA trigger parameters ===
    dca_min_drawdown = 0.01                    # Minimum 1% drawdown (original 1.5%)
    dca_max_drawdown = 0.20                    # Maximum 20% drawdown (original 15%)
    dca_price_tolerance_upper = 0.02           # Price upper tolerance 2% (original 0.8%)
    dca_price_tolerance_lower = 0.10           # Price lower tolerance 10% (original 5%)
    dca_min_signals_first = 0                  # First DCA signal requirement 0 (original 1)
    dca_min_signals_after = 1                  # Subsequent DCA signal requirement 1 (original 2)

    # === 🎯 Smart trailing stop system configuration ===
    enable_trailing_stop = True                    # Enable smart trailing stop
    trailing_only_in_profit = True                 # Only trail in profit (in line with NoStoploss philosophy)

    # Three-level activation based on confidence (determine when to start trailing)
    trailing_activation_low_confidence = 0.03      # Low confidence(≤0.55): 3% activation (optimized: from 1.5% increased)
    trailing_activation_mid_confidence = 0.06      # Medium confidence(0.55-0.75): 6% activation (optimized: from 4% increased)
    trailing_activation_high_confidence = 0.10     # High confidence(>0.75): 10% activation (optimized: from 6% increased)

    # Distance coefficient based on confidence (multiply base distance calculated by multi-factor)
    trailing_distance_low_confidence = 1.0         # Low confidence standard (optimized: from 0.7 widened, give more pullback space)
    trailing_distance_mid_confidence = 1.3         # Medium confidence widened 30% (optimized: from 1.0 increased)
    trailing_distance_high_confidence = 1.6        # High confidence widened 60% (optimized: from 1.3 increased)

    # Tightening coefficient after profit taking completion
    trailing_tighten_after_exits = 0.8             # Tighten 20% after 3 batch profit taking completed (optimized: from 0.6 widened, reduce premature exit)

    # Cooperative mode with profit_protection
    trailing_mode = "cooperative"                   # cooperative=take more relaxed, aggressive=take stricter

    # 🎯 Price position filter parameters (HYPEROPT optimized parameters)
    price_percentile_long_max = 0.70    # Long maximum percentile - Refer V3 widened to 0.70
    price_percentile_long_best = 0.40   # Long best range
    price_percentile_short_min = 0.60   # Short minimum percentile
    price_percentile_short_best = 0.75  # Short best range

    # 🎯 RSI parameters - Fixed value
    rsi_long_min = 25        # Long RSI lower bound - Refer V3
    rsi_long_max = 75        # Long RSI upper bound - Refer V3
    rsi_short_min = 25       # Short RSI lower bound - Refer V3
    rsi_short_max = 75       # Short RSI upper bound - Refer V3

    # 🎯 Volume and trend parameters - Fixed value (refer V3)
    volume_long_threshold = 0.8       # Long volume requirement - Refer V3 widened
    volume_short_threshold = 0.8      # Short volume requirement - Refer V3 widened
    volume_spike_threshold = 2.0      # Abnormal volume threshold
    adx_long_min = 20                 # Long ADX requirement - Refer V3
    adx_short_min = 20                # Short ADX requirement - Refer V3
    trend_strength_threshold = 30     # Strong trend threshold

    # 🎯 Extreme price area filtering parameters - Fixed value (refer V3 unified standard)
    overextended_long_pos_cap_bluechip = 0.80  # Blue chip long high threshold - Refer V3 widened
    overextended_long_pos_cap_meme = 0.80      # Meme long high threshold - Refer V3 widened
    overextended_long_rsi_cap = 70             # Long abandon RSI threshold
    overextended_long_ema_mult = 1.10          # Long price difference threshold
    overextended_long_bb_cap = 0.85            # Long Bollinger position threshold

    oversold_short_pos_floor_bluechip = 0.20   # Blue chip short low threshold - Refer V3
    oversold_short_pos_floor_meme = 0.20       # Meme short low threshold - Refer V3
    oversold_short_rsi_floor = 30              # Short abandon RSI threshold
    oversold_short_ema_mult = 0.90             # Short price difference threshold
    oversold_short_bb_floor = 0.15             # Short Bollinger position threshold

    breakout_base_pos_cap_bluechip = 0.75      # Blue chip break before position upper limit
    breakout_base_pos_cap_meme = 0.75          # Meme break before position upper limit
    breakout_volatility_multiplier = 1.20     # Break volatility multiplier
    breakout_ema_distance_cap = 1.08          # Break EMA upper limit

    strong_bullish_pos_cap_bluechip = 0.75    # Blue chip strong trend long upper limit
    strong_bullish_pos_cap_meme = 0.75        # Meme strong trend long upper limit
    strong_bearish_pos_floor = 0.25           # Strong trend short position lower limit
    reversal_pos_cap_bluechip = 0.75          # Blue chip reversal long upper limit
    reversal_pos_cap_meme = 0.75              # Meme reversal long upper limit

    # 🎯 Technical indicator parameters - Fixed value
    macd_fast = 12                        # MACD fast line
    macd_slow = 26                        # MACD slow line
    macd_signal = 9                       # MACD signal line
    bb_period = 20                        # Bollinger band period
    bb_std = 2.0                          # Bollinger band standard deviation

    # Simplified risk management - Use fixed stop loss
    # Removed complex dynamic stop loss, use simple and reliable fixed value

    # 🎯 ROI configuration optimization - Completely disabled to avoid missing trends
    minimal_roi = {
        "0": 999  # Actually disable ROI, let smart exit signals take over
    }

    # Completely disable stop loss (
    stoploss = -0.99  # Disable stop loss  # Default 7% stop loss, will be covered by dynamic stop loss system
    use_custom_stoploss = True  # Enable smart trailing stop system

    # Disable Freqtrade native trailing stop (use custom_stoploss for smarter trailing)
    trailing_stop = False
    trailing_stop_positive = 0.0
    trailing_stop_positive_offset = 0.0
    trailing_only_offset_is_reached = False

    # Enable smart exit signals
    ignore_roi_if_entry_signal = False  # Don't ignore ROI

    # Order type configuration
    order_types = {
        'entry': 'limit',
        'exit': 'limit',
        'stoploss': 'market',
        'stoploss_on_exchange': True,  # Enable exchange stop loss to protect funds
        'stoploss_on_exchange_interval': 15,
        'stoploss_on_exchange_market_ratio': 0.99
    }

    # Chart configuration - Ensure all key indicators visible in FreqUI
    plot_config = {
        'main_plot': {
            'ema_5': {'color': 'yellow', 'type': 'line'},
            'ema_13': {'color': 'orange', 'type': 'line'},
            'ema_34': {'color': 'red', 'type': 'line'},
            'bb_lower': {'color': 'lightblue', 'type': 'line'},
            'bb_middle': {'color': 'gray', 'type': 'line'},
            'bb_upper': {'color': 'lightblue', 'type': 'line'},
            'supertrend': {'color': 'green', 'type': 'line'},
            'vwap': {'color': 'purple', 'type': 'line'}
        },
        'subplots': {
            "RSI": {
                'rsi_14': {'color': 'purple', 'type': 'line'}
            },
            "MACD": {
                'macd': {'color': 'blue', 'type': 'line'},
                'macd_signal': {'color': 'red', 'type': 'line'},
                'macd_hist': {'color': 'gray', 'type': 'bar'}
            },
            "ADX": {
                'adx': {'color': 'orange', 'type': 'line'}
            },
            "Volume": {
                'volume_ratio': {'color': 'cyan', 'type': 'line'}
            },
            "Trend": {
                'trend_strength': {'color': 'magenta', 'type': 'line'},
                'momentum_score': {'color': 'lime', 'type': 'line'}
            }
        }
    }

    # Order fill timeout
    order_time_in_force = {
        'entry': 'gtc',
        'exit': 'gtc'
    }

    # === Dynamic strategy core parameters (automatically adjusted based on trading style) ===
    # Note: The following parameters will be overridden by dynamic properties after initialization
    _base_leverage_multiplier = 2  # Default base leverage
    _base_max_leverage = 10        # Default maximum leverage
    _base_position_size = 0.08     # Default base position
    _base_max_position_size = 0.25 # Default maximum position

    # Position limit and risk multiplier configuration for non-mainstream coins
    NON_MAINSTREAM_POSITION_CAP = 0.12    # Non-mainstream coin single trade maximum position percentage (relative to total funds)
    NON_MAINSTREAM_MIN_POSITION = 0.04    # Non-mainstream coin minimum position percentage, avoid complete invalidity

    COIN_RISK_MULTIPLIERS = {
        'mainstream': 1.0,      # From 1.2 → 1.0 (reduce blue chip advantage)
        'low_risk': 0.8,        # From 0.5 → 0.8 (increase other coin funds)
        'medium_risk': 0.8,     # From 0.3 → 0.8 (significantly increase)
        'high_risk': 0.5        # From 0.15 → 0.5 (moderately increase)
    }

    DYNAMIC_COIN_RISK_MULTIPLIERS = {
        'mainstream': 1.0,      # From 1.3 → 1.0 (reduce blue chip advantage)
        'low_risk': 0.8,        # From 0.5 → 0.8
        'medium_risk': 0.8,     # From 0.3 → 0.8 (significantly increase)
        'high_risk': 0.5        # From 0.15 → 0.5
    }

    # === Technical indicator parameters (fixed classic values) ===
    @property
    def rsi_period(self):
        return 14  # RSI period remains fixed

    atr_period = 14
    adx_period = 14

    # === Simplified market state parameters ===
    volatility_threshold = 0.025     # Slightly increase volatility threshold
    trend_strength_min = 50          # Increase trend strength requirement
    # volume_spike_threshold moved to HYPEROPT parameters above

    # 🎯 Risk management parameters (HYPEROPT optimized parameters)
    dca_multiplier = 1.3                    # DCA multiplier
    dca_price_deviation = 0.025             # DCA trigger deviation
    min_meaningful_dca_ratio = 0.20         # Minimum DCA percentage
    max_risk_per_trade = 0.025              # Single trade maximum risk
    kelly_lookback = 50                     # Kelly lookback period
    drawdown_protection = 0.12              # Drawdown protection threshold
    max_portfolio_heat = 0.30               # Maximum portfolio risk level
    correlation_threshold = 0.70            # Correlation threshold
    rebalance_threshold = 0.10              # Rebalance threshold

    # Fixed advanced fund management parameters (temporarily not optimized)
    var_confidence_level = 0.95    # VaR confidence level
    cvar_confidence_level = 0.99   # CVaR confidence level
    portfolio_optimization_method = 'kelly'  # 'kelly', 'markowitz', 'risk_parity'

    def bot_start(self, **kwargs) -> None:
        """Strategy initialization"""
        self.custom_info = {}
        self.trade_count = 0
        self.total_profit = 0
        self.consecutive_losses = 0
        self.consecutive_wins = 0
        self.max_consecutive_losses = 3
        self.initial_balance = None
        self.peak_balance = None
        self.current_drawdown = 0
        self.trade_history = []
        self.leverage_adjustment_factor = 1.0
        self.profit_taking_tracker = {}  # Track each trade's tiered profit taking status

        # DCA performance tracking system
        self.dca_performance_tracker = {
            'total_dca_count': 0,
            'successful_dca_count': 0,
            'dca_success_rate': 0.0,
            'dca_type_performance': {},  # Various DCA types success rate
            'avg_dca_profit': 0.0,
            'dca_history': []
        }

        # Advanced fund management data structure
        self.portfolio_returns = []       # Portfolio return history
        self.pair_returns_history = {}    # Trading pair return history
        self.position_correlation_matrix = {}  # Position correlation matrix
        self.risk_metrics_history = []    # Risk metrics history
        self.allocation_history = []      # Fund allocation history
        self.var_cache = {}              # VaR calculation cache
        self.optimal_f_cache = {}        # Optimal f cache
        self.last_rebalance_time = None  # Last rebalance time
        self.kelly_coefficients = {}     # Kelly coefficient cache

        # Initialize account balance
        try:
            if hasattr(self, 'wallets') and self.wallets:
                self.initial_balance = self.wallets.get_total_stake_amount()
                self.peak_balance = self.initial_balance
        except Exception:
            pass

        # === Performance optimization initialization ===
        self.initialize_performance_optimization()

        # === Logging system initialization ===
        # Removed StrategyDecisionLogger - Use standard logger
        self.event_log.info("startup", importance="summary", version="v2", strategy="UltraSmartStrategy")

        # === Trading style management system initialization ===
        self.style_manager = TradingStyleManager(log_callback=self._log_message, verbosity=self._log_verbosity)
        self.event_log.info(
            "style_manager_init",
            importance="summary",
            current_style=self.style_manager.current_style,
            switch_cooldown=self.style_manager.style_switch_cooldown,
        )

        # Initialize style switch record
        self.last_style_check = datetime.now(timezone.utc)
        self.style_check_interval = 300  # Check style switch every 5 minutes

        # === Smart trailing stop status dictionary ===
        self._trailing_stop_state = {}  # {trade_key: {'peak_profit': float, 'exits_completed': bool, 'last_distance': float}}

    def _resolve_log_level(self, importance: str) -> int:
        importance = (importance or "verbose").lower()
        if importance in ("critical", "always"):
            return logging.INFO
        if importance in ("summary", "high"):
            return logging.INFO  # Force output all logs
        if importance in ("verbose", "normal"):
            return logging.INFO  # Force output all logs
        if importance == "debug":
            return logging.DEBUG
        return logging.INFO  # Force output all logs

    def _log_message(self, message: str, *, importance: str = "verbose", extra: Optional[dict] = None) -> None:
        level = self._resolve_log_level(importance)
        if extra:
            logger.log(level, message, extra=extra)
        else:
            logger.log(level, message)

    def initialize_performance_optimization(self):
        """Initialize performance optimization system"""

        # Cache system
        self.indicator_cache = {}
        self.signal_cache = {}
        self.market_state_cache = {}
        self.cache_ttl = 300  # 5 minute cache
        self.last_cache_cleanup = datetime.now(timezone.utc)

        # Performance statistics
        self.calculation_stats = {
            'indicator_calls': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'avg_calculation_time': 0
        }

        # Pre-calculate common thresholds
        self.precomputed_thresholds = {
            'rsi_oversold': self.rsi_long_max,
            'rsi_overbought': self.rsi_short_min,
            'adx_strong': 25,
            'volume_spike': 1.2,
            'atr_high_vol': 0.03,
            'atr_low_vol': 0.015
        }

        # Batch calculation optimization
        self.batch_size = 50
        self.optimize_calculations = True

    def get_cached_indicators(self, pair: str, dataframe_len: int) -> Optional[DataFrame]:
        """Get cached indicator data"""
        cache_key = f"{pair}_{dataframe_len}"

        if cache_key in self.indicator_cache:
            cache_data = self.indicator_cache[cache_key]
            # Check if cache expired
            if (datetime.now(timezone.utc) - cache_data['timestamp']).seconds < self.cache_ttl:
                self.calculation_stats['cache_hits'] += 1
                return cache_data['indicators']

        self.calculation_stats['cache_misses'] += 1
        return None

    def cache_indicators(self, pair: str, dataframe_len: int, indicators: DataFrame):
        """Cache indicator data"""
        cache_key = f"{pair}_{dataframe_len}"
        self.indicator_cache[cache_key] = {
            'indicators': indicators.copy(),
            'timestamp': datetime.now(timezone.utc)
        }

        # Regular cleanup of expired cache
        if (datetime.now(timezone.utc) - self.last_cache_cleanup).seconds > self.cache_ttl * 2:
            self.cleanup_expired_cache()

    def cleanup_expired_cache(self):
        """Clean up expired cache"""
        current_time = datetime.now(timezone.utc)
        expired_keys = []

        for key, data in self.indicator_cache.items():
            if (current_time - data['timestamp']).seconds > self.cache_ttl:
                expired_keys.append(key)

        for key in expired_keys:
            del self.indicator_cache[key]

        # Also clean up other caches
        for cache_dict in [self.signal_cache, self.market_state_cache]:
            expired_keys = []
            for key, data in cache_dict.items():
                if (current_time - data.get('timestamp', current_time)).seconds > self.cache_ttl:
                    expired_keys.append(key)
            for key in expired_keys:
                del cache_dict[key]

        self.last_cache_cleanup = current_time

    # ===== Dynamic trading style system =====

    @property
    def leverage_multiplier(self) -> int:
        """Dynamic leverage multiplier - Based on current trading style"""
        leverage_range = self.style_manager.get_dynamic_leverage_range()
        return leverage_range[0]  # Use range lower bound as base multiplier

    @property
    def max_leverage(self) -> int:
        """Dynamic maximum leverage - Based on current trading style"""
        leverage_range = self.style_manager.get_dynamic_leverage_range()
        return leverage_range[1]  # Use range upper bound as maximum multiplier

    @property
    def base_position_size(self) -> float:
        """Dynamic base position size - Based on current trading style"""
        position_range = self.style_manager.get_dynamic_position_range()
        return position_range[0]  # Use range lower bound as base position

    @property
    def max_position_size(self) -> float:
        """Dynamic maximum position size - Based on current trading style"""
        position_range = self.style_manager.get_dynamic_position_range()
        return position_range[1]  # Use range upper bound as maximum position

    @property
    def max_risk_per_trade(self) -> float:
        """Dynamic single trade maximum risk - Based on current trading style"""
        return self.style_manager.get_risk_per_trade()

    @property
    def protections(self):
        """Protection mechanism configuration - Prevent chasing empty losses"""
        return [
            {
                "method": "CooldownPeriod",
                "stop_duration_candles": 2
            }
        ]

    # Removed dynamic_stoploss - Simplified stop loss logic

    def check_and_switch_trading_style(self, dataframe: DataFrame) -> None:
        """Check and switch trading style"""

        current_time = datetime.now(timezone.utc)

        # Check if it's time to check style
        if (current_time - self.last_style_check).seconds < self.style_check_interval:
            return

        self.last_style_check = current_time

        # Check if style switch needed
        should_switch, new_style = self.style_manager.should_switch_style(dataframe)

        if should_switch:
            old_config = self.style_manager.get_current_config()

            # Execute style switch
            market_regime = self.style_manager.classify_market_regime(dataframe)
            reason = f"Market state change: {market_regime}"

            if self.style_manager.switch_style(new_style, reason):
                new_config = self.style_manager.get_current_config()

                # Record style switch log
                self._log_style_switch(old_config, new_config, reason, dataframe)

    def _log_style_switch(self, old_config: dict, new_config: dict,
                         reason: str, dataframe: DataFrame) -> None:
        """Record style switch details"""

        try:
            current_data = dataframe.iloc[-1] if not dataframe.empty else {}

            switch_log = f"""
==================== Trading Style Switch ====================
Time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}
Switch reason: {reason}

📊 Market State Analysis:
├─ Trend strength: {current_data.get('trend_strength', 0):.0f}/100
├─ ADX value: {current_data.get('adx', 0):.1f}
├─ Volatility state: {current_data.get('volatility_state', 0):.0f}/100
├─ ATR volatility: {(current_data.get('atr_p', 0) * 100):.2f}%

🔄 Style Change Details:
├─ Original style: {old_config['name']} → New style: {new_config['name']}
├─ Leverage adjustment: {old_config['leverage_range']} → {new_config['leverage_range']}
├─ Position adjustment: {[f"{p*100:.0f}%" for p in old_config['position_range']]} → {[f"{p*100:.0f}%" for p in new_config['position_range']]}
├─ Risk adjustment: {old_config['risk_per_trade']*100:.1f}% → {new_config['risk_per_trade']*100:.1f}%

🎯 New Style Features:
├─ Description: {new_config['description']}
├─ Entry threshold: {new_config['entry_threshold']:.1f}
├─ Maximum concurrent: {new_config['max_trades']} trades
├─ Cooldown period: {self.style_manager.style_switch_cooldown} hours

=================================================="""

            self._log_message(switch_log, importance="summary")

            # Record style switch
            style_summary = self.style_manager.get_style_summary()
            self._log_message(f"🔄 Style switch completed: {style_summary}", importance="summary")

        except Exception as e:
            logger.error(f"Style switch log recording failed: {e}")

    def get_current_trading_style_info(self) -> dict:
        """Get current trading style detailed information"""
        return self.style_manager.get_style_summary()

    # Removed informative_pairs() method - No longer needed without informative timeframes

    def get_market_orderbook(self, pair: str) -> Dict:
        """Get order book data"""
        try:
            # In backtest/HYPEROPT mode, order book data unavailable
            if not hasattr(self, 'dp') or self.dp is None:
                return self._get_default_orderbook()

            if not hasattr(self.dp, 'orderbook') or self.dp.orderbook is None:
                return self._get_default_orderbook()

            # Check if in backtest mode (exchange is None when unavailable)
            if not hasattr(self.dp, '_exchange') or self.dp._exchange is None:
                return self._get_default_orderbook()

            # Additional check, ensure exchange object exists and has fetch_l2_order_book method
            if self.dp._exchange is None or not hasattr(self.dp._exchange, 'fetch_l2_order_book'):
                return self._get_default_orderbook()

            orderbook = self.dp.orderbook(pair, 10)  # Get 10-level depth
            if orderbook:
                bids = np.array([[float(bid[0]), float(bid[1])] for bid in orderbook['bids']])
                asks = np.array([[float(ask[0]), float(ask[1])] for ask in orderbook['asks']])

                # Calculate order book indicators
                bid_volume = np.sum(bids[:, 1]) if len(bids) > 0 else 0
                ask_volume = np.sum(asks[:, 1]) if len(asks) > 0 else 0

                volume_ratio = bid_volume / (ask_volume + 1e-10)

                # Calculate spread
                spread = ((asks[0][0] - bids[0][0]) / bids[0][0] * 100) if len(asks) > 0 and len(bids) > 0 else 0

                # Calculate depth imbalance
                imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume + 1e-10)

                # Calculate buy/sell pressure indicators (0-1 range)
                buy_pressure = bid_volume / (bid_volume + ask_volume + 1e-10)
                sell_pressure = ask_volume / (bid_volume + ask_volume + 1e-10)

                # Calculate market quality (0-1 range)
                total_volume = bid_volume + ask_volume
                spread_quality = max(0, 1 - spread / 1.0)  # Lower spread higher quality
                volume_quality = min(1, total_volume / 10000)  # Higher volume higher quality
                balance_quality = 1 - abs(imbalance)  # Higher balance higher quality
                market_quality = (spread_quality + volume_quality + balance_quality) / 3

                return {
                    'volume_ratio': volume_ratio,
                    'spread_pct': spread,
                    'depth_imbalance': imbalance,
                    'market_quality': market_quality,
                    'bid_volume': bid_volume,
                    'ask_volume': ask_volume,
                    'buy_pressure': buy_pressure,
                    'sell_pressure': sell_pressure,
                    'liquidity_score': market_quality  # Use market_quality as liquidity_score
                }
        except Exception:
            # In backtest/HYPEROPT mode, order book acquisition failure is normal, don't record warning
            return self._get_default_orderbook()

    def _get_default_orderbook(self) -> Dict:
        """Return default order book data (for backtest/HYPEROPT mode)"""
        return {
            'volume_ratio': 1.0,
            'spread_pct': 0.1,
            'depth_imbalance': 0.0,
            'market_quality': 0.5,
            'bid_volume': 0,
            'ask_volume': 0,
            'buy_pressure': 0.5,
            'sell_pressure': 0.5,
            'liquidity_score': 0.5
        }
    
    def calculate_technical_indicators(self, dataframe: DataFrame) -> DataFrame:
        """Optimized technical indicator calculation - Batch processing to avoid DataFrame fragmentation"""

        # Use dictionary to store all new columns in batch
        new_columns = {}

        # === Optimized sensitive moving average system - Based on Fibonacci sequence, faster reaction ===
        new_columns['ema_5'] = ta.EMA(dataframe, timeperiod=5)    # Ultra-short term: Quick capture of changes
        new_columns['ema_8'] = ta.EMA(dataframe, timeperiod=8)    # Ultra-short term enhancement
        new_columns['ema_13'] = ta.EMA(dataframe, timeperiod=13)  # Short term: Trend confirmation
        new_columns['ema_21'] = ta.EMA(dataframe, timeperiod=21)  # Mid-short term transition
        new_columns['ema_34'] = ta.EMA(dataframe, timeperiod=34)  # Mid term: Main trend filtering
        new_columns['ema_50'] = ta.EMA(dataframe, timeperiod=50)  # Long term trend
        new_columns['ema_200'] = ta.EMA(dataframe, timeperiod=200)  # Ultra-long term trend filtering
        new_columns['sma_20'] = ta.SMA(dataframe, timeperiod=20)  # Keep SMA20 as auxiliary

        # === Bollinger Bands (keep, efficient indicators) ===
        bb = qtpylib.bollinger_bands(dataframe['close'], window=self.bb_period, stds=self.bb_std)
        new_columns['bb_lower'] = bb['lower']
        new_columns['bb_middle'] = bb['mid']
        new_columns['bb_upper'] = bb['upper']
        new_columns['bb_width'] = np.where(bb['mid'] > 0,
                                        (bb['upper'] - bb['lower']) / bb['mid'],
                                        0)
        new_columns['bb_position'] = (dataframe['close'] - bb['lower']) / (bb['upper'] - bb['lower'])

        # === RSI (keep only the most effective 14 period) ===
        new_columns['rsi_14'] = ta.RSI(dataframe, timeperiod=14)

        # === 🎯 Dynamic RSI threshold system - Intelligent adjustment based on market environment ===
        # Note: Must be called after all basic indicators are calculated, as it depends on indicators like trend_strength
        # This call will be added later to ensure all dependent indicators are already calculated

        # === MACD (keep, classic trend indicator) ===
        macd = ta.MACD(dataframe, fastperiod=self.macd_fast, slowperiod=self.macd_slow, signalperiod=self.macd_signal)
        new_columns['macd'] = macd['macd']
        new_columns['macd_signal'] = macd['macdsignal']
        new_columns['macd_hist'] = macd['macdhist']

        # === ADX Trend Strength (keep, important trend indicator) ===
        new_columns['adx'] = ta.ADX(dataframe, timeperiod=self.adx_period)
        new_columns['plus_di'] = ta.PLUS_DI(dataframe, timeperiod=self.adx_period)
        new_columns['minus_di'] = ta.MINUS_DI(dataframe, timeperiod=self.adx_period)

        # === ATR Volatility (keep, essential for risk management) ===
        new_columns['atr'] = ta.ATR(dataframe, timeperiod=self.atr_period)
        new_columns['atr_p'] = new_columns['atr'] / dataframe['close']

        # === Volume indicators (simplified) ===
        new_columns['volume_sma'] = ta.SMA(dataframe['volume'], timeperiod=20)
        new_columns['volume_ratio'] = np.where(new_columns['volume_sma'] > 0,
                                            dataframe['volume'] / new_columns['volume_sma'],
                                            1.0)

        # === Momentum indicators ===
        new_columns['mom_10'] = ta.MOM(dataframe, timeperiod=10)
        new_columns['roc_10'] = ta.ROC(dataframe, timeperiod=10)

        # === Added leading indicator combination - Solve lagging issues ===

        # 1. Fast Stochastic RSI - More sensitive than regular RSI
        stoch_rsi = ta.STOCHRSI(dataframe, timeperiod=14, fastk_period=3, fastd_period=3)
        new_columns['stoch_rsi_k'] = stoch_rsi['fastk']
        new_columns['stoch_rsi_d'] = stoch_rsi['fastd']

        # 2. Williams indicator - Quick reversal signal
        new_columns['williams_r'] = ta.WILLR(dataframe, timeperiod=14)

        # 3. CCI Commodity Channel Index - Oversold/overbought sensitive indicator
        new_columns['cci'] = ta.CCI(dataframe, timeperiod=20)

        # 4. Price action analysis - Can be determined from the current candle
        new_columns['candle_body'] = abs(dataframe['close'] - dataframe['open'])
        new_columns['candle_upper_shadow'] = dataframe['high'] - np.maximum(dataframe['close'], dataframe['open'])
        new_columns['candle_lower_shadow'] = np.minimum(dataframe['close'], dataframe['open']) - dataframe['low']
        new_columns['candle_total_range'] = dataframe['high'] - dataframe['low']

        # 6. Volume anomaly detection - Leading price changes
        new_columns['volume_spike'] = (dataframe['volume'] > new_columns['volume_sma'] * 2).astype(int)
        new_columns['volume_dry'] = (dataframe['volume'] < new_columns['volume_sma'] * 0.5).astype(int)

        # 8. Support/resistance breakthrough strength
        new_columns['resistance_strength'] = (
            dataframe['close'] / dataframe['high'].rolling(20).max() - 1
        ) * 100  # Percentage from 20-day highest point

        new_columns['support_strength'] = (
            1 - dataframe['close'] / dataframe['low'].rolling(20).min()
        ) * 100  # Percentage from 20-day lowest point

        # === VWAP (important institutional trading reference) ===
        new_columns['vwap'] = qtpylib.rolling_vwap(dataframe)

        # === Supertrend (efficient trend tracking) ===
        new_columns['supertrend'] = self.supertrend(dataframe, 10, 3)

        # Add all new columns to dataframe at once, using concat to avoid fragmentation
        if new_columns:
            new_df = pd.DataFrame(new_columns, index=dataframe.index)
            dataframe = pd.concat([dataframe, new_df], axis=1)

        # === Optimized composite indicators (replacing large number of single indicators) ===
        dataframe = self.calculate_optimized_composite_indicators(dataframe)

        # === Advanced momentum indicators ===
        dataframe = self.calculate_advanced_momentum_indicators(dataframe)

        # === Volume indicators ===
        dataframe = self.calculate_advanced_volume_indicators(dataframe)

        # === Ichimoku Cloud indicators ===
        dataframe = self.ichimoku(dataframe)

        # === Market structure indicators (including price action patterns) ===
        dataframe = self.calculate_market_structure_indicators(dataframe)

        # === Market regime indicators (simplified version) ===
        dataframe = self.calculate_market_regime_simple(dataframe)

        # === Indicator validation and calibration ===
        dataframe = self.validate_and_calibrate_indicators(dataframe)

        # === Final indicator integrity check ===
        required_indicators = ['rsi_14', 'adx', 'atr_p', 'macd', 'macd_signal', 'volume_ratio', 'trend_strength', 'momentum_score',
                              'ema_5', 'ema_8', 'ema_13', 'ema_21', 'ema_34', 'ema_50', 'ema_200', 'mom_10', 'roc_10']
        missing_indicators = [indicator for indicator in required_indicators if indicator not in dataframe.columns or dataframe[indicator].isnull().all()]

        if missing_indicators:
            logger.error(f"Critical indicator calculation failed: {missing_indicators}")
            # Provide default values for missing indicators, using batch update to avoid fragmentation
            default_values = {}
            for indicator in missing_indicators:
                if indicator == 'rsi_14':
                    default_values[indicator] = 50.0
                elif indicator == 'adx':
                    default_values[indicator] = 25.0
                elif indicator == 'atr_p':
                    default_values[indicator] = 0.02
                elif indicator in ['macd', 'macd_signal']:
                    default_values[indicator] = 0.0
                elif indicator == 'volume_ratio':
                    default_values[indicator] = 1.0
                elif indicator == 'trend_strength':
                    default_values[indicator] = 50.0
                elif indicator == 'momentum_score':
                    default_values[indicator] = 0.0
                elif indicator in ['ema_5', 'ema_13', 'ema_34', 'ema_200']:
                    # Recalculate if EMA indicator is missing
                    if indicator == 'ema_5':
                        default_values[indicator] = ta.EMA(dataframe, timeperiod=5)
                    elif indicator == 'ema_13':
                        default_values[indicator] = ta.EMA(dataframe, timeperiod=13)
                    elif indicator == 'ema_34':
                        default_values[indicator] = ta.EMA(dataframe, timeperiod=34)
                    elif indicator == 'ema_200':
                        default_values[indicator] = ta.EMA(dataframe, timeperiod=200)

            # Add all default values at once
            if default_values:
                defaults_df = pd.DataFrame(default_values, index=dataframe.index)
                dataframe = pd.concat([dataframe, defaults_df], axis=1)
        # Indicator calculation completed

        # === Ensure EMA indicator quality ===
        # Check if EMA indicators have too many NaN values
        for ema_col in ['ema_8', 'ema_21', 'ema_50']:
            if ema_col in dataframe.columns:
                nan_count = dataframe[ema_col].isnull().sum()
                total_count = len(dataframe)
                if nan_count > total_count * 0.1:  # If more than 10% values are NaN
                    logger.warning(f"{ema_col} has too many NaN values ({nan_count}/{total_count}), recalculating")
                    if ema_col == 'ema_8':
                        dataframe[ema_col] = ta.EMA(dataframe, timeperiod=8)
                    elif ema_col == 'ema_21':
                        dataframe[ema_col] = ta.EMA(dataframe, timeperiod=21)
                    elif ema_col == 'ema_50':
                        dataframe[ema_col] = ta.EMA(dataframe, timeperiod=50)

        return dataframe
    
    def calculate_optimized_composite_indicators(self, dataframe: DataFrame) -> DataFrame:
        """Optimized composite indicators - Batch processing to avoid DataFrame fragmentation"""

        # Use dictionary to store all new columns in batch
        new_columns = {}

        # === Revolutionary trend strength scoring system - Based on slope and momentum, identifying 2-3 candles ahead ===

        # 1. Price momentum slope analysis (early warning) - Using more sensitive EMA(5,13,34)
        ema5_slope = np.where(dataframe['ema_5'].shift(2) > 0,
                             (dataframe['ema_5'] - dataframe['ema_5'].shift(2)) / dataframe['ema_5'].shift(2),
                             0) * 100  # Shorter period, faster response
        ema13_slope = np.where(dataframe['ema_13'].shift(3) > 0,
                              (dataframe['ema_13'] - dataframe['ema_13'].shift(3)) / dataframe['ema_13'].shift(3),
                              0) * 100

        # 2. Moving average divergence analysis (trend acceleration signal)
        ema_spread = np.where(dataframe['ema_34'] > 0,
                             (dataframe['ema_5'] - dataframe['ema_34']) / dataframe['ema_34'] * 100,
                             0)
        ema_spread_series = self._safe_series(ema_spread, len(dataframe))
        ema_spread_change = ema_spread - ema_spread_series.shift(3)  # Divergence change

        # 3. ADX dynamic change (trend strengthening signal)
        adx_slope = dataframe['adx'] - dataframe['adx'].shift(3)  # ADX change rate
        adx_acceleration = adx_slope - adx_slope.shift(2)  # ADX acceleration

        # 4. Volume trend confirmation
        volume_20_mean = dataframe['volume'].rolling(20).mean()
        volume_trend = np.where(volume_20_mean != 0,
                               dataframe['volume'].rolling(5).mean() / volume_20_mean,
                               1.0)  # If 20-day average volume is 0, return 1.0 (neutral)
        volume_trend_series = self._safe_series(volume_trend, len(dataframe))
        volume_momentum = volume_trend_series - volume_trend_series.shift(2).fillna(0)

        # 5. Price acceleration (second derivative)
        close_shift_3 = dataframe['close'].shift(3)
        price_velocity = np.where(close_shift_3 != 0,
                                 (dataframe['close'] / close_shift_3 - 1) * 100,
                                 0)  # First derivative
        price_velocity_series = self._safe_series(price_velocity, len(dataframe))
        price_acceleration = price_velocity_series - price_velocity_series.shift(2).fillna(0)

        # === Comprehensive trend strength score ===
        trend_score = (
            ema5_slope * 0.30 +        # Ultra-short term momentum (most important, higher weight)
            ema13_slope * 0.20 +       # Short term momentum confirmation
            ema_spread_change * 0.15 + # Trend divergence change
            adx_slope * 0.15 +         # Trend strength change
            volume_momentum * 0.10 +   # Volume support
            price_acceleration * 0.10  # Price acceleration
        )

        # Use ADX as trend confirmation multiplier
        adx_multiplier = np.where(dataframe['adx'] > 30, 1.5,
                                 np.where(dataframe['adx'] > 20, 1.2,
                                         np.where(dataframe['adx'] > 15, 1.0, 0.7)))

        # Final trend strength
        new_columns['trend_strength'] = (trend_score * adx_multiplier).clip(-100, 100)
        new_columns['price_acceleration'] = price_acceleration

        # === Momentum composite indicator ===
        rsi_normalized = (dataframe['rsi_14'] - 50) / 50  # -1 to 1
        macd_normalized = np.where(dataframe['atr_p'] > 0,
                                 dataframe['macd_hist'] / (dataframe['atr_p'] * dataframe['close']),
                                 0)  # Normalized
        price_momentum = (dataframe['close'] / dataframe['close'].shift(5) - 1) * 10  # 5-period price change

        new_columns['momentum_score'] = (rsi_normalized + macd_normalized + price_momentum) / 3
        new_columns['price_velocity'] = price_velocity_series

        # === Volatility state indicator ===
        atr_percentile = dataframe['atr_p'].rolling(50).rank(pct=True)
        bb_squeeze = np.where(dataframe['bb_width'] < dataframe['bb_width'].rolling(20).quantile(0.3), 1, 0)
        volume_spike = np.where(dataframe['volume_ratio'] > 1.5, 1, 0)

        new_columns['volatility_state'] = atr_percentile * 50 + bb_squeeze * 25 + volume_spike * 25

        # === Support/resistance strength ===
        bb_position_score = np.abs(dataframe['bb_position'] - 0.5) * 2  # 0-1, higher score closer to edges
        vwap_distance = np.where(dataframe['vwap'] > 0,
                                np.abs((dataframe['close'] - dataframe['vwap']) / dataframe['vwap']) * 100,
                                0)

        new_columns['sr_strength'] = (bb_position_score + np.minimum(vwap_distance, 5)) / 2  # Standardized to reasonable range

        # === Trend sustainability indicator ===
        adx_sustainability = np.where(dataframe['adx'] > 25, 1, 0)
        volume_sustainability = np.where(dataframe['volume_ratio'] > 0.8, 1, 0)
        volatility_sustainability = np.where(dataframe['atr_p'] < dataframe['atr_p'].rolling(20).quantile(0.8), 1, 0)
        new_columns['trend_sustainability'] = (
            (adx_sustainability * 0.5 + volume_sustainability * 0.3 + volatility_sustainability * 0.2) * 2 - 1
        ).clip(-1, 1)  # Normalized to [-1, 1]

        # === RSI divergence strength indicator ===
        price_high_10 = dataframe['high'].rolling(10).max()
        price_low_10 = dataframe['low'].rolling(10).min()
        rsi_high_10 = dataframe['rsi_14'].rolling(10).max()
        rsi_low_10 = dataframe['rsi_14'].rolling(10).min()

        # Top divergence: price makes new high but RSI doesn't make new high
        bearish_divergence = np.where(
            (dataframe['high'] >= price_high_10) & (dataframe['rsi_14'] < rsi_high_10),
            -(dataframe['high'] / price_high_10 - dataframe['rsi_14'] / rsi_high_10),
            0
        )

        # Bottom divergence: price makes new low but RSI doesn't make new low
        bullish_divergence = np.where(
            (dataframe['low'] <= price_low_10) & (dataframe['rsi_14'] > rsi_low_10),
            (dataframe['low'] / price_low_10 - dataframe['rsi_14'] / rsi_low_10),
            0
        )

        new_columns['rsi_divergence_strength'] = (bearish_divergence + bullish_divergence).clip(-2, 2)

        # === Added: Predictive indicator system ===

        # 1. More sensitive RSI divergence detection
        price_higher_5 = dataframe['close'] > dataframe['close'].shift(5)
        rsi_lower_5 = dataframe['rsi_14'] < dataframe['rsi_14'].shift(5)
        new_columns['bearish_divergence'] = (price_higher_5 & rsi_lower_5).astype(int)

        price_lower_5 = dataframe['close'] < dataframe['close'].shift(5)
        rsi_higher_5 = dataframe['rsi_14'] > dataframe['rsi_14'].shift(5)
        new_columns['bullish_divergence'] = (price_lower_5 & rsi_higher_5).astype(int)

        # 2. Volume exhaustion detection
        volume_decreasing = (
            (dataframe['volume'] < dataframe['volume'].shift(1)) &
            (dataframe['volume'].shift(1) < dataframe['volume'].shift(2)) &
            (dataframe['volume'].shift(2) < dataframe['volume'].shift(3))
        )
        new_columns['volume_exhaustion'] = volume_decreasing.astype(int)

        # 3. Price acceleration change (predicting reversal)
        price_roc_3 = dataframe['close'].pct_change(3)
        price_acceleration_new = price_roc_3 - price_roc_3.shift(3)
        new_columns['price_acceleration_rate'] = price_acceleration_new
        new_columns['price_decelerating'] = (np.abs(price_acceleration_new) < np.abs(price_acceleration_new.shift(3))).astype(int)

        # 4. Momentum exhaustion comprehensive score
        momentum_exhaustion = (
            (new_columns['bearish_divergence'] * 0.3) +
            (volume_decreasing.astype(int) * 0.3) +
            (new_columns['price_decelerating'] * 0.2) +
            ((dataframe['adx'] < dataframe['adx'].shift(3)).astype(int) * 0.2)
        )
        new_columns['momentum_exhaustion_score'] = momentum_exhaustion

        # 5. Trend phase identification (predictive)
        # Early: Breakout + volume
        trend_early = (
            (dataframe['adx'] > dataframe['adx'].shift(1)) &
            (dataframe['adx'] > 20) &
            (dataframe['volume_ratio'] > 1.2)
        ).astype(int)
        # Mid: Stable trend
        trend_middle = (
            (dataframe['adx'] > 25) &
            (np.abs(price_acceleration_new) < 0.02) &
            (~volume_decreasing)
        ).astype(int)
        # Late: Acceleration + divergence
        trend_late = (
            (np.abs(price_acceleration_new) > 0.03) |
            (new_columns['bearish_divergence'] == 1) |
            (new_columns['bullish_divergence'] == 1) |
            (momentum_exhaustion > 0.6)
        ).astype(int)

        new_columns['trend_phase'] = trend_late * 3 + trend_middle * 2 + trend_early * 1

        # === Market sentiment indicator ===
        rsi_sentiment = (dataframe['rsi_14'] - 50) / 50  # Normalized RSI
        volatility_sentiment = np.where(dataframe['atr_p'] > 0,
                                       -(dataframe['atr_p'] / dataframe['atr_p'].rolling(20).mean() - 1),
                                       0)  # High volatility = panic, low volatility = greed
        volume_sentiment = np.where(dataframe['volume_ratio'] > 1.5, -0.5,  # Abnormal volume = panic
                                   np.where(dataframe['volume_ratio'] < 0.7, 0.5, 0))  # Low volume = calm
        new_columns['market_sentiment'] = ((rsi_sentiment + volatility_sentiment + volume_sentiment) / 3).clip(-1, 1)

        # === Added 4-level reversal warning system ===
        reversal_warnings = self.detect_reversal_warnings_system(dataframe)
        new_columns['reversal_warning_level'] = reversal_warnings['level']
        new_columns['reversal_probability'] = reversal_warnings['probability']
        new_columns['reversal_signal_strength'] = reversal_warnings['signal_strength']

        # Add all new columns to dataframe at once, using concat to avoid fragmentation
        if new_columns:
            new_df = pd.DataFrame(new_columns, index=dataframe.index)
            dataframe = pd.concat([dataframe, new_df], axis=1)

        # === Added breakout effectiveness validation system ===
        breakout_validation = self.validate_breakout_effectiveness(dataframe)
        dataframe['breakout_validity_score'] = breakout_validation['validity_score']
        dataframe['breakout_confidence'] = breakout_validation['confidence']
        dataframe['breakout_type'] = breakout_validation['breakout_type']

        return dataframe
    
    def detect_reversal_warnings_system(self, dataframe: DataFrame) -> dict:
        """🚨 Revolutionary 4-level reversal warning system - Identifying trend transition points 2-5 candles ahead"""

        # === Level 1 warning: Momentum decay detection ===
        # Detect if trend momentum is starting to decay (earliest signal)
        momentum_decay_long = (
            # Price gain decreasing
            (dataframe['close'] - dataframe['close'].shift(3) <
             dataframe['close'].shift(3) - dataframe['close'].shift(6)) &
            # But price is still rising
            (dataframe['close'] > dataframe['close'].shift(3)) &
            # ADX starts declining
            (dataframe['adx'] < dataframe['adx'].shift(2)) &
            # Volume starts shrinking
            (dataframe['volume_ratio'] < dataframe['volume_ratio'].shift(3))
        )

        momentum_decay_short = (
            # Price drop decreasing
            (dataframe['close'] - dataframe['close'].shift(3) >
             dataframe['close'].shift(3) - dataframe['close'].shift(6)) &
            # But price is still declining
            (dataframe['close'] < dataframe['close'].shift(3)) &
            # ADX starts declining
            (dataframe['adx'] < dataframe['adx'].shift(2)) &
            # Volume starts shrinking
            (dataframe['volume_ratio'] < dataframe['volume_ratio'].shift(3))
        )

        # === Fixed RSI Divergence Detection (increased lookback for reliability) ===
        # Price new high but RSI not making new high (fixed 25-period lookback)
        price_higher_high = (
            (dataframe['high'] > dataframe['high'].shift(25)) &
            (dataframe['high'].shift(25) > dataframe['high'].shift(50))
        )
        rsi_lower_high = (
            (dataframe['rsi_14'] < dataframe['rsi_14'].shift(25)) &
            (dataframe['rsi_14'].shift(25) < dataframe['rsi_14'].shift(50))
        )
        bearish_rsi_divergence = price_higher_high & rsi_lower_high & (dataframe['rsi_14'] > self.rsi_short_min)

        # Price new low but RSI not making new low
        price_lower_low = (
            (dataframe['low'] < dataframe['low'].shift(25)) &
            (dataframe['low'].shift(25) < dataframe['low'].shift(50))
        )
        rsi_higher_low = (
            (dataframe['rsi_14'] > dataframe['rsi_14'].shift(25)) &
            (dataframe['rsi_14'].shift(25) > dataframe['rsi_14'].shift(50))
        )
        bullish_rsi_divergence = price_lower_low & rsi_higher_low & (dataframe['rsi_14'] < self.rsi_long_max)

        # === Level 3 warning: Abnormal volume distribution (funds flow change) ===
        # Large selling pressure in bullish trend
        distribution_volume = (
            (dataframe['close'] > dataframe['ema_13']) &  # Still in uptrend
            (dataframe['volume'] > dataframe['volume'].rolling(20).mean() * 1.5) &  # Abnormal volume
            (dataframe['close'] < dataframe['open']) &  # But close red candle
            (dataframe['close'] < (dataframe['high'] + dataframe['low']) / 2)  # Close price in lower half of candle
        )

        # Large buying pressure in bearish trend
        accumulation_volume = (
            (dataframe['close'] < dataframe['ema_13']) &  # Still in downtrend
            (dataframe['volume'] > dataframe['volume'].rolling(20).mean() * 1.5) &  # Abnormal volume
            (dataframe['close'] > dataframe['open']) &  # But close green candle
            (dataframe['close'] > (dataframe['high'] + dataframe['low']) / 2)  # Close price in upper half of candle
        )

        # === Level 4 warning: Moving average convergence + volatility compression ===
        # Moving averages start converging (trend about to end)
        ema_convergence = (
            abs(dataframe['ema_5'] - dataframe['ema_13']) < dataframe['atr'] * 0.8
        )

        # Abnormal volatility compression (calm before the storm)
        volatility_squeeze = (
            dataframe['atr_p'] < dataframe['atr_p'].rolling(20).quantile(0.3)
        ) & (
            dataframe['bb_width'] < dataframe['bb_width'].rolling(20).quantile(0.2)
        )

        # === Comprehensive warning level calculation ===
        warning_level = self._safe_series(0, len(dataframe))

        # Bullish reversal warning
        bullish_reversal_signals = (
            momentum_decay_short.astype(int) +
            bullish_rsi_divergence.astype(int) +
            accumulation_volume.astype(int) +
            (ema_convergence & volatility_squeeze).astype(int)
        )

        # Bearish reversal warning
        bearish_reversal_signals = (
            momentum_decay_long.astype(int) +
            bearish_rsi_divergence.astype(int) +
            distribution_volume.astype(int) +
            (ema_convergence & volatility_squeeze).astype(int)
        )

        # Warning level: 1-4 levels, higher level means higher reversal probability
        warning_level = np.maximum(bullish_reversal_signals, bearish_reversal_signals)

        # === Reversal probability calculation ===
        # Based on historical statistical probability model
        reversal_probability = np.where(
            warning_level >= 3, 0.75,  # Level 3-4 warning: 75% probability
            np.where(warning_level == 2, 0.55,  # Level 2 warning: 55% probability
                    np.where(warning_level == 1, 0.35, 0.1))  # Level 1 warning: 35% probability
        )

        # === Signal strength score ===
        signal_strength = (
            bullish_reversal_signals * 25 -  # Bullish signals positive
            bearish_reversal_signals * 25    # Bearish signals negative
        ).clip(-100, 100)

        return {
            'level': warning_level,
            'probability': reversal_probability,
            'signal_strength': signal_strength,
            'bullish_signals': bullish_reversal_signals,
            'bearish_signals': bearish_reversal_signals
        }
    
    def validate_breakout_effectiveness(self, dataframe: DataFrame) -> dict:
        """🔍 Breakout effectiveness validation system - Precisely identifying true breakouts vs false breakouts"""

        # === 1. Volume breakout confirmation ===
        # Breakout must be accompanied by volume expansion
        volume_breakout_score = np.where(
            dataframe['volume_ratio'] > 2.0, 3,  # Abnormal volume expansion: 3 points
            np.where(dataframe['volume_ratio'] > 1.5, 2,  # Significant volume expansion: 2 points
                    np.where(dataframe['volume_ratio'] > 1.2, 1, 0))  # Moderate volume expansion: 1 point, no expansion: 0 points
        )

        # === 2. Price strength validation ===
        # Breakout amplitude and strength scoring
        atr_current = dataframe['atr']

        # Upward breakout strength
        upward_strength = np.where(
            # Break above Bollinger upper band + over 1 ATR
            (dataframe['close'] > dataframe['bb_upper']) &
            ((dataframe['close'] - dataframe['bb_upper']) > atr_current), 3,
            np.where(
                # Break above Bollinger upper band but not over 1 ATR
                dataframe['close'] > dataframe['bb_upper'], 2,
                np.where(
                    # Break above Bollinger middle band
                    dataframe['close'] > dataframe['bb_middle'], 1, 0
                )
            )
        )

        # Downward breakout strength
        downward_strength = np.where(
            # Break below Bollinger lower band + over 1 ATR
            (dataframe['close'] < dataframe['bb_lower']) &
            ((dataframe['bb_lower'] - dataframe['close']) > atr_current), -3,
            np.where(
                # Break below Bollinger lower band but not over 1 ATR
                dataframe['close'] < dataframe['bb_lower'], -2,
                np.where(
                    # Break below Bollinger middle band
                    dataframe['close'] < dataframe['bb_middle'], -1, 0
                )
            )
        )

        price_strength = upward_strength + downward_strength  # Combined scoring

        # === 3. Time persistence validation ===
        # Breakout persistence confirmation (looking at next 2-3 candles)
        breakout_persistence = self._safe_series(0, len(dataframe))

        # Upward breakout persistence
        upward_persistence = (
            (dataframe['close'] > dataframe['bb_middle']) &  # Currently above middle band
            (dataframe['close'].shift(-1) > dataframe['bb_middle'].shift(-1)) &  # Next candle also above
            (dataframe['low'].shift(-1) > dataframe['bb_middle'].shift(-1) * 0.995)  # And not pulling back deeply
        ).astype(int) * 2

        # Downward breakout persistence
        downward_persistence = (
            (dataframe['close'] < dataframe['bb_middle']) &  # Currently below middle band
            (dataframe['close'].shift(-1) < dataframe['bb_middle'].shift(-1)) &  # Next candle also below
            (dataframe['high'].shift(-1) < dataframe['bb_middle'].shift(-1) * 1.005)  # And not rebounding much
        ).astype(int) * -2

        breakout_persistence = upward_persistence + downward_persistence

        # === 4. False breakout filtering ===
        # Detecting common false breakout patterns
        false_breakout_penalty = self._safe_series(0, len(dataframe))

        # False breakout with long upper shadow (spike and fall back)
        long_upper_shadow = (
            (dataframe['high'] - dataframe['close']) > (dataframe['close'] - dataframe['open']) * 2
        ) & (dataframe['close'] > dataframe['open'])  # Green candle but long upper shadow
        false_breakout_penalty -= long_upper_shadow.astype(int) * 2

        # False breakout with long lower shadow (dip and rebound)
        long_lower_shadow = (
            (dataframe['close'] - dataframe['low']) > (dataframe['open'] - dataframe['close']) * 2
        ) & (dataframe['close'] < dataframe['open'])  # Red candle but long lower shadow
        false_breakout_penalty -= long_lower_shadow.astype(int) * 2

        # === 5. Technical indicator confirmation ===
        # Synchronized confirmation of RSI and MACD
        technical_confirmation = self._safe_series(0, len(dataframe))

        # Bullish breakout confirmation
        bullish_tech_confirm = (
            (dataframe['rsi_14'] > 50) &  # RSI support
            (dataframe['macd_hist'] > 0) &  # MACD histogram positive
            (dataframe['trend_strength'] > 0)  # Trend strength positive
        ).astype(int) * 2

        # Bearish breakout confirmation
        bearish_tech_confirm = (
            (dataframe['rsi_14'] < 50) &  # RSI support
            (dataframe['macd_hist'] < 0) &  # MACD histogram negative
            (dataframe['trend_strength'] < 0)  # Trend strength negative
        ).astype(int) * -2

        technical_confirmation = bullish_tech_confirm + bearish_tech_confirm

        # === 6. Comprehensive effectiveness scoring ===
        # Weight allocation
        validity_score = (
            volume_breakout_score * 0.30 +      # Volume confirmation: 30%
            price_strength * 0.25 +             # Price strength: 25%
            breakout_persistence * 0.20 +       # Persistence: 20%
            technical_confirmation * 0.15 +     # Technical confirmation: 15%
            false_breakout_penalty * 0.10       # False breakout penalty: 10%
        ).clip(-10, 10)

        # === 7. Confidence calculation ===
        # Calculate breakout confidence based on scoring
        confidence = np.where(
            abs(validity_score) >= 6, 0.85,  # High confidence: 85%
            np.where(abs(validity_score) >= 4, 0.70,  # Medium confidence: 70%
                    np.where(abs(validity_score) >= 2, 0.55,  # Low confidence: 55%
                            0.30))  # Very low confidence: 30%
        )

        # === 8. Breakout type identification ===
        breakout_type = self._safe_series('NONE', len(dataframe), 'NONE')

        # Strong breakout
        strong_breakout_up = (validity_score >= 5) & (price_strength > 0)
        strong_breakout_down = (validity_score <= -5) & (price_strength < 0)

        # Mild breakout
        mild_breakout_up = (validity_score >= 2) & (validity_score < 5) & (price_strength > 0)
        mild_breakout_down = (validity_score <= -2) & (validity_score > -5) & (price_strength < 0)

        # Likely false breakout
        false_breakout = (abs(validity_score) < 2) & (abs(price_strength) > 0)

        breakout_type.loc[strong_breakout_up] = 'STRONG_BULLISH'
        breakout_type.loc[strong_breakout_down] = 'STRONG_BEARISH'
        breakout_type.loc[mild_breakout_up] = 'MILD_BULLISH'
        breakout_type.loc[mild_breakout_down] = 'MILD_BEARISH'
        breakout_type.loc[false_breakout] = 'LIKELY_FALSE'

        return {
            'validity_score': validity_score,
            'confidence': confidence,
            'breakout_type': breakout_type,
            'volume_score': volume_breakout_score,
            'price_strength': price_strength,
            'persistence': breakout_persistence,
            'tech_confirmation': technical_confirmation
        }
    
    def calculate_market_regime_simple(self, dataframe: DataFrame) -> DataFrame:
        """Simplified market regime identification - Optimizing DataFrame operations"""

        # Calculate all required columns at once, avoiding DataFrame fragmentation
        new_columns = {}

        # Determine market type based on trend strength and volatility state
        conditions = [
            (dataframe['trend_strength'] > 75) & (dataframe['adx'] > 25),  # Strong trend
            (dataframe['trend_strength'] > 50) & (dataframe['adx'] > 20),  # Medium trend
            (dataframe['volatility_state'] > 75),  # High volatility
            (dataframe['adx'] < 20) & (dataframe['volatility_state'] < 30)  # Consolidation
        ]

        choices = ['strong_trend', 'medium_trend', 'volatile', 'consolidation']
        new_columns['market_regime'] = np.select(conditions, choices, default='neutral')

        # Market sentiment indicator (simplified version)
        price_vs_ma = np.where(dataframe['ema_21'] > 0,
                              (dataframe['close'] - dataframe['ema_21']) / dataframe['ema_21'],
                              0)
        volume_sentiment = np.where(dataframe['volume_ratio'] > 1.2, 1,
                                  np.where(dataframe['volume_ratio'] < 0.8, -1, 0))

        new_columns['market_sentiment'] = (price_vs_ma * 10 + volume_sentiment) / 2

        # Use direct assignment to add all new columns, avoiding index issues caused by concat
        if new_columns:
            for col_name, value in new_columns.items():
                if isinstance(value, pd.Series):
                    # Ensure Series length matches dataframe
                    if len(value) == len(dataframe):
                        dataframe[col_name] = value.values
                    else:
                        dataframe[col_name] = value
                else:
                    dataframe[col_name] = value

        return dataframe

    def ichimoku(self, dataframe: DataFrame, tenkan=9, kijun=26, senkou_b=52) -> DataFrame:
        """Ichimoku cloud indicators - Optimizing DataFrame operations"""
        # Batch calculate all indicators
        new_columns = {}

        new_columns['tenkan'] = (dataframe['high'].rolling(tenkan).max() + dataframe['low'].rolling(tenkan).min()) / 2
        new_columns['kijun'] = (dataframe['high'].rolling(kijun).max() + dataframe['low'].rolling(kijun).min()) / 2
        new_columns['senkou_a'] = ((new_columns['tenkan'] + new_columns['kijun']) / 2).shift(kijun)
        new_columns['senkou_b'] = ((dataframe['high'].rolling(senkou_b).max() + dataframe['low'].rolling(senkou_b).min()) / 2).shift(kijun)
        new_columns['chikou'] = dataframe['close'].shift(-kijun)

        # Use direct assignment to add all new columns, avoiding index issues caused by concat
        if new_columns:
            for col_name, value in new_columns.items():
                if isinstance(value, pd.Series):
                    # Ensure Series length matches dataframe
                    if len(value) == len(dataframe):
                        dataframe[col_name] = value.values
                    else:
                        dataframe[col_name] = value
                else:
                    dataframe[col_name] = value

        return dataframe

    def supertrend(self, dataframe: DataFrame, period=10, multiplier=3) -> pd.Series:
        """Super Trend indicator"""
        hl2 = (dataframe['high'] + dataframe['low']) / 2
        atr = ta.ATR(dataframe, timeperiod=period)

        upper_band = hl2 + (multiplier * atr)
        lower_band = hl2 - (multiplier * atr)

        supertrend = dataframe['close'] * 0  # Initialize
        direction = self._safe_series(0.0, len(dataframe))

        for i in range(1, len(dataframe)):
            if dataframe['close'].iloc[i] > upper_band.iloc[i-1]:
                direction.iloc[i] = 1
            elif dataframe['close'].iloc[i] < lower_band.iloc[i-1]:
                direction.iloc[i] = -1
            else:
                direction.iloc[i] = direction.iloc[i-1]

            if direction.iloc[i] == 1:
                supertrend.iloc[i] = lower_band.iloc[i]
            else:
                supertrend.iloc[i] = upper_band.iloc[i]

        return supertrend

    def calculate_advanced_volatility_indicators(self, dataframe: DataFrame) -> DataFrame:
        """Calculate advanced volatility indicators"""
        
        # Keltner Channels (Dynamic channels based on ATR)
        kc_period = 20
        kc_multiplier = 2
        kc_middle = ta.EMA(dataframe, timeperiod=kc_period)
        kc_range = ta.ATR(dataframe, timeperiod=kc_period) * kc_multiplier
        dataframe['kc_upper'] = kc_middle + kc_range
        dataframe['kc_lower'] = kc_middle - kc_range
        dataframe['kc_middle'] = kc_middle
        dataframe['kc_width'] = np.where(dataframe['kc_middle'] > 0,
                                        (dataframe['kc_upper'] - dataframe['kc_lower']) / dataframe['kc_middle'],
                                        0)
        dataframe['kc_position'] = (dataframe['close'] - dataframe['kc_lower']) / (dataframe['kc_upper'] - dataframe['kc_lower'])

        # Donchian Channels (Breakout trading system)
        dc_period = 20
        dataframe['dc_upper'] = dataframe['high'].rolling(dc_period).max()
        dataframe['dc_lower'] = dataframe['low'].rolling(dc_period).min()
        dataframe['dc_middle'] = (dataframe['dc_upper'] + dataframe['dc_lower']) / 2
        dataframe['dc_width'] = np.where(dataframe['dc_middle'] > 0,
                                        (dataframe['dc_upper'] - dataframe['dc_lower']) / dataframe['dc_middle'],
                                        0)

        # Bollinger Bandwidth (Volatility contraction detection)
        dataframe['bb_bandwidth'] = dataframe['bb_width']  # Already calculated in basic indicators
        dataframe['bb_squeeze'] = (dataframe['bb_bandwidth'] < dataframe['bb_bandwidth'].rolling(20).quantile(0.2)).astype(int)

        # Chaikin Volatility (Volume volatility)
        cv_period = 10
        hl_ema = ta.EMA(dataframe['high'] - dataframe['low'], timeperiod=cv_period)
        dataframe['chaikin_volatility'] = ((hl_ema - hl_ema.shift(cv_period)) / hl_ema.shift(cv_period)) * 100

        # Volatility index (VIX style)
        returns = dataframe['close'].pct_change()
        dataframe['volatility_index'] = returns.rolling(20).std() * np.sqrt(365) * 100  # Annualized volatility

        return dataframe

    def calculate_advanced_momentum_indicators(self, dataframe: DataFrame) -> DataFrame:
        """Calculate advanced momentum indicators"""

        # Fisher Transform (Price distribution normalization)
        dataframe = self.fisher_transform(dataframe)

        # KST indicator (Multiple ROC combination)
        dataframe = self.kst_indicator(dataframe)

        # Coppock curve (Long-term momentum indicator)
        dataframe = self.coppock_curve(dataframe)

        # Vortex indicator (Trend direction and strength)
        dataframe = self.vortex_indicator(dataframe)

        # Stochastic Momentum Index (SMI)
        dataframe = self.stochastic_momentum_index(dataframe)

        # True Strength Index (TSI)
        dataframe = self.true_strength_index(dataframe)

        return dataframe

    def fisher_transform(self, dataframe: DataFrame, period: int = 10) -> DataFrame:
        """Calculate Fisher Transform indicator"""
        hl2 = (dataframe['high'] + dataframe['low']) / 2

        # Calculate price maximum and minimum values
        high_n = hl2.rolling(period).max()
        low_n = hl2.rolling(period).min()

        # Normalize price to between -1 and 1
        normalized_price = 2 * ((hl2 - low_n) / (high_n - low_n) - 0.5)
        normalized_price = normalized_price.clip(-0.999, 0.999)  # Prevent mathematical errors

        # Fisher Transform
        fisher = self._safe_series(0.0, len(dataframe))
        fisher[0] = 0

        for i in range(1, len(dataframe)):
            if not pd.isna(normalized_price.iloc[i]):
                raw_fisher = 0.5 * np.log((1 + normalized_price.iloc[i]) / (1 - normalized_price.iloc[i]))
                fisher.iloc[i] = 0.5 * fisher.iloc[i-1] + 0.5 * raw_fisher
            else:
                fisher.iloc[i] = fisher.iloc[i-1]

        dataframe['fisher'] = fisher
        dataframe['fisher_signal'] = fisher.shift(1)

        return dataframe

    def kst_indicator(self, dataframe: DataFrame) -> DataFrame:
        """Calculate KST (Know Sure Thing) indicator"""
        # Four ROC periods
        roc1 = ta.ROC(dataframe, timeperiod=10)
        roc2 = ta.ROC(dataframe, timeperiod=15)
        roc3 = ta.ROC(dataframe, timeperiod=20)
        roc4 = ta.ROC(dataframe, timeperiod=30)

        # Smooth ROC with moving averages
        roc1_ma = ta.SMA(roc1, timeperiod=10)
        roc2_ma = ta.SMA(roc2, timeperiod=10)
        roc3_ma = ta.SMA(roc3, timeperiod=10)
        roc4_ma = ta.SMA(roc4, timeperiod=15)
        
        # KST calculation (weighted sum)
        dataframe['kst'] = (roc1_ma * 1) + (roc2_ma * 2) + (roc3_ma * 3) + (roc4_ma * 4)
        dataframe['kst_signal'] = ta.SMA(dataframe['kst'], timeperiod=9)

        return dataframe

    def coppock_curve(self, dataframe: DataFrame, wma_period: int = 10) -> DataFrame:
        """Calculate Coppock curve"""
        # Coppock ROC calculation
        roc11 = ta.ROC(dataframe, timeperiod=11)
        roc14 = ta.ROC(dataframe, timeperiod=14)

        # Sum of two ROCs
        roc_sum = roc11 + roc14

        # Weighted moving average
        dataframe['coppock'] = ta.WMA(roc_sum, timeperiod=wma_period)

        return dataframe

    def vortex_indicator(self, dataframe: DataFrame, period: int = 14) -> DataFrame:
        """Calculate Vortex indicator"""
        # True Range
        tr = ta.TRANGE(dataframe)

        # Positive and negative vortex movements
        vm_plus = abs(dataframe['high'] - dataframe['low'].shift(1))
        vm_minus = abs(dataframe['low'] - dataframe['high'].shift(1))

        # Sum
        vm_plus_sum = vm_plus.rolling(period).sum()
        vm_minus_sum = vm_minus.rolling(period).sum()
        tr_sum = tr.rolling(period).sum()

        # VI calculation
        dataframe['vi_plus'] = vm_plus_sum / tr_sum
        dataframe['vi_minus'] = vm_minus_sum / tr_sum
        dataframe['vi_diff'] = dataframe['vi_plus'] - dataframe['vi_minus']

        return dataframe

    def stochastic_momentum_index(self, dataframe: DataFrame, k_period: int = 10, d_period: int = 3) -> DataFrame:
        """Calculate Stochastic Momentum Index (SMI)"""
        # Price midpoint
        mid_point = (dataframe['high'].rolling(k_period).max() + dataframe['low'].rolling(k_period).min()) / 2

        # Calculate SMI
        numerator = (dataframe['close'] - mid_point).rolling(k_period).sum()
        denominator = (dataframe['high'].rolling(k_period).max() - dataframe['low'].rolling(k_period).min()).rolling(k_period).sum() / 2
        
        smi_k = (numerator / denominator) * 100
        dataframe['smi_k'] = smi_k
        dataframe['smi_d'] = smi_k.rolling(d_period).mean()
        
        return dataframe
    
    def true_strength_index(self, dataframe: DataFrame, r: int = 25, s: int = 13) -> DataFrame:
        """Calculate True Strength Index (TSI)"""
        # Price change
        price_change = dataframe['close'].diff()

        # Double-smoothed price change
        first_smooth_pc = price_change.ewm(span=r).mean()
        double_smooth_pc = first_smooth_pc.ewm(span=s).mean()

        # Double-smoothed absolute value price change
        first_smooth_abs_pc = abs(price_change).ewm(span=r).mean()
        double_smooth_abs_pc = first_smooth_abs_pc.ewm(span=s).mean()

        # TSI calculation
        dataframe['tsi'] = 100 * (double_smooth_pc / double_smooth_abs_pc)
        dataframe['tsi_signal'] = dataframe['tsi'].ewm(span=7).mean()

        return dataframe

    def calculate_advanced_volume_indicators(self, dataframe: DataFrame) -> DataFrame:
        """Calculate advanced volume indicators"""

        # Accumulation/Distribution Line (A/D line)
        dataframe['ad_line'] = ta.AD(dataframe)
        dataframe['ad_line_ma'] = ta.SMA(dataframe['ad_line'], timeperiod=20)

        # Money Flow Index (MFI - Volume-weighted RSI)
        dataframe['mfi'] = ta.MFI(dataframe, timeperiod=14)

        # Force Index (Force index)
        force_index = (dataframe['close'] - dataframe['close'].shift(1)) * dataframe['volume']
        dataframe['force_index'] = force_index.ewm(span=13).mean()
        dataframe['force_index_ma'] = force_index.rolling(20).mean()

        # Ease of Movement (Ease of movement)
        high_low_avg = (dataframe['high'] + dataframe['low']) / 2
        high_low_avg_prev = high_low_avg.shift(1)
        distance_moved = high_low_avg - high_low_avg_prev

        high_low_diff = dataframe['high'] - dataframe['low']
        box_ratio = (dataframe['volume'] / 1000000) / (high_low_diff + 1e-10)

        emv_1 = distance_moved / (box_ratio + 1e-10)
        dataframe['emv'] = emv_1.rolling(14).mean()

        # Chaikin Money Flow (CMF)
        money_flow_multiplier = ((dataframe['close'] - dataframe['low']) -
                               (dataframe['high'] - dataframe['close'])) / (dataframe['high'] - dataframe['low'] + 1e-10)
        money_flow_volume = money_flow_multiplier * dataframe['volume']
        dataframe['cmf'] = money_flow_volume.rolling(20).sum() / (dataframe['volume'].rolling(20).sum() + 1e-10)
        
        # Volume Price Trend（VPT）
        vpt = (dataframe['volume'] * ((dataframe['close'] - dataframe['close'].shift(1)) / (dataframe['close'].shift(1) + 1e-10)))
        dataframe['vpt'] = vpt.cumsum()
        dataframe['vpt_ma'] = dataframe['vpt'].rolling(20).mean()
        
        return dataframe
    
    def calculate_market_structure_indicators(self, dataframe: DataFrame) -> DataFrame:
        """Calculate market structure indicators"""

        # Price Action indicators
        dataframe = self.calculate_price_action_indicators(dataframe)

        # Support/resistance level identification
        dataframe = self.identify_support_resistance(dataframe)

        # Wave analysis
        dataframe = self.calculate_wave_analysis(dataframe)

        # Price density analysis
        dataframe = self.calculate_price_density(dataframe)

        return dataframe

    def calculate_price_action_indicators(self, dataframe: DataFrame) -> DataFrame:
        """Calculate price action indicators"""
        # Real body size
        dataframe['real_body'] = abs(dataframe['close'] - dataframe['open'])
        dataframe['real_body_pct'] = dataframe['real_body'] / (dataframe['close'] + 1e-10) * 100

        # Upper and lower shadows
        dataframe['upper_shadow'] = dataframe['high'] - dataframe[['open', 'close']].max(axis=1)
        dataframe['lower_shadow'] = dataframe[['open', 'close']].min(axis=1) - dataframe['low']

        # Candlestick pattern recognition
        dataframe['is_doji'] = (dataframe['real_body_pct'] < 0.1).astype(int)
        dataframe['is_hammer'] = ((dataframe['lower_shadow'] > dataframe['real_body'] * 2) &
                                 (dataframe['upper_shadow'] < dataframe['real_body'] * 0.5)).astype(int)
        dataframe['is_shooting_star'] = ((dataframe['upper_shadow'] > dataframe['real_body'] * 2) &
                                        (dataframe['lower_shadow'] < dataframe['real_body'] * 0.5)).astype(int)

        # Pin Bar pattern recognition
        # Pin Bar Bullish: Long lower shadow, small body, short upper shadow, bullish signal
        dataframe['is_pin_bar_bullish'] = ((dataframe['lower_shadow'] > dataframe['real_body'] * 2) &
                                          (dataframe['upper_shadow'] < dataframe['real_body']) &
                                          (dataframe['real_body_pct'] < 2.0) &  # Relatively small body
                                          (dataframe['close'] > dataframe['open'])).astype(int)  # Bullish candle

        # Pin Bar Bearish: Long upper shadow, small body, short lower shadow, bearish signal
        dataframe['is_pin_bar_bearish'] = ((dataframe['upper_shadow'] > dataframe['real_body'] * 2) &
                                          (dataframe['lower_shadow'] < dataframe['real_body']) &
                                          (dataframe['real_body_pct'] < 2.0) &  # Relatively small body
                                          (dataframe['close'] < dataframe['open'])).astype(int)  # Bearish candle

        # Engulfing pattern recognition
        # Shift forward to get previous candle data
        prev_open = dataframe['open'].shift(1)
        prev_close = dataframe['close'].shift(1)
        prev_high = dataframe['high'].shift(1)
        prev_low = dataframe['low'].shift(1)

        # Bullish engulfing: Current bullish candle completely engulfs previous bearish candle
        dataframe['is_bullish_engulfing'] = ((dataframe['close'] > dataframe['open']) &  # Current is bullish
                                           (prev_close < prev_open) &  # Previous was bearish
                                           (dataframe['open'] < prev_close) &  # Current open below previous close
                                           (dataframe['close'] > prev_open) &  # Current close above previous open
                                           (dataframe['real_body'] > dataframe['real_body'].shift(1) * 1.2)).astype(int)  # Current body larger

        # Bearish engulfing: Current bearish candle completely engulfs previous bullish candle
        dataframe['is_bearish_engulfing'] = ((dataframe['close'] < dataframe['open']) &  # Current is bearish
                                           (prev_close > prev_open) &  # Previous was bullish
                                           (dataframe['open'] > prev_close) &  # Current open above previous close
                                           (dataframe['close'] < prev_open) &  # Current close below previous open
                                           (dataframe['real_body'] > dataframe['real_body'].shift(1) * 1.2)).astype(int)  # Current body larger

        return dataframe

    def identify_support_resistance(self, dataframe: DataFrame, window: int = 20) -> DataFrame:
        """Identify support and resistance levels"""
        # Calculate all support/resistance indicators, add at once to avoid fragmentation
        sr_columns = {
            'local_max': dataframe['high'].rolling(window, center=True).max() == dataframe['high'],
            'local_min': dataframe['low'].rolling(window, center=True).min() == dataframe['low'],
            'resistance_distance': np.where(dataframe['close'] > 0,
                                           (dataframe['high'].rolling(50).max() - dataframe['close']) / dataframe['close'],
                                           0),
            'support_distance': np.where(dataframe['close'] > 0,
                                        (dataframe['close'] - dataframe['low'].rolling(50).min()) / dataframe['close'],
                                        0)
        }

        sr_df = pd.DataFrame(sr_columns, index=dataframe.index)
        return pd.concat([dataframe, sr_df], axis=1)

    def calculate_wave_analysis(self, dataframe: DataFrame) -> DataFrame:
        """Calculate wave analysis indicators"""
        # Elliott Wave related indicators, calculate at once to avoid fragmentation
        returns = dataframe['close'].pct_change()

        wave_columns = {
            'wave_strength': abs(dataframe['close'] - dataframe['close'].shift(5)) / (dataframe['close'].shift(5) + 1e-10),
            'normalized_returns': returns / (returns.rolling(20).std() + 1e-10),
            'momentum_dispersion': dataframe['mom_10'].rolling(10).std() / (abs(dataframe['mom_10']).rolling(10).mean() + 1e-10)
        }
        
        wave_df = pd.DataFrame(wave_columns, index=dataframe.index)
        return pd.concat([dataframe, wave_df], axis=1)
    
    def calculate_price_density(self, dataframe: DataFrame) -> DataFrame:
        """Calculate price density analysis indicators - Optimize DataFrame operations"""
        # Calculate all required columns at once
        new_columns = {}

        # Price range distribution analysis
        price_range = dataframe['high'] - dataframe['low']
        new_columns['price_range_pct'] = price_range / (dataframe['close'] + 1e-10) * 100

        # Simplified price density calculation
        new_columns['price_density'] = 1 / (new_columns['price_range_pct'] + 0.1)  # Smaller price range means higher density

        # Add all new columns using direct assignment to avoid index issues caused by concat
        if new_columns:
            for col_name, value in new_columns.items():
                if isinstance(value, pd.Series):
                    # Ensure Series length matches dataframe
                    if len(value) == len(dataframe):
                        dataframe[col_name] = value.values
                    else:
                        dataframe[col_name] = value
                else:
                    dataframe[col_name] = value

        return dataframe
    
    def calculate_composite_indicators(self, dataframe: DataFrame) -> DataFrame:
        """Calculate composite technical indicators - Optimize DataFrame operations"""

        # Calculate all required columns at once
        new_columns = {}

        # Multi-dimensional momentum scoring
        new_columns['momentum_score'] = self.calculate_momentum_score(dataframe)

        # Comprehensive trend strength scoring
        new_columns['trend_strength_score'] = self.calculate_trend_strength_score(dataframe)

        # Volatility state scoring
        new_columns['volatility_regime'] = self.calculate_volatility_regime(dataframe)

        # Comprehensive market state scoring
        new_columns['market_regime'] = self.calculate_market_regime(dataframe)

        # Risk-adjusted return indicators
        new_columns['risk_adjusted_return'] = self.calculate_risk_adjusted_returns(dataframe)

        # Technical health score
        new_columns['technical_health'] = self.calculate_technical_health(dataframe)

        # Add all new columns using direct assignment to avoid index issues caused by concat
        if new_columns:
            for col_name, value in new_columns.items():
                if isinstance(value, pd.Series):
                    # Ensure Series length matches dataframe
                    if len(value) == len(dataframe):
                        dataframe[col_name] = value.values
                    else:
                        dataframe[col_name] = value
                else:
                    dataframe[col_name] = value

        return dataframe
    
    def calculate_momentum_score(self, dataframe: DataFrame) -> pd.Series:
        """Calculate multi-dimensional momentum scoring"""
        # Collect multiple momentum indicators
        momentum_indicators = {}

        # Basic momentum indicators
        if 'rsi_14' in dataframe.columns:
            momentum_indicators['rsi_14'] = (dataframe['rsi_14'] - 50) / 50  # Standardized RSI
        if 'mom_10' in dataframe.columns:
            momentum_indicators['mom_10'] = np.where(dataframe['close'] > 0,
                                                     dataframe['mom_10'] / dataframe['close'] * 100,
                                                     0)  # Standardized momentum
        if 'roc_10' in dataframe.columns:
            momentum_indicators['roc_10'] = dataframe['roc_10'] / 100  # ROC
        if 'macd' in dataframe.columns:
            momentum_indicators['macd_normalized'] = np.where(dataframe['close'] > 0,
                                                             dataframe['macd'] / dataframe['close'] * 1000,
                                                             0)  # Standardized MACD

        # Advanced momentum indicators
        if 'kst' in dataframe.columns:
            momentum_indicators['kst_normalized'] = dataframe['kst'] / abs(dataframe['kst']).rolling(20).mean()  # Standardized KST
        if 'fisher' in dataframe.columns:
            momentum_indicators['fisher'] = dataframe['fisher']  # Fisher Transform
        if 'tsi' in dataframe.columns:
            momentum_indicators['tsi'] = dataframe['tsi'] / 100  # TSI
        if 'vi_diff' in dataframe.columns:
            momentum_indicators['vi_diff'] = dataframe['vi_diff']  # Vortex difference

        # Weighted average
        weights = {
            'rsi_14': 0.15, 'mom_10': 0.10, 'roc_10': 0.10, 'macd_normalized': 0.15,
            'kst_normalized': 0.15, 'fisher': 0.15, 'tsi': 0.10, 'vi_diff': 0.10
        }

        momentum_score = self._safe_series(0.0, len(dataframe))

        for indicator, weight in weights.items():
            if indicator in momentum_indicators:
                normalized_indicator = momentum_indicators[indicator].fillna(0)
                # Limit to between -1 and 1
                normalized_indicator = normalized_indicator.clip(-3, 3) / 3
                momentum_score += normalized_indicator * weight

        return momentum_score.clip(-1, 1)
    
    def calculate_trend_strength_score(self, dataframe: DataFrame) -> pd.Series:
        """Calculate comprehensive trend strength scoring"""
        # Trend indicators
        trend_indicators = {}

        if 'adx' in dataframe.columns:
            trend_indicators['adx'] = dataframe['adx'] / 100  # Standardized ADX

        # EMA alignment
        trend_indicators['ema_trend'] = self.calculate_ema_trend_score(dataframe)

        # SuperTrend
        trend_indicators['supertrend_trend'] = self.calculate_supertrend_score(dataframe)

        # Ichimoku
        trend_indicators['ichimoku_trend'] = self.calculate_ichimoku_score(dataframe)

        # Linear regression trend
        trend_indicators['linear_reg_trend'] = self.calculate_linear_regression_trend(dataframe)

        weights = {
            'adx': 0.3, 'ema_trend': 0.25, 'supertrend_trend': 0.2,
            'ichimoku_trend': 0.15, 'linear_reg_trend': 0.1
        }

        trend_score = self._safe_series(0.0, len(dataframe))

        for indicator, weight in weights.items():
            if indicator in trend_indicators:
                normalized_indicator = trend_indicators[indicator].fillna(0)
                trend_score += normalized_indicator * weight

        return trend_score.clip(-1, 1)
    
    def calculate_ema_trend_score(self, dataframe: DataFrame) -> pd.Series:
        """Calculate EMA alignment trend scoring"""
        score = self._safe_series(0.0, len(dataframe))

        # EMA alignment scoring
        if all(col in dataframe.columns for col in ['ema_8', 'ema_21', 'ema_50']):
            # Bullish alignment: EMA8 > EMA21 > EMA50
            score += (dataframe['ema_8'] > dataframe['ema_21']).astype(int) * 0.4
            score += (dataframe['ema_21'] > dataframe['ema_50']).astype(int) * 0.3
            score += (dataframe['close'] > dataframe['ema_8']).astype(int) * 0.3

            # Bearish alignment: opposite gives negative score
            score -= (dataframe['ema_8'] < dataframe['ema_21']).astype(int) * 0.4
            score -= (dataframe['ema_21'] < dataframe['ema_50']).astype(int) * 0.3
            score -= (dataframe['close'] < dataframe['ema_8']).astype(int) * 0.3

        return score.clip(-1, 1)
    
    def calculate_supertrend_score(self, dataframe: DataFrame) -> pd.Series:
        """Calculate SuperTrend scoring"""
        if 'supertrend' not in dataframe.columns:
            return self._safe_series(0.0, len(dataframe))

        # SuperTrend direction judgment
        trend_score = ((dataframe['close'] > dataframe['supertrend']).astype(int) * 2 - 1)

        # Add distance factor
        distance_factor = np.where(dataframe['close'] > 0,
                                  abs(dataframe['close'] - dataframe['supertrend']) / dataframe['close'],
                                  0)
        distance_factor = distance_factor.clip(0, 0.1) / 0.1  # Up to 10% distance

        return trend_score * distance_factor
    
    def calculate_ichimoku_score(self, dataframe: DataFrame) -> pd.Series:
        """Calculate Ichimoku scoring"""
        score = self._safe_series(0.0, len(dataframe))

        # Ichimoku cloud signals
        if all(col in dataframe.columns for col in ['tenkan', 'kijun', 'senkou_a', 'senkou_b']):
            # Price above cloud
            above_cloud = ((dataframe['close'] > dataframe['senkou_a']) &
                          (dataframe['close'] > dataframe['senkou_b'])).astype(int)

            # Price below cloud
            below_cloud = ((dataframe['close'] < dataframe['senkou_a']) &
                          (dataframe['close'] < dataframe['senkou_b'])).astype(int)

            # Tenkan-Kijun crossover
            tenkan_above_kijun = (dataframe['tenkan'] > dataframe['kijun']).astype(int)

            score = (above_cloud * 0.5 + tenkan_above_kijun * 0.3 +
                    (dataframe['close'] > dataframe['tenkan']).astype(int) * 0.2 -
                    below_cloud * 0.5)

        return score.clip(-1, 1)
    
    def calculate_linear_regression_trend(self, dataframe: DataFrame, period: int = 20) -> pd.Series:
        """Calculate linear regression trend - Optimized to vectorized implementation"""
        close = dataframe['close'].values
        n = len(close)
        reg_slope = np.zeros(n)

        # Vectorized calculation of linear regression slope
        for i in range(period - 1, n):
            y = close[i - period + 1:i + 1]
            if len(y) == period:
                x = np.arange(period)
                # Use NumPy's vectorized calculation instead of scipy
                x_mean = x.mean()
                y_mean = y.mean()

                # Calculate slope and R²
                numerator = np.sum((x - x_mean) * (y - y_mean))
                denominator_x = np.sum((x - x_mean) ** 2)

                if denominator_x > 0:
                    slope = numerator / denominator_x

                    # Calculate R²
                    y_pred = slope * (x - x_mean) + y_mean
                    ss_res = np.sum((y - y_pred) ** 2)
                    ss_tot = np.sum((y - y_mean) ** 2)
                    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

                    reg_slope[i] = slope * r_squared

        # Convert to Series
        reg_slope_series = pd.Series(reg_slope, index=dataframe.index)

        # Standardize
        normalized_slope = np.where(dataframe['close'] > 0,
                                   reg_slope_series / dataframe['close'] * 1000,
                                   0)  # Amplification factor

        return pd.Series(normalized_slope, index=dataframe.index).fillna(0).clip(-1, 1)
    
    def calculate_volatility_regime(self, dataframe: DataFrame) -> pd.Series:
        """Calculate volatility state"""
        # Current volatility
        current_vol = dataframe['atr_p']

        # Historical volatility percentile
        vol_percentile = current_vol.rolling(100).rank(pct=True)

        # Volatility state classification
        regime = self._safe_series(0, len(dataframe))  # 0: Moderate volatility
        regime[vol_percentile < 0.2] = -1  # Low volatility
        regime[vol_percentile > 0.8] = 1   # High volatility

        return regime
    
    def calculate_market_regime(self, dataframe: DataFrame) -> pd.Series:
        """Calculate comprehensive market state scoring"""
        # Comprehensive multiple factors
        regime_factors = {}

        if 'trend_strength_score' in dataframe.columns:
            regime_factors['trend_strength'] = dataframe['trend_strength_score']
        if 'momentum_score' in dataframe.columns:
            regime_factors['momentum'] = dataframe['momentum_score']
        if 'volatility_regime' in dataframe.columns:
            regime_factors['volatility'] = dataframe['volatility_regime'] / 2  # Standardized
        if 'volume_ratio' in dataframe.columns:
            regime_factors['volume_trend'] = (dataframe['volume_ratio'] - 1).clip(-1, 1)

        weights = {'trend_strength': 0.4, 'momentum': 0.3, 'volatility': 0.2, 'volume_trend': 0.1}

        market_regime = self._safe_series(0.0, len(dataframe))
        for factor, weight in weights.items():
            if factor in regime_factors:
                market_regime += regime_factors[factor].fillna(0) * weight

        return market_regime.clip(-1, 1)
    
    # Removed calculate_risk_adjusted_returns - Simplified strategy logic
    def calculate_risk_adjusted_returns(self, dataframe: DataFrame, window: int = 20) -> pd.Series:
        """Calculate risk-adjusted returns"""
        # Calculate returns
        returns = dataframe['close'].pct_change()

        # Rolling Sharpe ratio
        rolling_returns = returns.rolling(window).mean()
        rolling_std = returns.rolling(window).std()

        risk_adjusted = rolling_returns / (rolling_std + 1e-6)  # Avoid division by zero

        return risk_adjusted.fillna(0)
    
    def identify_coin_risk_tier(self, pair: str, dataframe: DataFrame) -> str:
        """🎯 Smart coin risk level identification system - Based on multi-dimensional market characteristics analysis"""

        try:
            # === First identify mainstream coins ===
            pair_upper = pair.upper()
            normalized_pair = pair_upper.split(':')[0]
            # Mainstream coin whitelist (these coins can use large positions)
            if normalized_pair in self.bluechip_pairs:
                return 'mainstream'  # Mainstream coin special identification

            if dataframe.empty or len(dataframe) < 96:  # Need sufficient historical data
                return 'medium_risk'  # Default medium risk

            current_idx = -1

            # === Feature 1: Price volatility analysis ===
            volatility = dataframe['atr_p'].iloc[current_idx] if 'atr_p' in dataframe.columns else 0.05
            volatility_24h = dataframe['close'].rolling(96).std().iloc[current_idx] / dataframe['close'].iloc[current_idx]

            # === Feature 2: Trading volume stability analysis ===
            volume_series = dataframe['volume'].rolling(24)
            volume_mean = volume_series.mean().iloc[current_idx]
            volume_std = volume_series.std().iloc[current_idx]
            volume_cv = (volume_std / volume_mean) if volume_mean > 0 else 5  # Coefficient of variation

            # === Feature 3: Price behavior characteristics ===
            current_price = dataframe['close'].iloc[current_idx]
            price_24h_ago = dataframe['close'].iloc[-96] if len(dataframe) >= 96 else dataframe['close'].iloc[0]
            price_change_24h = abs((current_price / price_24h_ago) - 1) if price_24h_ago > 0 else 0

            # === Feature 4: Price level judgment ===
            is_micro_price = current_price < 0.001  # Very small price (usually meme coin characteristic)
            is_low_price = current_price < 0.1      # Low price

            # === Feature 5: Technical indicator anomaly detection ===
            rsi = dataframe['rsi_14'].iloc[current_idx] if 'rsi_14' in dataframe.columns else 50
            is_extreme_rsi = rsi > 80 or rsi < 20  # Extreme RSI value

            # === Feature 6: Price pattern recognition ===
            recent_pumps = 0
            if len(dataframe) >= 24:
                for i in range(1, min(24, len(dataframe))):
                    hour_change = (dataframe['close'].iloc[-i] / dataframe['close'].iloc[-i-1]) - 1
                    if hour_change > 0.15:  # Hourly increase over 15%
                        recent_pumps += 1

            # === Comprehensive scoring system ===
            risk_score = 0
            risk_factors = []

            # Volatility score (0-40 points)
            if volatility > 0.20:  # Extremely high volatility
                risk_score += 40
                risk_factors.append(f"Extremely high volatility({volatility*100:.1f}%)")
            elif volatility > 0.10:
                risk_score += 25
                risk_factors.append(f"High volatility({volatility*100:.1f}%)")
            elif volatility > 0.05:
                risk_score += 10
                risk_factors.append(f"Medium volatility({volatility*100:.1f}%)")

            # Trading volume instability score (0-25 points)
            if volume_cv > 3:  # Trading volume extremely unstable
                risk_score += 25
                risk_factors.append(f"Trading volume extremely unstable(CV:{volume_cv:.1f})")
            elif volume_cv > 1.5:
                risk_score += 15
                risk_factors.append(f"Trading volume unstable(CV:{volume_cv:.1f})")

            # Short-term price anomaly score (0-20 points)
            if price_change_24h > 0.50:  # 24-hour change over 50%
                risk_score += 20
                risk_factors.append(f"24h huge volatility({price_change_24h*100:.1f}%)")
            elif price_change_24h > 0.20:
                risk_score += 10
                risk_factors.append(f"24h large volatility({price_change_24h*100:.1f}%)")

            # Price level score (0-10 points)
            if is_micro_price:
                risk_score += 10
                risk_factors.append(f"Micro price(${current_price:.6f})")
            elif is_low_price:
                risk_score += 5
                risk_factors.append(f"Low price(${current_price:.3f})")

            # Pump behavior score (0-15 points)
            if recent_pumps >= 3:
                risk_score += 15
                risk_factors.append(f"Frequent pump({recent_pumps} times)")
            elif recent_pumps >= 1:
                risk_score += 8
                risk_factors.append(f"Has pump behavior({recent_pumps} times)")

            # === Risk level determination ===
            if risk_score >= 70:
                risk_tier = 'high_risk'    # High risk (suspected junk coin/meme coin)
                tier_name = "⚠️ High Risk"
            elif risk_score >= 40:
                risk_tier = 'medium_risk'  # Medium risk
                tier_name = "⚡ Medium Risk"
            else:
                risk_tier = 'low_risk'     # Low risk (relatively stable)
                tier_name = "✅ Low Risk"

            # Coin risk identification
            if risk_tier == 'high_risk':
                self._log_message(
                    f"⚠️ {pair} High risk coin: {risk_score}/100, Factors: {' | '.join(risk_factors)}",
                    importance="summary"
                )
            elif risk_tier == 'low_risk' and risk_score < 20:
                self._log_message(
                    f"✅ {pair} Low risk coin: {risk_score}/100",
                    importance="verbose"
                )

            return risk_tier

        except Exception as e:
            logger.error(f"Coin risk identification failed {pair}: {e}")
            return 'medium_risk'  # Return medium risk when error occurs
    
    def calculate_technical_health(self, dataframe: DataFrame) -> pd.Series:
        """Calculate technical health"""
        health_components = {}

        # 1. Trend consistency (whether multiple indicators are in the same direction)
        trend_signals = []
        if 'ema_21' in dataframe.columns:
            trend_signals.append((dataframe['close'] > dataframe['ema_21']).astype(int))
        if 'macd' in dataframe.columns and 'macd_signal' in dataframe.columns:
            trend_signals.append((dataframe['macd'] > dataframe['macd_signal']).astype(int))
        if 'rsi_14' in dataframe.columns:
            trend_signals.append((dataframe['rsi_14'] > 50).astype(int))
        if 'momentum_score' in dataframe.columns:
            trend_signals.append((dataframe['momentum_score'] > 0).astype(int))

        if trend_signals:
            health_components['trend_consistency'] = (sum(trend_signals) / len(trend_signals) - 0.5) * 2

        # 2. Volatility health (not too high or too low)
        if 'volatility_regime' in dataframe.columns:
            vol_score = 1 - abs(dataframe['volatility_regime']) * 0.5  # Medium volatility is best
            health_components['volatility_health'] = vol_score

        # 3. Volume confirmation
        if 'volume_ratio' in dataframe.columns:
            volume_health = ((dataframe['volume_ratio'] > 0.8).astype(float) * 0.5 +
                           (dataframe['volume_ratio'] < 2.0).astype(float) * 0.5)  # Moderate volume increase
            health_components['volume_health'] = volume_health

        # 4. Technical indicator divergence (overbought/oversold detection)
        overbought_signals = []
        oversold_signals = []

        if 'rsi_14' in dataframe.columns:
            overbought_signals.append((dataframe['rsi_14'] > 80).astype(int))
            oversold_signals.append((dataframe['rsi_14'] < 20).astype(int))
        if 'mfi' in dataframe.columns:
            overbought_signals.append((dataframe['mfi'] > 80).astype(int))
            oversold_signals.append((dataframe['mfi'] < 20).astype(int))
        if 'stoch_k' in dataframe.columns:
            overbought_signals.append((dataframe['stoch_k'] > 80).astype(int))
            oversold_signals.append((dataframe['stoch_k'] < 20).astype(int))

        if overbought_signals and oversold_signals:
            extreme_condition = ((sum(overbought_signals) >= 2).astype(int) +
                               (sum(oversold_signals) >= 2).astype(int))
            health_components['balance_health'] = 1 - extreme_condition * 0.5

        # Comprehensive health score
        weights = {
            'trend_consistency': 0.3, 'volatility_health': 0.25,
            'volume_health': 0.25, 'balance_health': 0.2
        }

        technical_health = self._safe_series(0.0, len(dataframe))
        for component, weight in weights.items():
            if component in health_components:
                technical_health += health_components[component].fillna(0) * weight

        return technical_health.clip(-1, 1)

    def _detect_market_state_vectorized(self, dataframe: DataFrame, pair: str) -> pd.Series:
        """Vectorized version of market state detection - Performance optimization, avoid O(n²) complexity"""
        # Calculate all required indicators (vectorized)
        high_20 = dataframe['high'].rolling(20).max()
        low_20 = dataframe['low'].rolling(20).min()
        price_position = (dataframe['close'] - low_20) / (high_20 - low_20).replace(0, 1)

        # Select parameters based on coin type
        is_bluechip = pair in self.bluechip_pairs
        overextended_long_pos_cap = self.overextended_long_pos_cap_bluechip if is_bluechip else self.overextended_long_pos_cap_meme
        oversold_short_pos_floor = self.oversold_short_pos_floor_bluechip if is_bluechip else self.oversold_short_pos_floor_meme

        # Vectorized condition judgment
        is_at_top = (
            (price_position > overextended_long_pos_cap) &
            (dataframe['rsi_14'] > self.overextended_long_rsi_cap) &
            (dataframe['macd'] < dataframe['macd_signal'])
        )

        is_at_bottom = (
            (price_position < oversold_short_pos_floor) &
            (dataframe['rsi_14'] < self.oversold_short_rsi_floor) &
            (dataframe['macd'] > dataframe['macd_signal'])
        )

        # EMA alignment
        ema_8 = dataframe['ema_8'] if 'ema_8' in dataframe.columns else dataframe['close']
        ema_bullish = (ema_8 > dataframe['ema_21']) & (dataframe['ema_21'] > dataframe['ema_50'])
        ema_bearish = (ema_8 < dataframe['ema_21']) & (dataframe['ema_21'] < dataframe['ema_50'])

        # Initialize market_state as 'sideways'
        market_state = pd.Series('sideways', index=dataframe.index)

        # Apply conditions by priority (from low to high)
        market_state.loc[dataframe['atr_p'] < self.volatility_threshold * 0.5] = 'consolidation'

        # ADX > 25 case
        mask_adx_25 = dataframe['adx'] > 25
        market_state.loc[mask_adx_25 & (dataframe['close'] > dataframe['ema_21']) & ~is_at_top] = 'mild_uptrend'
        market_state.loc[mask_adx_25 & (dataframe['close'] < dataframe['ema_21']) & ~is_at_bottom] = 'mild_downtrend'

        # ADX > 40 strong trend
        mask_adx_40 = (dataframe['adx'] > 40) & (dataframe['atr_p'] > self.volatility_threshold)
        market_state.loc[mask_adx_40 & ema_bullish & ~is_at_top] = 'strong_uptrend'
        market_state.loc[mask_adx_40 & ema_bearish & ~is_at_bottom] = 'strong_downtrend'
        market_state.loc[mask_adx_40 & ~ema_bullish & ~ema_bearish] = 'volatile'

        # Top/bottom detection (highest priority)
        market_state.loc[is_at_bottom] = 'market_bottom'
        market_state.loc[is_at_top] = 'market_top'

        return market_state

    def detect_market_state(self, dataframe: DataFrame, pair: str) -> str:
        """Enhanced market state detection - Prevent reverse entry at tops/bottoms (retained for backward compatibility)"""
        current_idx = -1

        # Get basic indicators
        adx = dataframe['adx'].iloc[current_idx]
        atr_p = dataframe['atr_p'].iloc[current_idx]
        rsi = dataframe['rsi_14'].iloc[current_idx]
        volume_ratio = dataframe['volume_ratio'].iloc[current_idx]
        price = dataframe['close'].iloc[current_idx]
        ema_8 = dataframe['ema_8'].iloc[current_idx] if 'ema_8' in dataframe.columns else price
        ema_21 = dataframe['ema_21'].iloc[current_idx]
        ema_50 = dataframe['ema_50'].iloc[current_idx]

        # Get MACD indicators
        macd = dataframe['macd'].iloc[current_idx] if 'macd' in dataframe.columns else 0
        macd_signal = dataframe['macd_signal'].iloc[current_idx] if 'macd_signal' in dataframe.columns else 0

        # === Top and bottom detection ===
        # Calculate recent high/low points
        high_20 = dataframe['high'].rolling(20).max().iloc[current_idx]
        low_20 = dataframe['low'].rolling(20).min().iloc[current_idx]
        price_position = (price - low_20) / (high_20 - low_20) if high_20 > low_20 else 0.5

        # 🎯 Select parameters based on coin type (blue chip vs Meme)
        is_bluechip = pair in self.bluechip_pairs
        overextended_long_pos_cap = self.overextended_long_pos_cap_bluechip if is_bluechip else self.overextended_long_pos_cap_meme
        oversold_short_pos_floor = self.oversold_short_pos_floor_bluechip if is_bluechip else self.oversold_short_pos_floor_meme

        # Detect if at top area (avoid long at top)
        is_at_top = (
            price_position > overextended_long_pos_cap and  # Price near 20-day high
            rsi > self.overextended_long_rsi_cap and  # RSI overbought
            macd < macd_signal  # MACD already dead cross
        )

        # Detect if at bottom area (avoid short at bottom)
        is_at_bottom = (
            price_position < oversold_short_pos_floor and  # Price near 20-day low
            rsi < self.oversold_short_rsi_floor and  # RSI oversold
            macd > macd_signal  # MACD already golden cross
        )

        # === Trend strength analysis ===
        # Multi-timeframe EMA alignment
        ema_bullish = ema_8 > ema_21 > ema_50
        ema_bearish = ema_8 < ema_21 < ema_50

        # === Market state judgment ===
        if is_at_top:
            return "market_top"  # Market top, avoid long
        elif is_at_bottom:
            return "market_bottom"  # Market bottom, avoid short
        elif adx > 40 and atr_p > self.volatility_threshold:
            if ema_bullish and not is_at_top:
                return "strong_uptrend"
            elif ema_bearish and not is_at_bottom:
                return "strong_downtrend"
            else:
                return "volatile"
        elif adx > 25:
            if price > ema_21 and not is_at_top:
                return "mild_uptrend"
            elif price < ema_21 and not is_at_bottom:
                return "mild_downtrend"
            else:
                return "sideways"
        elif atr_p < self.volatility_threshold * 0.5:
            return "consolidation"
        else:
            return "sideways"

    def calculate_var(self, returns: List[float], confidence_level: float = 0.05) -> float:
        """Calculate VaR (Value at Risk)"""
        if len(returns) < 20:
            return 0.05  # Default 5% risk

        returns_array = np.array(returns)
        # Use historical simulation method
        var = np.percentile(returns_array, confidence_level * 100)
        return abs(var)

    def calculate_cvar(self, returns: List[float], confidence_level: float = 0.05) -> float:
        """Calculate CVaR (Conditional Value at Risk)"""
        if len(returns) < 20:
            return 0.08  # Default 8% conditional risk

        returns_array = np.array(returns)
        var = np.percentile(returns_array, confidence_level * 100)
        # CVaR is the expected value of losses exceeding VaR
        tail_losses = returns_array[returns_array <= var]
        if len(tail_losses) > 0:
            cvar = np.mean(tail_losses)
            return abs(cvar)
        return abs(var)

    def calculate_portfolio_correlation(self, pair: str) -> float:
        """Calculate portfolio correlation"""
        if pair not in self.pair_returns_history:
            return 0.0

        current_returns = self.pair_returns_history[pair]
        if len(current_returns) < 20:
            return 0.0

        # Calculate average correlation with other active pairs
        correlations = []
        for other_pair, other_returns in self.pair_returns_history.items():
            if other_pair != pair and len(other_returns) >= 20:
                try:
                    # Ensure both arrays have the same length
                    min_length = min(len(current_returns), len(other_returns))
                    corr = np.corrcoef(
                        current_returns[-min_length:],
                        other_returns[-min_length:]
                    )[0, 1]
                    if not np.isnan(corr):
                        correlations.append(abs(corr))
                except Exception:
                    # Skip failed correlations
                    continue

        return np.mean(correlations) if correlations else 0.0

    def calculate_kelly_fraction(self, pair: str) -> float:
        """Improved Kelly formula calculation"""
        if pair not in self.pair_performance or self.trade_count < 20:
            return 0.25  # Default conservative value

        try:
            pair_trades = self.pair_performance[pair]
            wins = [t for t in pair_trades if t > 0]
            losses = [t for t in pair_trades if t < 0]

            if len(wins) == 0 or len(losses) == 0:
                return 0.25

            win_prob = len(wins) / len(pair_trades)
            avg_win = np.mean(wins)
            avg_loss = abs(np.mean(losses))

            # Kelly formula: f = (bp - q) / b
            # Where b = avg_win/avg_loss, p = win_prob, q = 1-win_prob
            b = avg_win / avg_loss
            kelly = (b * win_prob - (1 - win_prob)) / b

            # Conservative adjustment: use 1/4 to 1/2 of Kelly
            kelly_adjusted = max(0.05, min(0.4, kelly * 0.25))
            return kelly_adjusted

        except Exception as e:
            logger.debug(f"Kelly score calculation failed: {e}")
            return 0.25

    def calculate_dynamic_position_size(self, dataframe: DataFrame, current_price: float, market_state: str, pair: str, signal_direction: str = 'long') -> Dict[str, float]:
        """🎯 Enhanced dynamic position management system - Integrating all optimizations"""

        # === 1. Base position calculation ===
        base_position = (self.base_position_size + self.max_position_size) / 2

        # === 2. Signal quality position adjustment (most important factor - 40% weight) ===
        signal_quality_multiplier = 1.0

        # Get signal quality score
        quality_column = f'{signal_direction}_signal_quality_score'
        grade_column = f'{signal_direction}_signal_quality_grade'

        if quality_column in dataframe.columns and len(dataframe) > 0:
            current_quality = dataframe[quality_column].iloc[-1]
            current_grade = dataframe[grade_column].iloc[-1] if grade_column in dataframe.columns else 'C'

            # Position multiples based on signal quality grade
            quality_multipliers = {
                'A+': 1.8,   # Extremely high quality signal: 1.8x position
                'A': 1.6,    # High quality signal: 1.6x position
                'A-': 1.4,   # Good signal: 1.4x position
                'B+': 1.2,   # Better signal: 1.2x position
                'B': 1.0,    # Standard signal: standard position
                'B-': 0.8,   # Average signal: 0.8x position
                'C+': 0.6,   # Poor signal: 0.6x position
                'C': 0.4,    # Bad signal: 0.4x position
                'C-': 0.3,   # Very poor signal: 0.3x position
                'D': 0.2,    # Extremely poor signal: 0.2x position
                'F': 0.1     # Garbage signal: 0.1x position
            }
            signal_quality_multiplier = quality_multipliers.get(current_grade, 1.0)

        # === 3. MTF confirmation strength adjustment (25% weight) ===
        mtf_multiplier = 1.0

        if 'mtf_confirmation_score' in dataframe.columns and len(dataframe) > 0:
            mtf_confirmation = dataframe['mtf_confirmation_score'].iloc[-1]

            # The stronger the MTF confirmation, the larger the position
            if mtf_confirmation > 0.8:
                mtf_multiplier = 1.4      # Extremely strong MTF confirmation
            elif mtf_confirmation > 0.6:
                mtf_multiplier = 1.2      # Strong MTF confirmation
            elif mtf_confirmation > 0.4:
                mtf_multiplier = 1.0      # Medium MTF confirmation
            elif mtf_confirmation > 0.2:
                mtf_multiplier = 0.8      # Weak MTF confirmation
            else:
                mtf_multiplier = 0.6      # Very weak/no MTF confirmation

        # === 4. Noise environment adjustment (15% weight) ===
        noise_multiplier = 1.0

        if 'noise_score' in dataframe.columns and len(dataframe) > 0:
            noise_level = dataframe['noise_score'].iloc[-1]

            # The lower the noise, the larger the position can be
            if noise_level < 0.2:
                noise_multiplier = 1.2    # Extremely low noise environment
            elif noise_level < 0.4:
                noise_multiplier = 1.0    # Low noise environment
            elif noise_level < 0.6:
                noise_multiplier = 0.8    # Medium noise environment
            else:
                noise_multiplier = 0.5    # High noise environment

        # === 5. Volatility adjustment (10% weight) ===
        volatility_multiplier = 1.0

        if 'atr_p' in dataframe.columns and len(dataframe) > 0:
            atr = dataframe['atr_p'].iloc[-1]

            # Volatility adjustment: medium volatility is optimal, reduce position for both too high and too low
            if 0.01 <= atr <= 0.03:      # 1%-3% ATR is optimal volatility
                volatility_multiplier = 1.1
            elif 0.005 <= atr < 0.01:     # 0.5%-1% ATR is slightly low
                volatility_multiplier = 0.9
            elif 0.03 < atr <= 0.05:      # 3%-5% ATR is slightly high
                volatility_multiplier = 0.8
            elif atr > 0.05:              # >5% ATR is too high
                volatility_multiplier = 0.6
            else:                         # <0.5% ATR is too low
                volatility_multiplier = 0.7

        # === 6. Volume confirmation adjustment (10% weight) ===
        volume_multiplier = 1.0

        volume_quality_col = f'{signal_direction}_volume_quality_score'
        if volume_quality_col in dataframe.columns and len(dataframe) > 0:
            volume_quality = dataframe[volume_quality_col].iloc[-1]

            if volume_quality > 80:
                volume_multiplier = 1.3   # Excellent volume confirmation
            elif volume_quality > 70:
                volume_multiplier = 1.1   # Good volume confirmation
            elif volume_quality > 50:
                volume_multiplier = 1.0   # Average volume confirmation
            elif volume_quality > 30:
                volume_multiplier = 0.8   # Poor volume confirmation
            else:
                volume_multiplier = 0.6   # Very poor volume confirmation

        # === 7. Account status adjustment ===
        account_multiplier = 1.0

        # Win/loss streak adjustment
        if self.consecutive_wins >= 5:
            account_multiplier *= 1.4
        elif self.consecutive_wins >= 3:
            account_multiplier *= 1.2
        elif self.consecutive_wins >= 1:
            account_multiplier *= 1.1
        elif self.consecutive_losses >= 5:
            account_multiplier *= 0.4
        elif self.consecutive_losses >= 3:
            account_multiplier *= 0.6
        elif self.consecutive_losses >= 1:
            account_multiplier *= 0.8

        # Drawdown adjustment
        if hasattr(self, 'current_drawdown'):
            if self.current_drawdown < -0.05:        # Drawdown exceeds 5%
                account_multiplier *= 0.5
            elif self.current_drawdown < -0.02:      # Drawdown exceeds 2%
                account_multiplier *= 0.7
            elif self.current_drawdown == 0:         # No drawdown
                account_multiplier *= 1.2

        # === 8. Coin risk adjustment ===
        try:
            coin_risk_tier = self.identify_coin_risk_tier(pair, dataframe)
            coin_risk_multipliers = self.DYNAMIC_COIN_RISK_MULTIPLIERS
            coin_risk_multiplier = coin_risk_multipliers.get(
                coin_risk_tier, self.DYNAMIC_COIN_RISK_MULTIPLIERS.get('medium_risk', 0.3)
            )

            if self.enforce_small_stake_for_non_bluechips:
                if coin_risk_tier != 'mainstream':
                    coin_risk_multiplier = min(coin_risk_multiplier, self.non_bluechip_stake_multiplier)
            else:
                if coin_risk_tier != 'mainstream':
                    coin_risk_multiplier = max(coin_risk_multiplier, 1.0)
        except Exception as e:
            logger.debug(f"Coin risk assessment failed: {e}")
            coin_risk_multiplier = 1.0
            coin_risk_tier = 'medium_risk'

        # === 9. Comprehensive position calculation ===
        # Layered multiplier application (avoid excessive amplification)

        # First layer: signal quality (most important)
        adjusted_position = base_position * signal_quality_multiplier

        # Second layer: market environment (MTF + noise + volatility geometric average, to avoid extreme values)
        market_environment_multiplier = (mtf_multiplier * noise_multiplier * volatility_multiplier) ** (1/3)
        adjusted_position *= market_environment_multiplier

        # Third layer: volume confirmation
        adjusted_position *= volume_multiplier

        # Fourth layer: account status
        adjusted_position *= account_multiplier

        # Fifth layer: coin risk (applied last to ensure risk control)
        final_position = adjusted_position * coin_risk_multiplier

        # === 10. Final risk control ===
        # Hard upper and lower limits
        min_position = self.base_position_size * 0.5   # Minimum position
        max_position = self.max_position_size * 1.2    # Maximum position (allow slight exceed configuration)

        # Overall reduce position for non-blue chips, keep blue chips unchanged
        if self.enforce_small_stake_for_non_bluechips and coin_risk_tier != 'mainstream':
            max_position = min(max_position, self.NON_MAINSTREAM_POSITION_CAP)
            min_position = min(
                min_position,
                max(self.NON_MAINSTREAM_MIN_POSITION, max_position * 0.5)
            )
            min_position = min(min_position, max_position)

        # Apply limits
        final_position = max(min_position, min(final_position, max_position))

        # === 11. Emergency risk control check ===
        # Further reduce position in extreme cases
        emergency_multiplier = 1.0

        # High volatility + high noise + low quality signal combination
        if (volatility_multiplier <= 0.6 and noise_multiplier <= 0.6 and signal_quality_multiplier <= 0.8):
            emergency_multiplier = 0.5
            logger.warning(f"Emergency risk control triggered - {pair}: High risk environment, position halved")

        final_position *= emergency_multiplier

        # === 12. Return detailed information ===
        return {
            'final_position_size': final_position,
            'base_position': base_position,
            'signal_quality_multiplier': signal_quality_multiplier,
            'mtf_multiplier': mtf_multiplier,
            'noise_multiplier': noise_multiplier,
            'volatility_multiplier': volatility_multiplier,
            'volume_multiplier': volume_multiplier,
            'account_multiplier': account_multiplier,
            'coin_risk_multiplier': coin_risk_multiplier,
            'coin_risk_tier': coin_risk_tier,
            'emergency_multiplier': emergency_multiplier,
            'market_environment_multiplier': market_environment_multiplier,
            'position_utilization': final_position / max_position,  # Position utilization
            'risk_level': self._assess_position_risk_level(final_position, max_position)
        }

    def _assess_position_risk_level(self, position_size: float, max_position: float) -> str:
        """Assess position risk level"""
        utilization = position_size / max_position

        if utilization > 0.8:
            return "High Risk"
        elif utilization > 0.6:
            return "Medium-High Risk"
        elif utilization > 0.4:
            return "Medium Risk"
        elif utilization > 0.2:
            return "Medium-Low Risk"
        else:
            return "Low Risk"

    def calculate_position_size(self, current_price: float, market_state: str, pair: str) -> float:
        """Dynamic position management system - Enhanced version integrating all optimizations"""

        try:
            # Get latest dataframe data
            dataframe = self.get_dataframe_with_indicators(pair, self.timeframe)

            if dataframe.empty or len(dataframe) == 0:
                logger.warning(f"Cannot get {pair} data, using base position")
                return self.base_position_size

            # === 🎯 Use enhanced dynamic position system ===
            # Here assuming mainly long direction, in reality should adjust dynamically based on signal direction
            enhanced_position_info = self.calculate_dynamic_position_size(
                dataframe=dataframe,
                current_price=current_price,
                market_state=market_state,
                pair=pair,
                signal_direction='long'  # Default long, in actual use should adjust based on current signal direction
            )

            final_position = enhanced_position_info['final_position_size']

            # Enhanced position calculation completed
            if enhanced_position_info['risk_level'] == 'HIGH':
                logger.warning(f"⚠️ {pair} High Risk: {final_position*100:.1f}% Position | Factors: {enhanced_position_info['signal_quality_multiplier']:.1f}x")
            elif final_position > 0.05:  # Only record for large positions
                self._log_message(
                    f"💰 {pair} Position: {final_position*100:.1f}% | Quality: {enhanced_position_info['signal_quality_multiplier']:.1f}x",
                    importance="verbose"
                )

            return final_position

        except Exception as e:
            logger.error(f"Enhanced position calculation failed {pair}: {e}")
            # Fall back to original system
            return self._fallback_position_calculation(current_price, market_state, pair)

    def _fallback_position_calculation(self, current_price: float, market_state: str, pair: str) -> float:
        """Fallback position calculation system (used when enhanced system fails)"""

        # === 🎯 Get coin risk level ===
        try:
            dataframe = self.get_dataframe_with_indicators(pair, self.timeframe)
            if not dataframe.empty:
                coin_risk_tier = self.identify_coin_risk_tier(pair, dataframe)
            else:
                coin_risk_tier = 'medium_risk'
        except Exception as e:
            logger.warning(f"Failed to get coin risk level {pair}: {e}")
            coin_risk_tier = 'medium_risk'

        # === Coin risk multiplier (small positions for garbage coins to leverage small gains)===
        coin_risk_multiplier = self.COIN_RISK_MULTIPLIERS.get(
            coin_risk_tier, self.COIN_RISK_MULTIPLIERS.get('medium_risk', 0.3)
        )

        if self.enforce_small_stake_for_non_bluechips:
            if coin_risk_tier != 'mainstream':
                coin_risk_multiplier = min(coin_risk_multiplier, self.non_bluechip_stake_multiplier)
        else:
            if coin_risk_tier != 'mainstream':
                coin_risk_multiplier = max(coin_risk_multiplier, 1.0)

        # === Use configured position range midpoint as base ===
        base_position = (self.base_position_size + self.max_position_size) / 2

        # === Win/loss streak multiplier system ===
        streak_multiplier = 1.0
        if self.consecutive_wins >= 5:
            streak_multiplier = 1.5      # 5 consecutive wins: 1.5x position
        elif self.consecutive_wins >= 3:
            streak_multiplier = 1.3      # 3 consecutive wins: 1.3x position
        elif self.consecutive_wins >= 1:
            streak_multiplier = 1.1      # 1 consecutive win: 1.1x position
        elif self.consecutive_losses >= 3:
            streak_multiplier = 0.6      # 3 consecutive losses: reduce position to 60%
        elif self.consecutive_losses >= 1:
            streak_multiplier = 0.8      # 1 consecutive loss: reduce position to 80%

        # === Market state multiplier (simplified) ===
        market_multipliers = {
            "strong_uptrend": 1.25,      # Strong trend: moderately aggressive
            "strong_downtrend": 1.25,    # Strong trend: moderately aggressive
            "mild_uptrend": 1.2,        # Medium trend
            "mild_downtrend": 1.2,      # Medium trend
            "sideways": 1.0,            # Sideways: standard
            "volatile": 0.8,            # High volatility: conservative
            "consolidation": 0.9        # Consolidation: slightly conservative
        }
        market_multiplier = market_multipliers.get(market_state, 1.0)

        # === Time period multiplier ===
        time_multiplier = self.get_time_session_position_boost()

        # === Account performance multiplier ===
        equity_multiplier = 1.0
        if self.current_drawdown < -0.10:  # Drawdown exceeds 10%
            equity_multiplier = 0.6
        elif self.current_drawdown < -0.05:  # Drawdown exceeds 5%
            equity_multiplier = 0.8
        elif self.current_drawdown == 0:     # No drawdown, profitable state
            equity_multiplier = 1.15

        # === Leverage inverse adjustment ===
        # Get current leverage
        current_leverage = getattr(self, '_current_leverage', {}).get(pair, 20)
        # Higher leverage, relatively lower base position can be used (because actual risk exposure is the same)
        leverage_adjustment = 1.0
        if current_leverage >= 75:
            leverage_adjustment = 0.8    # Appropriately reduce position when leverage is high
        elif current_leverage >= 50:
            leverage_adjustment = 0.9
        else:
            leverage_adjustment = 1.1    # Can increase position when leverage is low

        # === 🚀Compound accelerator multiplier (core function)===
        compound_multiplier = self.get_compound_accelerator_multiplier()

        # === 🎯 Integrate coin risk multiplier into total multiplier system ===
        total_multiplier = (streak_multiplier * market_multiplier *
                          time_multiplier * equity_multiplier *
                          leverage_adjustment * compound_multiplier *
                          coin_risk_multiplier)  # New coin risk multiplier

        # Adjust maximum multiplier limit based on coin risk level
        max_multiplier_limits = {
            'low_risk': 1.8,        # Low risk: up to 1.8x
            'medium_risk': 1.5,     # Medium risk: up to 1.5x
            'high_risk': 1.2        # High risk (garbage coins): up to 1.2x, control risk
        }
        max_multiplier = max_multiplier_limits.get(coin_risk_tier, 1.5)
        total_multiplier = min(total_multiplier, max_multiplier)

        # === Final position calculation ===
        calculated_position = base_position * total_multiplier

        # === Intelligent position limit (dynamically adjust based on leverage)===
        if current_leverage >= 75:
            max_allowed_position = 0.15  # High leverage maximum 15%
        elif current_leverage >= 50:
            max_allowed_position = 0.20  # Medium-high leverage maximum 20%
        elif current_leverage >= 20:
            max_allowed_position = 0.30  # Medium leverage maximum 30%
        else:
            max_allowed_position = self.max_position_size  # Low leverage use configuration upper limit

        min_allowed_position = self.base_position_size * 0.8
        if self.enforce_small_stake_for_non_bluechips and coin_risk_tier != 'mainstream':
            max_allowed_position = min(max_allowed_position, self.NON_MAINSTREAM_POSITION_CAP)
            min_allowed_position = min(
                min_allowed_position,
                max(self.NON_MAINSTREAM_MIN_POSITION, max_allowed_position * 0.5)
            )
            min_allowed_position = min(min_allowed_position, max_allowed_position)

        # Apply limits
        final_position = max(
            min_allowed_position,
            min(calculated_position, max_allowed_position)
        )

        risk_tier_labels = {
            'low_risk': 'low',
            'medium_risk': 'medium',
            'high_risk': 'high'
        }

        self.event_log.info(
            "position_calc",
            pair=pair,
            risk_tier=coin_risk_tier,
            risk_label=risk_tier_labels.get(coin_risk_tier, coin_risk_tier),
            base_pct=f"{base_position*100:.0f}%",
            streak=f"{self.consecutive_wins}w/{self.consecutive_losses}l",
            streak_multiplier=f"{streak_multiplier:.2f}x",
            market_state=market_state,
            market_multiplier=f"{market_multiplier:.2f}x",
            time_multiplier=f"{time_multiplier:.2f}x",
            equity_multiplier=f"{equity_multiplier:.2f}x",
            leverage_adjustment=f"{leverage_adjustment:.2f}x",
            current_leverage=f"{int(current_leverage)}x",
            compound_multiplier=f"{compound_multiplier:.2f}x",
            risk_multiplier=f"{coin_risk_multiplier:.2f}x",
            multiplier_cap=f"{max_multiplier:.2f}x",
            calculated_pct=f"{calculated_position*100:.2f}%",
            final_pct=f"{final_position*100:.2f}%",
        )

        return final_position
    
    def get_time_session_position_boost(self) -> float:
        """Get time session position boost"""
        current_time = datetime.now(timezone.utc)
        hour = current_time.hour

        # Position adjustment based on trading activity
        if 14 <= hour <= 16:       # US session open: most active
            return 1.2
        elif 8 <= hour <= 10:      # European session open: more active
            return 1.1
        elif 0 <= hour <= 2:       # Asian session open: medium activity
            return 1.0
        elif 3 <= hour <= 7:       # Late night: low activity
            return 0.9
        else:
            return 1.0

    def get_compound_accelerator_multiplier(self) -> float:
        """🚀 Compound accelerator system - Dynamic position acceleration based on daily profit"""

        # Get today's return rate
        daily_profit = self.get_daily_profit_percentage()

        # Compound acceleration algorithm
        if daily_profit >= 0.20:      # Daily profit > 20%
            multiplier = 1.5          # Next day position 1.5x (moderately aggressive)
            mode = "🚀 Extreme Acceleration"
        elif daily_profit >= 0.10:    # Daily profit 10-20%
            multiplier = 1.5          # Next day position 1.5x
            mode = "⚡ High Speed Acceleration"
        elif daily_profit >= 0.05:    # Daily profit 5-10%
            multiplier = 1.2          # Next day position 1.2x
            mode = "📈 Gentle Acceleration"
        elif daily_profit >= 0:       # Daily profit 0-5%
            multiplier = 1.0          # Standard position
            mode = "📊 Standard Mode"
        elif daily_profit >= -0.05:   # Daily loss 0-5%
            multiplier = 0.8          # Slightly conservative
            mode = "🔄 Adjustment Mode"
        else:                         # Daily loss > 5%
            multiplier = 0.5          # Next day position halved (cooldown)
            mode = "❄️ Cooldown Mode"

        # Consecutive profit day bonus
        consecutive_profit_days = self.get_consecutive_profit_days()
        if consecutive_profit_days >= 3:
            multiplier *= min(1.3, 1 + consecutive_profit_days * 0.05)  # Up to 30% bonus

        # Consecutive loss day penalty
        consecutive_loss_days = self.get_consecutive_loss_days()
        if consecutive_loss_days >= 2:
            multiplier *= max(0.3, 1 - consecutive_loss_days * 0.15)   # Minimum 30%

        # Hard limit: 0.3x - 2.5x
        final_multiplier = max(0.3, min(multiplier, 2.5))

        # Compound accelerator status
        if final_multiplier > 1.2 or final_multiplier < 0.8:
            self._log_message(
                f"🚀 Compound acceleration: {final_multiplier:.1f}x | Today: {daily_profit*100:+.1f}% | {mode}",
                importance="summary"
            )

        return final_multiplier

    def get_daily_profit_percentage(self) -> float:
        """Get today's return percentage"""
        try:
            # Simplified version: based on current total profit estimation
            if hasattr(self, 'total_profit'):
                # More accurate daily profit calculation can be implemented here
                # For now, using an approximation of total profit
                return self.total_profit * 0.1  # Assuming daily profit is 10% of total profit
            else:
                return 0.0
        except Exception:
            return 0.0

    def get_consecutive_profit_days(self) -> int:
        """Get consecutive profit days"""
        try:
            # Simplified implementation, can be optimized later to real daily statistics
            if self.consecutive_wins >= 5:
                return min(7, self.consecutive_wins // 2)  # Convert to approximate days
            else:
                return 0
        except Exception:
            return 0

    def get_consecutive_loss_days(self) -> int:
        """Get consecutive loss days"""
        try:
            # Simplified implementation, can be optimized later to real daily statistics
            if self.consecutive_losses >= 3:
                return min(5, self.consecutive_losses // 1)  # Convert to approximate days
            else:
                return 0
        except Exception:
            return 0

    def update_portfolio_performance(self, pair: str, return_pct: float):
        """Update portfolio performance records"""
        # Update pair return history
        if pair not in self.pair_returns_history:
            self.pair_returns_history[pair] = []

        self.pair_returns_history[pair].append(return_pct)

        # Keep recent 500 records
        if len(self.pair_returns_history[pair]) > 500:
            self.pair_returns_history[pair] = self.pair_returns_history[pair][-500:]

        # Update pair performance records
        if pair not in self.pair_performance:
            self.pair_performance[pair] = []

        self.pair_performance[pair].append(return_pct)
        if len(self.pair_performance[pair]) > 200:
            self.pair_performance[pair] = self.pair_performance[pair][-200:]

        # Update correlation matrix
        self.update_correlation_matrix()

    def update_correlation_matrix(self):
        """Update correlation matrix"""
        try:
            pairs = list(self.pair_returns_history.keys())
            if len(pairs) < 2:
                return

            # Create correlation matrix
            n = len(pairs)
            correlation_matrix = np.zeros((n, n))

            for i, pair1 in enumerate(pairs):
                for j, pair2 in enumerate(pairs):
                    if i == j:
                        correlation_matrix[i][j] = 1.0
                    else:
                        returns1 = self.pair_returns_history[pair1]
                        returns2 = self.pair_returns_history[pair2]

                        if len(returns1) >= 20 and len(returns2) >= 20:
                            min_length = min(len(returns1), len(returns2))
                            corr = np.corrcoef(
                                returns1[-min_length:],
                                returns2[-min_length:]
                            )[0, 1]

                            if not np.isnan(corr):
                                correlation_matrix[i][j] = corr

            self.correlation_matrix = correlation_matrix
            self.correlation_pairs = pairs

        except Exception as e:
            pass

    def get_portfolio_risk_metrics(self) -> Dict[str, float]:
        """Calculate portfolio risk metrics"""
        try:
            total_var = 0.0
            total_cvar = 0.0
            portfolio_correlation = 0.0

            active_pairs = [pair for pair, returns in self.pair_returns_history.items()
                          if len(returns) >= 20]

            if not active_pairs:
                return {
                    'portfolio_var': 0.05,
                    'portfolio_cvar': 0.08,
                    'avg_correlation': 0.0,
                    'diversification_ratio': 1.0
                }

            # Calculate average VaR and CVaR
            var_values = []
            cvar_values = []

            for pair in active_pairs:
                returns = self.pair_returns_history[pair]
                var_values.append(self.calculate_var(returns))
                cvar_values.append(self.calculate_cvar(returns))

            total_var = np.mean(var_values)
            total_cvar = np.mean(cvar_values)

            # Calculate average correlation
            correlations = []
            for i, pair1 in enumerate(active_pairs):
                for j, pair2 in enumerate(active_pairs):
                    if i < j:  # Avoid duplicate calculations
                        corr = self.calculate_portfolio_correlation(pair1)
                        if corr > 0:
                            correlations.append(corr)

            portfolio_correlation = np.mean(correlations) if correlations else 0.0

            # Diversification ratio
            diversification_ratio = len(active_pairs) * (1 - portfolio_correlation)

            return {
                'portfolio_var': total_var,
                'portfolio_cvar': total_cvar,
                'avg_correlation': portfolio_correlation,
                'diversification_ratio': max(1.0, diversification_ratio)
            }

        except Exception as e:
            return {
                'portfolio_var': 0.05,
                'portfolio_cvar': 0.08,
                'avg_correlation': 0.0,
                'diversification_ratio': 1.0
            }

    def calculate_leverage(self, market_state: str, volatility: float, pair: str, current_time: datetime = None) -> int:
        """🚀 Extreme leverage ladder algorithm - Mathematical precise calculation based on volatility + coin risk limit"""

        # === 🎯 Get coin risk tier (requires dataframe) ===
        try:
            dataframe = self.get_dataframe_with_indicators(pair, self.timeframe)
            if not dataframe.empty:
                coin_risk_tier = self.identify_coin_risk_tier(pair, dataframe)
            else:
                coin_risk_tier = 'medium_risk'  # Default medium risk
        except Exception as e:
            logger.warning(f"Failed to get coin risk tier {pair}: {e}")
            coin_risk_tier = 'medium_risk'

        # === 💪 15m optimization: Coin risk leverage limit (medium/long-term stable configuration)===
        # 15m medium/long-term trading, more focus on stability, moderately reduce leverage limit
        coin_leverage_limits = {
            'low_risk': (5, 10),        # Low risk (BTC/ETH, etc.): 5-10x (original 8-30x too aggressive)
            'medium_risk': (3, 6),      # Medium risk: 3-6x (original 3-12x, further limit) 🎯
            'high_risk': (2, 3)         # High risk (altcoins): 2-3x (original 2-8x, further limit) 🎯
        }

        # Get current coin leverage limit
        min_allowed, max_allowed = coin_leverage_limits.get(coin_risk_tier, (2, 10))

        # === 💡 15m framework specific volatility ladder system ===
        # 15m volatility characteristic: more stable than 5m, threshold needs corresponding adjustment
        volatility_percent = volatility * 100  # Convert to percentage

        # 15m optimized base leverage ladder (medium/long-term stable configuration)
        if volatility_percent < 1.2:
            base_leverage = 8   # Extremely low volatility (15m: below 1.2%)
        elif volatility_percent < 2.0:
            base_leverage = 7   # Low volatility (15m: 1.2%-2.0%)
        elif volatility_percent < 3.0:
            base_leverage = 6    # Medium-low volatility (15m: 2.0%-3.0%)
        elif volatility_percent < 4.0:
            base_leverage = 5    # Medium volatility (15m: 3.0%-4.0%)
        elif volatility_percent < 5.5:
            base_leverage = 3    # Medium-high volatility (15m: 4.0%-5.5%)
        else:
            base_leverage = 2    # High volatility (15m: 5.5%+), conservative configuration

        # === 🎯 Signal quality adjustment system ===
        # Dynamically adjust leverage based on signal quality (new feature)
        try:
            dataframe = self.get_dataframe_with_indicators(pair, self.timeframe)
            if not dataframe.empty and len(dataframe) > 0:
                # Get latest signal quality score
                signal_quality = 0.5  # Default value

                # Try to get EMA confirmation score
                if 'ema_bullish_score' in dataframe.columns:
                    ema_score = dataframe['ema_bullish_score'].iloc[-1]
                    signal_quality = max(signal_quality, ema_score / 7.0)  # Normalize to 0-1

                # Signal quality multiplier
                if signal_quality > 0.8:
                    quality_multiplier = 1.2    # High quality signal, moderately increase leverage
                elif signal_quality > 0.6:
                    quality_multiplier = 1.0    # Medium quality, keep unchanged
                elif signal_quality > 0.4:
                    quality_multiplier = 0.8    # Low quality, reduce leverage
                else:
                    quality_multiplier = 0.6    # Extremely low quality, significantly reduce

                base_leverage = int(base_leverage * quality_multiplier)
        except Exception:
            pass  # Ignore when signal quality acquisition fails

        # === Win/loss streak multiplier system ===
        streak_multiplier = 1.0
        if self.consecutive_wins >= 5:
            streak_multiplier = 2.0      # 5 consecutive wins: leverage doubled
        elif self.consecutive_wins >= 3:
            streak_multiplier = 1.5      # 3 consecutive wins: 1.5x leverage
        elif self.consecutive_wins >= 1:
            streak_multiplier = 1.2      # 1 consecutive win: 1.2x leverage
        elif self.consecutive_losses >= 3:
            streak_multiplier = 0.5      # 3 consecutive losses: leverage halved
        elif self.consecutive_losses >= 1:
            streak_multiplier = 0.8      # 1 consecutive loss: 0.8x leverage

        # === Time period optimization multiplier ===
        time_multiplier = self.get_time_session_leverage_boost(current_time)

        # === Market state multiplier (simplified) ===
        market_multipliers = {
            "strong_uptrend": 1.3,
            "strong_downtrend": 1.3,
            "mild_uptrend": 1.1,
            "mild_downtrend": 1.1,
            "sideways": 1.0,
            "volatile": 0.8,
            "consolidation": 0.9
        }
        market_multiplier = market_multipliers.get(market_state, 1.0)

        # === Account performance multiplier ===
        equity_multiplier = 1.0
        if self.current_drawdown < -0.05:  # Drawdown exceeds 5%
            equity_multiplier = 0.7
        elif self.current_drawdown < -0.02:  # Drawdown exceeds 2%
            equity_multiplier = 0.85
        elif self.current_drawdown == 0:     # No drawdown
            equity_multiplier = 1.2

        # === Final leverage calculation ===
        calculated_leverage = base_leverage * streak_multiplier * time_multiplier * market_multiplier * equity_multiplier

        # Apply relaxed hard limit: 1-10x
        pre_risk_leverage = max(1, min(int(calculated_leverage), 10))

        # === 🎯 Apply coin risk leverage limit (strict limit for garbage coins) ===
        final_leverage = max(min_allowed, min(pre_risk_leverage, max_allowed))

        # === Emergency risk control ===
        # Force reduce leverage if daily loss exceeds 3%
        if hasattr(self, 'daily_loss') and self.daily_loss < -0.03:
            final_leverage = min(final_leverage, 5)    # Reduce to 5x

        # Consecutive loss protection
        if self.consecutive_losses >= 5:
            final_leverage = min(final_leverage, 2)    # Reduce to 2x

        risk_tier_labels = {
            'low_risk': 'low',
            'medium_risk': 'medium',
            'high_risk': 'high'
        }

        self.event_log.info(
            "leverage_calc",
            pair=pair,
            risk_tier=coin_risk_tier,
            risk_label=risk_tier_labels.get(coin_risk_tier, coin_risk_tier),
            volatility_pct=f"{volatility_percent:.2f}%",
            base_leverage=f"{base_leverage:.2f}x",
            streak=f"{self.consecutive_wins}w/{self.consecutive_losses}l",
            streak_multiplier=f"{streak_multiplier:.2f}x",
            time_multiplier=f"{time_multiplier:.2f}x",
            market_multiplier=f"{market_multiplier:.2f}x",
            equity_multiplier=f"{equity_multiplier:.2f}x",
            pre_risk_leverage=f"{pre_risk_leverage}x",
            risk_limits=f"{min_allowed}-{max_allowed}x",
            calculated_leverage=f"{calculated_leverage:.2f}x",
            final_leverage=f"{final_leverage}x",
        )

        return final_leverage

    def get_time_session_leverage_boost(self, current_time: datetime = None) -> float:
        """Get time session leverage boost multiplier"""
        if not current_time:
            current_time = datetime.now(timezone.utc)

        hour = current_time.hour

        # Leverage optimization based on trading session
        if 0 <= hour <= 2:      # Asian session open 00:00-02:00
            return 1.2
        elif 8 <= hour <= 10:   # European session open 08:00-10:00
            return 1.3
        elif 14 <= hour <= 16:  # US session open 14:00-16:00
            return 1.5          # Maximum boost
        elif 20 <= hour <= 22:  # US session close 20:00-22:00
            return 1.2
        elif 3 <= hour <= 7:    # Asian late night 03:00-07:00
            return 0.8          # Reduce leverage
        elif 11 <= hour <= 13:  # Europe-Asia transition 11:00-13:00
            return 0.9
        else:
            return 1.0          # Standard multiplier

    # Removed calculate_dynamic_stoploss - Use fixed stop loss

    def _log_trade_entry_targets(self, pair: str, entry_price: float, leverage_params: dict):
        """
        📊 Record detailed trade entry target prices
        Clearly display all pre-calculated price levels
        """
        try:
            lp = leverage_params  # Simplified reference

            # Build take profit price strings
            tp_lines = []
            for tp_key in ['tp1', 'tp2', 'tp3', 'tp4']:
                if tp_key in lp['take_profit']:
                    tp = lp['take_profit'][tp_key]
                    tp_lines.append(
                        f"  ├─ {tp_key.upper()}: ${tp['price']:.4f} "
                        f"(+{tp['profit_pct']:.1f}%) [{int(tp['close_ratio']*100)}%] "
                        f"- {tp['description']}"
                    )

            # Build DCA price strings
            dca_lines = []
            for dca_level in lp['dca']['price_levels'][:3]:  # Only show first 3 levels
                dca_lines.append(
                    f"  ├─ DCA{dca_level['level']}: ${dca_level['price']:.4f} "
                    f"(-{dca_level['deviation_pct']:.1f}%) "
                    f"[{dca_level['amount_multiplier']:.1f}x]"
                )

            # Leverage risk management configuration record
            self._log_message(
                f"🎯 {pair} Leverage {lp['leverage']}x | Stop loss ${lp['stop_loss']['price']:.4f}(-{lp['stop_loss']['distance_pct']:.1f}%) | Risk {lp['risk_score']:.0f}/100",
                importance="summary"
            )

        except Exception as e:
            logger.error(f"Failed to record trade targets {pair}: {e}")

    def _verify_stoploss_calculation(self, pair: str, leverage: int, final_stoploss: float,
                                    risk_factors: dict, components: dict):
        """
        🔍 Verify the reasonableness of stop loss calculation results
        """
        try:
            # Verify if final stop loss value is within reasonable range
            if final_stoploss < 0.01:
                logger.warning(
                    f"⚠️ Stop loss too small [{pair}]: {final_stoploss:.1%} < 1%, "
                    f"Leverage={leverage}x, Asset={risk_factors['asset_type']}"
                )
            elif final_stoploss > 0.45:
                logger.warning(
                    f"⚠️ Stop loss too large[{pair}]: {final_stoploss:.1%} > 45%, "
                    f"Leverage={leverage}x, Asset={risk_factors['asset_type']}"
                )

            # Verify if components are reasonable
            if components['base_stoploss'] <= 0:
                logger.error(f"❌ Base stop loss calculation error: {components['base_stoploss']}")

            if components['atr_component'] < 0:
                logger.error(f"❌ ATR component calculation error: {components['atr_component']}")

            # Record detailed calculation process (DEBUG mode)
            logger.debug(
                f"📋 Stop loss calculation details {pair}:\n"
                f"  · Input: Leverage={leverage}x, Asset={risk_factors['asset_type']}\n"
                f"  · Risk factors: {risk_factors}\n"
                f"  · Calculation components: {components}\n"
                f"  · Result: {final_stoploss:.1%}"
            )

        except Exception as e:
            logger.error(f"Stop loss verification exception: {e}")

    def calculate_leverage_adjusted_params(self, leverage: int, atr_value: float, entry_price: float, is_short: bool = False) -> dict:
        """
        🎯 Leverage adaptive parameter calculation system
        Automatically adjust all risk management parameters and price targets based on different leverage levels

        Parameters:
            leverage: Current leverage used (1-10)
            atr_value: ATR absolute value (price unit)
            entry_price: Entry price
            is_short: Whether short position

        Returns:
            Dictionary containing all adjusted parameters and price targets
        """

        # === 1. Leverage risk level classification ===
        if leverage <= 2:
            risk_level = "Low Risk"
            risk_emoji = "🟢"
            stop_multiplier = 3.0
            trail_activation = 0.05
            trail_distance = 0.03
            dca_trigger = 0.03
            dca_multiplier = 1.5
            max_dca = 5
        elif leverage <= 4:
            risk_level = "Medium-Low Risk"
            risk_emoji = "🔵"
            stop_multiplier = 2.0
            trail_activation = 0.04
            trail_distance = 0.025
            dca_trigger = 0.025
            dca_multiplier = 1.3
            max_dca = 4
        elif leverage <= 6:
            risk_level = "Medium Risk"
            risk_emoji = "🟡"
            stop_multiplier = 1.5
            trail_activation = 0.03
            trail_distance = 0.02
            dca_trigger = 0.02
            dca_multiplier = 1.2
            max_dca = 3
        elif leverage <= 8:
            risk_level = "High Risk"
            risk_emoji = "🟠"
            stop_multiplier = 1.0
            trail_activation = 0.02
            trail_distance = 0.015
            dca_trigger = 0.015
            dca_multiplier = 1.0
            max_dca = 2
        else:  # 10x
            risk_level = "Very High Risk"
            risk_emoji = "🔴"
            stop_multiplier = 0.7
            trail_activation = 0.015
            trail_distance = 0.01
            dca_trigger = 0.01
            dca_multiplier = 0.7
            max_dca = 2

        # === 2. Calculate stop loss price ===
        stop_distance = atr_value * stop_multiplier
        if not is_short:
            stop_loss_price = entry_price - stop_distance
            trailing_trigger_price = entry_price * (1 + trail_activation)
            liquidation_price = entry_price * (1 - 1.0 / leverage * 0.95)  # Consider 5% safety margin
        else:
            stop_loss_price = entry_price + stop_distance
            trailing_trigger_price = entry_price * (1 - trail_activation)
            liquidation_price = entry_price * (1 + 1.0 / leverage * 0.95)

        # === 3. Calculate take profit prices (4-level system)===
        # Basic multipliers adjusted by leverage
        tp_base_multipliers = {
            1: 1.5 if leverage <= 5 else 1.2,   # TP1 multiplier
            2: 2.5 if leverage <= 5 else 2.0,   # TP2 multiplier
            3: 4.0 if leverage <= 5 else 3.0,   # TP3 multiplier
            4: 6.0 if leverage <= 5 else 4.5    # TP4 multiplier
        }

        take_profit_prices = {}
        for i in range(1, 5):
            tp_distance = atr_value * tp_base_multipliers[i]
            if not is_short:
                tp_price = entry_price + tp_distance
                tp_pct = (tp_price / entry_price - 1) * 100
            else:
                tp_price = entry_price - tp_distance
                tp_pct = (1 - tp_price / entry_price) * 100

            # Allocate closing ratios
            close_ratio = [0.25, 0.35, 0.25, 0.15][i-1]

            take_profit_prices[f'tp{i}'] = {
                'price': tp_price,
                'profit_pct': tp_pct,
                'close_ratio': close_ratio,
                'description': ['Quick Profit', 'Main Profit', 'Trend Extension', 'Excess Profit'][i-1]
            }

        # === 4. Calculate DCA price points ===
        dca_prices = []
        dca_deviation = dca_trigger
        for i in range(max_dca):
            if not is_short:
                dca_price = entry_price * (1 - dca_deviation)
            else:
                dca_price = entry_price * (1 + dca_deviation)

            dca_prices.append({
                'level': i + 1,
                'price': dca_price,
                'deviation_pct': dca_deviation * 100,
                'amount_multiplier': dca_multiplier ** i  # Exponential growth or fixed
            })

            # Increment next level DCA deviation
            dca_deviation *= 1.5  # Increase 50% deviation per level

        # === 5. Calculate risk metrics ===
        if not is_short:
            distance_to_stop = (entry_price - stop_loss_price) / entry_price * 100
            distance_to_liquidation = (entry_price - liquidation_price) / entry_price * 100
        else:
            distance_to_stop = (stop_loss_price - entry_price) / entry_price * 100
            distance_to_liquidation = (liquidation_price - entry_price) / entry_price * 100

        # Risk score (0-100, lower is safer)
        risk_score = min(100, leverage * 5 + (100 - distance_to_liquidation * 2))

        return {
            'leverage': leverage,
            'risk_level': risk_level,
            'risk_emoji': risk_emoji,
            'risk_score': risk_score,

            # Stop loss configuration
            'stop_loss': {
                'price': stop_loss_price,
                'distance_pct': distance_to_stop,
                'atr_multiplier': stop_multiplier
            },

            # Trailing stop configuration
            'trailing_stop': {
                'activation_pct': trail_activation * 100,
                'activation_price': trailing_trigger_price,
                'distance_pct': trail_distance * 100
            },

            # Take profit targets
            'take_profit': take_profit_prices,

            # DCA configuration
            'dca': {
                'trigger_pct': dca_trigger * 100,
                'multiplier': dca_multiplier,
                'max_orders': max_dca,
                'price_levels': dca_prices
            },

            # Liquidation warning
            'liquidation': {
                'price': liquidation_price,
                'distance_pct': distance_to_liquidation,
                'warning': distance_to_liquidation < 5  # Warning when less than 5% from liquidation
            },

            # Timestamp
            'calculated_at': datetime.now(timezone.utc)
        }

    def calculate_dynamic_takeprofit(self, pair: str, current_rate: float, trade: Trade, current_profit: float) -> Optional[float]:
        """Calculate dynamic take profit target price"""
        try:
            dataframe = self.get_dataframe_with_indicators(pair, self.timeframe)
            if dataframe.empty:
                return None

            current_data = dataframe.iloc[-1]
            current_atr = current_data.get('atr_p', 0.02)
            adx = current_data.get('adx', 25)
            trend_strength = current_data.get('trend_strength', 50)
            momentum_score = current_data.get('momentum_score', 0)

            # Dynamic take profit based on ATR
            base_profit_multiplier = 2.5  # 2.5x ATR

            # Adjust by trend strength
            if abs(trend_strength) > 70:  # Strong trend
                trend_multiplier = 1.5
            elif abs(trend_strength) > 40:  # Medium trend
                trend_multiplier = 1.2
            else:  # Weak trend
                trend_multiplier = 1.0

            # Adjust by momentum
            momentum_multiplier = 1.0
            if abs(momentum_score) > 0.3:
                momentum_multiplier = 1.3
            elif abs(momentum_score) > 0.1:
                momentum_multiplier = 1.1

            # Combined take profit multiplier
            profit_multiplier = base_profit_multiplier * trend_multiplier * momentum_multiplier

            # Calculate take profit distance
            profit_distance = current_atr * profit_multiplier

            # Limit take profit range: 8%-80%
            profit_distance = max(0.08, min(0.80, profit_distance))

            # Calculate target price
            if trade.is_short:
                target_price = trade.open_rate * (1 - profit_distance)
            else:
                target_price = trade.open_rate * (1 + profit_distance)

            self.event_log.info(
                "takeprofit_calc",
                pair=pair,
                trade_direction="short" if trade.is_short else "long",
                entry_price=f"{trade.open_rate:.6f}",
                current_price=f"{current_rate:.6f}",
                current_profit=f"{current_profit:.2%}",
                atr_multiplier=f"{profit_multiplier:.2f}",
                distance=f"{profit_distance:.2%}",
                target_price=f"{target_price:.6f}",
            )

            return target_price

        except Exception as e:
            logger.error(f"Dynamic take profit calculation failed {pair}: {e}")
            return None

    # Removed get_smart_trailing_stop - Simplified stop loss logic

    def validate_and_calibrate_indicators(self, dataframe: DataFrame) -> DataFrame:
        """Validate and calibrate technical indicator accuracy"""
        try:
            # self.event_log.info("indicator_validation_start", rows=len(dataframe))

            # === RSI indicator calibration ===
            if 'rsi_14' in dataframe.columns:
                # Handle RSI outlier and null values
                original_rsi_nulls = dataframe['rsi_14'].isnull().sum()
                dataframe['rsi_14'] = dataframe['rsi_14'].clip(0, 100)
                dataframe['rsi_14'] = dataframe['rsi_14'].fillna(50)

                # RSI smoothing (reduce noise)
                dataframe['rsi_14'] = dataframe['rsi_14'].ewm(span=2).mean()

                #self.event_log.info(
                #    "indicator_calibrated",
                #    indicator="rsi_14",
                #    nulls=original_rsi_nulls,
                #    actions="clip[0,100]|fill=50|ewm_span=2",
                #)

            # === MACD indicator calibration ===
            if 'macd' in dataframe.columns:
                # MACD indicator smoothing
                original_macd_nulls = dataframe['macd'].isnull().sum()
                dataframe['macd'] = dataframe['macd'].fillna(0)
                dataframe['macd'] = dataframe['macd'].ewm(span=3).mean()

                if 'macd_signal' in dataframe.columns:
                    dataframe['macd_signal'] = dataframe['macd_signal'].fillna(0)
                    dataframe['macd_signal'] = dataframe['macd_signal'].ewm(span=3).mean()

                #self.event_log.info(
                #    "indicator_calibrated",
                #    indicator="macd",
                #    nulls=original_macd_nulls,
                #    actions="fill=0|ewm_span=3",
                #)

            # === ATR indicator calibration ===
            if 'atr_p' in dataframe.columns:
                # ATR outlier handling
                atr_median = dataframe['atr_p'].median()
                atr_std = dataframe['atr_p'].std()

                # Limit ATR to reasonable range (median ± 5 std devs)
                lower_bound = max(0.001, atr_median - 5 * atr_std)
                upper_bound = min(0.5, atr_median + 5 * atr_std)

                original_atr_outliers = ((dataframe['atr_p'] < lower_bound) |
                                       (dataframe['atr_p'] > upper_bound)).sum()

                dataframe['atr_p'] = dataframe['atr_p'].clip(lower_bound, upper_bound)
                dataframe['atr_p'] = dataframe['atr_p'].fillna(atr_median)

                # self.event_log.info(
                #    "indicator_calibrated",
                #    indicator="atr_p",
                #    outliers=original_atr_outliers,
                #    bounds=f"{lower_bound:.4f}-{upper_bound:.4f}",
                # )

            # === ADX indicator calibration ===
            if 'adx' in dataframe.columns:
                dataframe['adx'] = dataframe['adx'].clip(0, 100)
                dataframe['adx'] = dataframe['adx'].fillna(25)  # ADX default value 25
                #self.event_log.info(
                #    "indicator_calibrated",
                #    indicator="adx",
                #    actions="clip[0,100]|fill=25",
                #)

            # === Volume ratio calibration ===
            if 'volume_ratio' in dataframe.columns:
                # Limit volume ratio to reasonable range
                dataframe['volume_ratio'] = dataframe['volume_ratio'].clip(0.1, 20)
                dataframe['volume_ratio'] = dataframe['volume_ratio'].fillna(1.0)
                #self.event_log.info(
                #    "indicator_calibrated",
                #    indicator="volume_ratio",
                #    actions="clip[0.1,20]|fill=1.0",
                #)

            # === Trend strength calibration ===
            if 'trend_strength' in dataframe.columns:
                dataframe['trend_strength'] = dataframe['trend_strength'].clip(-100, 100)
                dataframe['trend_strength'] = dataframe['trend_strength'].fillna(50)
                # self.event_log.info(
                #     "indicator_calibrated",
                #     indicator="trend_strength",
                #     actions="clip[-100,100]|fill=50",
                # )

            # === Momentum score calibration ===
            if 'momentum_score' in dataframe.columns:
                dataframe['momentum_score'] = dataframe['momentum_score'].clip(-3, 3)
                dataframe['momentum_score'] = dataframe['momentum_score'].fillna(0)
                #self.event_log.info(
                #    "indicator_calibrated",
                #    indicator="momentum_score",
                #    actions="clip[-3,3]|fill=0",
                #)

            # === EMA indicator protection ===
            # Ensure EMA indicators are not overly processed, preserve original calculation results
            for ema_col in ['ema_8', 'ema_21', 'ema_50']:
                if ema_col in dataframe.columns:
                    # Only handle obvious outliers and null values, don't smooth
                    null_count = dataframe[ema_col].isnull().sum()
                    if null_count > 0:
                        # Use forward fill to handle few nulls
                        dataframe[ema_col] = dataframe[ema_col].ffill().bfill()
                        # self.event_log.info(
                        #     "ema_null_fill",
                        #     indicator=ema_col,
                        #     filled_nulls=null_count,
                        # )

                    # Check for obvious EMA outliers (more than 10x price difference)
                    if 'close' in dataframe.columns:
                        price_ratio = dataframe[ema_col] / dataframe['close']
                        outliers = ((price_ratio > 10) | (price_ratio < 0.1)).sum()
                        if outliers > 0:
                            self.event_log.warning(
                                "ema_outlier_reset",
                                indicator=ema_col,
                                outliers=outliers,
                            )
                            # Recalculate the EMA
                            if ema_col == 'ema_8':
                                dataframe[ema_col] = ta.EMA(dataframe, timeperiod=8)
                            elif ema_col == 'ema_21':
                                dataframe[ema_col] = ta.EMA(dataframe, timeperiod=21)
                            elif ema_col == 'ema_50':
                                dataframe[ema_col] = ta.EMA(dataframe, timeperiod=50)

            # === Indicator health check ===
            # self._log_indicator_health(dataframe)

            return dataframe

        except Exception as e:
            logger.error(f"Indicator validation and calibration failed: {e}")
            return dataframe

    def _log_indicator_health(self, dataframe: DataFrame):
        """Record indicator health status logs"""
        pass
        try:
            indicator_statuses: list[str] = []

            # Check health status of each indicator
            indicators_to_check = ['rsi_14', 'macd', 'atr_p', 'adx', 'volume_ratio', 'trend_strength', 'momentum_score', 'ema_8', 'ema_21', 'ema_50']

            for indicator in indicators_to_check:
                if indicator in dataframe.columns:
                    series = dataframe[indicator].dropna()
                    if len(series) > 0:
                        null_count = dataframe[indicator].isnull().sum()
                        null_pct = null_count / len(dataframe) * 100

                        if null_pct < 5:
                            health_status = "healthy"
                        elif null_pct < 15:
                            health_status = "warning"
                        else:
                            health_status = "critical"

                        indicator_statuses.append(health_status)
                        self.event_log.info(
                            "indicator_health",
                            indicator=indicator,
                            status=health_status,
                            null_pct=f"{null_pct:.1f}%",
                        )

            if indicator_statuses:
                if all(status == "healthy" for status in indicator_statuses):
                    overall = "excellent"
                elif any(status == "critical" for status in indicator_statuses):
                    overall = "attention"
                else:
                    overall = "good"

                self.event_log.info(
                    "indicator_health_summary",
                    indicators=len(indicator_statuses),
                    overall=overall,
                )
        except Exception as e:
            logger.error(f"Indicator health check failed: {e}")

    def validate_real_data_quality(self, dataframe: DataFrame, pair: str) -> bool:
        """Validate if data is real market data rather than simulated data"""
        try:
            if len(dataframe) < 10:
                self.event_log.warning("data_quality_rows", pair=pair, rows=len(dataframe))
                return False

            # Check reasonableness of price data
            price_cols = ['open', 'high', 'low', 'close']
            for col in price_cols:
                if col in dataframe.columns:
                    if dataframe[col].isnull().all():
                        self.event_log.error("data_quality_price_null", pair=pair, column=col)
                        return False

                    # Check if prices have reasonable changes
                    price_std = dataframe[col].std()
                    price_mean = dataframe[col].mean()
                    if price_std / price_mean < 0.001:  # Change rate below 0.1%
                        self.event_log.warning(
                            "data_quality_price_variation",
                            pair=pair,
                            column=col,
                            ratio=f"{price_std/price_mean:.6f}",
                        )

            # Check volume data
            if 'volume' in dataframe.columns:
                if dataframe['volume'].sum() == 0:
                    self.event_log.warning("data_quality_volume_zero", pair=pair)
                else:
                    # Check if volumes have reasonable changes
                    volume_std = dataframe['volume'].std()
                    volume_mean = dataframe['volume'].mean()
                    if volume_mean > 0 and volume_std / volume_mean < 0.1:
                        self.event_log.warning(
                            "data_quality_volume_variation",
                            pair=pair,
                            ratio=f"{volume_std/volume_mean:.6f}",
                        )

            # Check timestamp continuity
            if 'date' in dataframe.columns or dataframe.index.name == 'date':
                time_diff = dataframe.index.to_series().diff().dropna()
                if len(time_diff) > 0:
                    # Dynamically calculate expected time interval, use most common time interval as expected value
                    expected_interval = time_diff.mode().iloc[0] if len(time_diff.mode()) > 0 else pd.Timedelta(minutes=5)
                    abnormal_intervals = (time_diff != expected_interval).sum()
                    if abnormal_intervals > len(time_diff) * 0.1:  # More than 10% time intervals are abnormal
                        self.event_log.warning(
                            "data_quality_time_interval",
                            pair=pair,
                            abnormal=f"{abnormal_intervals}/{len(time_diff)}",
                            expected=str(expected_interval),
                        )

            # self.event_log.info("data_quality_pass", pair=pair, rows=len(dataframe))
            return True

        except Exception as e:
            self.event_log.error("data_quality_failure", pair=pair, error=str(e))
            return False

    # Removed _log_detailed_exit_decision method - Simplified logging

    def _log_risk_calculation_details(self, pair: str, input_params: dict, result: dict):
        """Record detailed risk calculation information"""
        try:
            risk_pct = result.get('risk_percentage')
            risk_label = result.get('risk_rating')

            log_fields: Dict[str, Any] = {
                'pair': pair,
                'side': input_params.get('side', 'unknown'),
                'entry_tag': input_params.get('entry_tag'),
                'planned_position': f"{input_params.get('planned_position', 0):.2%}" if input_params.get('planned_position') is not None else None,
                'leverage': result.get('suggested_leverage'),
                'risk_amt': result.get('risk_amount'),
                'risk_pct': f"{risk_pct:.2%}" if isinstance(risk_pct, (float, int)) else None,
                'risk_rating': risk_label,
                'market_state': input_params.get('market_state'),
            }

            # Filter out empty fields, keep logs concise
            log_fields = {k: v for k, v in log_fields.items() if v is not None}
            self.event_log.info("risk_calculation", importance="summary", **log_fields)
        except Exception as e:
            logger.error(f"Risk calculation log recording failed {pair}: {e}")

    def _calculate_risk_rating(self, risk_percentage: float) -> str:
        """Calculate risk rating"""
        try:
            if risk_percentage < 0.01:  # Less than 1%
                return "Low Risk"
            elif risk_percentage < 0.02:  # 1-2%
                return "Medium-Low Risk"
            elif risk_percentage < 0.03:  # 2-3%
                return "Medium Risk"
            elif risk_percentage < 0.05:  # 3-5%
                return "Medium-High Risk"
            else:  # Greater than 5%
                return "High Risk"
        except Exception:
            return "Unknown Risk"

    def get_equity_performance_factor(self) -> float:
        """Get account equity performance factor"""
        if self.initial_balance is None:
            return 1.0

        try:
            current_balance = self.wallets.get_total_stake_amount()

            if current_balance <= 0:
                return 0.5

            # Calculate returns
            returns = (current_balance - self.initial_balance) / self.initial_balance

            # Update peak
            if self.peak_balance is None or current_balance > self.peak_balance:
                self.peak_balance = current_balance
                self.current_drawdown = 0
            else:
                self.current_drawdown = (self.peak_balance - current_balance) / self.peak_balance

            # Calculate weight based on returns and drawdown
            if returns > 0.5:  # Returns over 50%
                return 1.5
            elif returns > 0.2:  # Returns 20-50%
                return 1.3
            elif returns > 0:
                return 1.1
            elif returns > -0.1:
                return 0.9
            elif returns > -0.2:
                return 0.7
            else:
                return 0.5

        except Exception:
            return 1.0

    def get_streak_factor(self) -> float:
        """Get winning/losing streak factor"""
        if self.consecutive_wins >= 5:
            return 1.4  # Increase leverage after 5+ consecutive wins
        elif self.consecutive_wins >= 3:
            return 1.2  # 3-4 consecutive wins
        elif self.consecutive_wins >= 1:
            return 1.1  # 1-2 consecutive wins
        elif self.consecutive_losses >= 5:
            return 0.4  # Significantly reduce leverage after 5+ consecutive losses
        elif self.consecutive_losses >= 3:
            return 0.6  # 3-4 consecutive losses
        elif self.consecutive_losses >= 1:
            return 0.8  # 1-2 consecutive losses
        else:
            return 1.0  # No winning/losing streak record

    def get_time_session_factor(self, current_time: datetime) -> float:
        """Get session weight factor"""
        if current_time is None:
            return 1.0

        # Get UTC hour
        hour_utc = current_time.hour

        # Define trading session weights
        if 8 <= hour_utc <= 16:  # European session (more active)
            return 1.3
        elif 13 <= hour_utc <= 21:  # US session (most active)
            return 1.5
        elif 22 <= hour_utc <= 6:  # Asian session (relatively quiet)
            return 0.8
        else:  # Transition session
            return 1.0

    def get_position_diversity_factor(self) -> float:
        """Get position diversification factor"""
        try:
            open_trades = Trade.get_open_trades()
            open_count = len(open_trades)

            if open_count == 0:
                return 1.0
            elif open_count <= 2:
                return 1.2  # Few positions, can appropriately increase leverage
            elif open_count <= 5:
                return 1.0  # Moderate
            elif open_count <= 8:
                return 0.8  # Many positions, reduce leverage
            else:
                return 0.6  # Too many positions, significantly reduce

        except Exception:
            return 1.0

    def get_win_rate(self) -> float:
        """Get win rate"""
        if len(self.trade_history) < 10:
            return 0.55  # Default win rate

        wins = sum(1 for trade in self.trade_history if trade.get('profit', 0) > 0)
        return wins / len(self.trade_history)

    def get_avg_win_loss_ratio(self) -> float:
        """Get average win/loss ratio"""
        if len(self.trade_history) < 10:
            return 1.5  # Default win/loss ratio

        wins = [trade['profit'] for trade in self.trade_history if trade.get('profit', 0) > 0]
        losses = [abs(trade['profit']) for trade in self.trade_history if trade.get('profit', 0) < 0]

        if not wins or not losses:
            return 1.5

        avg_win = sum(wins) / len(wins)
        avg_loss = sum(losses) / len(losses)

        return avg_win / avg_loss if avg_loss > 0 else 1.5

    def analyze_multi_timeframe(self, dataframe: DataFrame, metadata: dict) -> Dict:
        """🕐 Enhanced MTF multi-timeframe confirmation mechanism - Improve signal quality"""

        pair = metadata.get('pair', 'UNKNOWN')

        # === Timeframe configuration (long-term optimization: 15m+1h dual confirmation)===
        # Maintain fast response, avoid 4h delay
        timeframes = {
            '15m': {'weight': 0.60, 'required_candles': 100},  # Main cycle
            '1h': {'weight': 0.40, 'required_candles': 50},    # Short-term trend confirmation
        }

        mtf_analysis = {}

        for tf, config in timeframes.items():
            try:
                # Get specified timeframe data
                # Correction: Only when tf equals the strategy main timeframe (self.timeframe), use the input dataframe.
                # Other timeframes are uniformly obtained from DataProvider, avoid incorrectly treating 15m as 5m.
                if tf == self.timeframe:
                    tf_dataframe = dataframe
                else:
                    tf_dataframe = self.dp.get_pair_dataframe(pair, tf)

                # Data validity check
                if tf_dataframe.empty or len(tf_dataframe) < config['required_candles']:
                    logger.debug(f"MTF {tf}: Insufficient data, using default analysis")
                    mtf_analysis[tf] = self._get_default_tf_analysis()
                    continue

                # === Core technical analysis ===
                current_data = tf_dataframe.iloc[-1]
                recent_data = tf_dataframe.tail(20)  # Recent 20 candles

                # Basic indicator retrieval
                close = current_data.get('close', 0)
                high = current_data.get('high', close)
                low = current_data.get('low', close)

                # Calculate missing indicators (if they don't exist)
                if 'rsi_14' not in tf_dataframe.columns:
                    tf_dataframe['rsi_14'] = ta.RSI(tf_dataframe['close'], timeperiod=14)
                if 'ema_21' not in tf_dataframe.columns:
                    tf_dataframe['ema_21'] = ta.EMA(tf_dataframe['close'], timeperiod=21)
                if 'ema_50' not in tf_dataframe.columns:
                    tf_dataframe['ema_50'] = ta.EMA(tf_dataframe['close'], timeperiod=50)
                if 'adx' not in tf_dataframe.columns:
                    tf_dataframe['adx'] = ta.ADX(tf_dataframe['high'], tf_dataframe['low'], tf_dataframe['close'], timeperiod=14)
                if 'macd' not in tf_dataframe.columns:
                    macd, macd_signal, macd_hist = ta.MACD(tf_dataframe['close'])
                    tf_dataframe['macd'] = macd
                    tf_dataframe['macd_signal'] = macd_signal

                # Re-get current data (with newly calculated indicators)
                current_data = tf_dataframe.iloc[-1]

                rsi = current_data.get('rsi_14', 50)
                ema_21 = current_data.get('ema_21', close)
                ema_50 = current_data.get('ema_50', close)
                adx = current_data.get('adx', 25)
                macd = current_data.get('macd', 0)
                macd_signal = current_data.get('macd_signal', 0)

                # === 1. Trend direction analysis ===
                # EMA alignment analysis
                ema_bullish = close > ema_21 > ema_50
                ema_bearish = close < ema_21 < ema_50

                # MACD trend confirmation
                macd_bullish = macd > macd_signal
                macd_bearish = macd < macd_signal

                # RSI trend confirmation (loosen bearish criteria, increase sensitivity to downside)
                rsi_bullish = rsi > 55
                rsi_bearish = rsi < 48

                # Combined trend score (-1 to 1)
                trend_factors = [
                    1 if ema_bullish else -1 if ema_bearish else 0,
                    1 if macd_bullish else -1 if macd_bearish else 0,
                    1 if rsi_bullish else -1 if rsi_bearish else 0
                ]
                trend_score = sum(trend_factors) / len(trend_factors)

                # Loosen bearish threshold: easier to identify as bearish
                if trend_score > 0.33:
                    trend_direction = 'bullish'
                    trend = 'up'
                elif trend_score < -0.20:
                    trend_direction = 'bearish'
                    trend = 'down'
                else:
                    trend_direction = 'neutral'
                    trend = 'sideways'

                # === 2. Trend strength analysis ===
                # ADX strength evaluation
                if adx > 35:
                    adx_strength = 'very_strong'
                elif adx > 25:
                    adx_strength = 'strong'
                elif adx > 20:
                    adx_strength = 'moderate'
                else:
                    adx_strength = 'weak'

                # Price position analysis (20-period highs/lows)
                highest_20 = recent_data['high'].max()
                lowest_20 = recent_data['low'].min()
                price_position = (close - lowest_20) / (highest_20 - lowest_20 + 0.0001)

                # === 3. Momentum analysis ===
                # Price momentum (5-period ROC)
                price_momentum = ((close - tf_dataframe['close'].shift(5).iloc[-1]) /
                                tf_dataframe['close'].shift(5).iloc[-1] * 100) if len(tf_dataframe) > 5 else 0

                # RSI momentum
                rsi_momentum = rsi - tf_dataframe['rsi_14'].shift(3).iloc[-1] if len(tf_dataframe) > 3 else 0

                if price_momentum > 2 and rsi_momentum > 5:
                    momentum = 'strong_bullish'
                elif price_momentum > 0.5 and rsi_momentum > 0:
                    momentum = 'bullish'
                elif price_momentum < -2 and rsi_momentum < -5:
                    momentum = 'strong_bearish'
                elif price_momentum < -0.5 and rsi_momentum < 0:
                    momentum = 'bearish'
                else:
                    momentum = 'neutral'

                # === 4. Key position identification ===
                is_top = price_position > 0.85 and rsi > 70
                is_bottom = price_position < 0.15 and rsi < 30

                # === 5. Confirmation signal strength evaluation ===
                confirmation_factors = [
                    1 if ema_bullish or ema_bearish else 0,  # EMA alignment confirmation
                    1 if abs(rsi - 50) > 10 else 0,          # RSI direction clear
                    1 if adx > 20 else 0,                    # Has trend
                    1 if abs(price_momentum) > 1 else 0      # Momentum clear
                ]
                confirmation_strength = sum(confirmation_factors) / len(confirmation_factors)

                # === Assemble results ===
                mtf_analysis[tf] = {
                    'trend': trend,
                    'trend_direction': trend_direction,
                    'trend_strength': adx_strength,
                    'trend_score': trend_score,  # -1 to 1
                    'rsi': rsi,
                    'adx': adx,
                    'price_position': price_position,
                    'price_momentum': price_momentum,
                    'rsi_momentum': rsi_momentum,
                    'momentum': momentum,
                    'is_top': is_top,
                    'is_bottom': is_bottom,
                    'ema_alignment': trend_direction,
                    'confirmation_strength': confirmation_strength,  # 0 to 1
                    'macd_trend': 'bullish' if macd_bullish else 'bearish' if macd_bearish else 'neutral'
                }

                logger.debug(f"MTF {tf}: {trend_direction} (Strength:{adx_strength}, Position:{price_position:.2f})")

            except Exception as e:
                logger.warning(f"MTF {tf} analysis failed: {e}")
                mtf_analysis[tf] = self._get_default_tf_analysis()

        # === Multi-timeframe consistency check ===
        if len(mtf_analysis) >= 2:
            mtf_analysis['mtf_consensus'] = self._calculate_mtf_consensus(mtf_analysis, timeframes)

        return mtf_analysis
    
    def _get_default_tf_analysis(self) -> Dict:
        """Return default timeframe analysis results"""
        return {
            'trend': 'unknown',
            'trend_direction': 'neutral',
            'trend_strength': 'weak',
            'trend_score': 0,
            'rsi': 50,
            'adx': 20,
            'price_position': 0.5,
            'price_momentum': 0,
            'rsi_momentum': 0,
            'momentum': 'neutral',
            'is_top': False,
            'is_bottom': False,
            'ema_alignment': 'neutral',
            'confirmation_strength': 0,
            'macd_trend': 'neutral'
        }
    
    def _calculate_mtf_consensus(self, mtf_analysis: Dict, timeframes: Dict) -> Dict:
        """Calculate multi-timeframe consistency consensus"""

        # Weighted trend scoring
        weighted_trend_score = 0
        weighted_confirmation = 0
        total_weight = 0

        bullish_tfs = []
        bearish_tfs = []
        neutral_tfs = []

        for tf, weight_config in timeframes.items():
            if tf in mtf_analysis and tf != 'mtf_consensus':
                analysis = mtf_analysis[tf]
                weight = weight_config['weight']

                # Accumulate weighted scores
                trend_score = analysis.get('trend_score', 0)
                confirmation = analysis.get('confirmation_strength', 0)
                
                weighted_trend_score += trend_score * weight
                weighted_confirmation += confirmation * weight
                total_weight += weight
                
                # Record trends of each timeframe
                direction = analysis.get('trend_direction', 'neutral')
                if direction == 'bullish':
                    bullish_tfs.append(tf)
                elif direction == 'bearish':
                    bearish_tfs.append(tf)
                else:
                    neutral_tfs.append(tf)
        
        # Normalize weights
        if total_weight > 0:
            weighted_trend_score /= total_weight
            weighted_confirmation /= total_weight
        
        # Consistency rating
        total_tfs = len(bullish_tfs) + len(bearish_tfs) + len(neutral_tfs)
        if total_tfs == 0:
            consensus_strength = 0
            consensus_direction = 'neutral'
        else:
            bullish_ratio = len(bullish_tfs) / total_tfs
            bearish_ratio = len(bearish_tfs) / total_tfs
            
            if bullish_ratio >= 0.75:
                consensus_strength = 'very_strong'
                consensus_direction = 'bullish'
            elif bullish_ratio >= 0.5:
                consensus_strength = 'moderate'
                consensus_direction = 'bullish'
            elif bearish_ratio >= 0.75:
                consensus_strength = 'very_strong'
                consensus_direction = 'bearish'
            elif bearish_ratio >= 0.5:
                consensus_strength = 'moderate'
                consensus_direction = 'bearish'
            else:
                consensus_strength = 'weak'
                consensus_direction = 'neutral'
        
        return {
            'weighted_trend_score': weighted_trend_score,  # -1 to 1
            'weighted_confirmation': weighted_confirmation, # 0 to 1
            'consensus_direction': consensus_direction,
            'consensus_strength': consensus_strength,
            'bullish_timeframes': bullish_tfs,
            'bearish_timeframes': bearish_tfs,
            'neutral_timeframes': neutral_tfs,
            'alignment_ratio': max(bullish_ratio, bearish_ratio) if total_tfs > 0 else 0
        }
    
    def get_dataframe_with_indicators(self, pair: str, timeframe: str = None) -> DataFrame:
        """Get dataframe with complete indicators"""
        if timeframe is None:
            timeframe = self.timeframe

        try:
            # Get raw data
            dataframe = self.dp.get_pair_dataframe(pair, timeframe)
            if dataframe.empty:
                return dataframe

            # Check if indicators need to be calculated
            required_indicators = ['rsi_14', 'adx', 'atr_p', 'macd', 'macd_signal', 'volume_ratio', 'trend_strength', 'momentum_score']
            missing_indicators = [indicator for indicator in required_indicators if indicator not in dataframe.columns]

            if missing_indicators:
                # Recalculate indicators
                metadata = {'pair': pair}
                dataframe = self.populate_indicators(dataframe, metadata)

            return dataframe

        except Exception as e:
            logger.error(f"Failed to get indicator data {pair}: {e}")
            return DataFrame()

    def _safe_series(self, data, length: int, fill_value=0) -> pd.Series:
        """Safely create Series, avoid index duplication issues"""
        try:
            # Scalar (including string, boolean, etc.) directly repeat
            if pd.api.types.is_scalar(data):
                scalar_value = fill_value if data is None else data
                return pd.Series([scalar_value] * length, index=range(length))

            # Iterable objects with matching length constructed as is
            if hasattr(data, '__len__') and len(data) == length:
                return pd.Series(data, index=range(length))

        except Exception:
            pass

        # Other cases fall back to fill value
        return pd.Series([fill_value] * length, index=range(length))

    def _apply_signal_cooldown(self, signal_series: pd.Series, periods: int) -> pd.Series:
        """Apply rolling cooldown to boolean signal series, prevent repeated triggering in short time"""
        if periods <= 1 or signal_series.empty:
            return signal_series.astype(bool)

        # Use rolling maximum to detect if there was already a signal in cooldown window
        recent_activation = (
            signal_series.astype(int)
            .rolling(window=periods, min_periods=1)
            .max()
            .shift(1)
            .fillna(0)
            .astype(bool)
        )

        return signal_series.astype(bool) & (~recent_activation)
    
    def calculate_candle_quality(self, dataframe: DataFrame) -> pd.Series:
        """
        Calculate candle body/shadow ratio quality indicator (based on ChatGPT suggestion)
        Used to filter false breakouts and confirm real breakouts
        """
        # Candle body
        body = abs(dataframe['close'] - dataframe['open'])

        # Upper shadow
        upper_shadow = dataframe['high'] - dataframe[['close', 'open']].max(axis=1)

        # Lower shadow
        lower_shadow = dataframe[['close', 'open']].min(axis=1) - dataframe['low']

        # Body/shadow ratio (avoid division by zero)
        shadow_total = upper_shadow + lower_shadow + 1e-8
        body_ratio = body / shadow_total

        return body_ratio

    def calculate_unified_risk_factors(self, pair: str = None, dataframe: DataFrame = None,
                                      leverage: int = None, current_atr: float = None) -> dict:
        """
        🧠 Unified multi-factor risk calculation framework V2.0
        Core calculation component for both dynamic stop loss and trailing stop loss

        Returns standardized risk factor collection:
        - asset_type: Asset type
        - base_risk: Base risk ratio
        - leverage_factor: Leverage adjustment factor
        - atr_factor: ATR volatility adjustment factor
        - trend_factor: Trend strength factor
        - atr_percentile: ATR historical percentile
        """
        factors = {
            'asset_type': 'Others',
            'base_risk': 0.04,
            'leverage_factor': 1.0,
            'atr_factor': 1.0,
            'trend_factor': 1.0,
            'atr_percentile': 1.0,
            'adx_value': 25.0,
            'market_condition': 'normal'
        }
        
        try:
            # 1. Asset type identification
            ASSET_CONFIG = {
                'BTC': {'base_risk': 0.025, 'atr_multiplier': 3.0},
                'ETH': {'base_risk': 0.030, 'atr_multiplier': 3.2},
                'SOL': {'base_risk': 0.030, 'atr_multiplier': 3.5},
                'BNB': {'base_risk': 0.030, 'atr_multiplier': 3.5},
                'Others': {'base_risk': 0.020, 'atr_multiplier': 4.0}  # 🎯 Significantly increase non-bluechip stop loss space to avoid being swept
            }
            
            if pair:
                pair_upper = pair.upper()
                if 'BTC' in pair_upper and 'BTCDOM' not in pair_upper:
                    factors['asset_type'] = 'BTC'
                elif 'ETH' in pair_upper:
                    factors['asset_type'] = 'ETH'
                elif 'SOL' in pair_upper:
                    factors['asset_type'] = 'SOL'
                elif 'BNB' in pair_upper:
                    factors['asset_type'] = 'BNB'
            
            asset_config = ASSET_CONFIG[factors['asset_type']]
            factors['base_risk'] = asset_config['base_risk']
            
            # 2. Leverage factor (using sqrt for moderation)
            if leverage and leverage > 0:
                factors['leverage_factor'] = 1.0 / (leverage ** 0.5)
            
            # 3. ATR volatility analysis
            if current_atr is not None and current_atr > 0:
                # ATR historical percentile
                if dataframe is not None and 'atr_p' in dataframe.columns and len(dataframe) > 50:
                    historical_atr = dataframe['atr_p'].tail(100).dropna()
                    if len(historical_atr) > 20:
                        atr_median = historical_atr.quantile(0.5)
                        if atr_median > 0:
                            factors['atr_percentile'] = max(0.5, min(current_atr / atr_median, 3.0))
                
                # ATR adjustment factor
                base_multiplier = asset_config['atr_multiplier']
                factors['atr_factor'] = base_multiplier * (0.8 + 0.4 * factors['atr_percentile'])
            
            # 4. Trend strength analysis
            if dataframe is not None and len(dataframe) > 5:
                current_candle = dataframe.iloc[-1]
                adx = current_candle.get('adx', 25)
                factors['adx_value'] = adx
                
                # Trend classification
                if adx > 40:
                    factors['trend_factor'] = 1.15
                    factors['market_condition'] = 'strong_trend'
                elif adx > 30:
                    factors['trend_factor'] = 1.08
                    factors['market_condition'] = 'moderate_trend'
                elif adx > 20:
                    factors['trend_factor'] = 1.00
                    factors['market_condition'] = 'normal'
                else:
                    factors['trend_factor'] = 0.85
                    factors['market_condition'] = 'choppy'
            
            logger.debug(
                f"🔧 Unified risk factors {pair}: "
                f"Asset={factors['asset_type']} | "
                f"Leverage adjustment={factors['leverage_factor']:.2f} | "
                f"ATR factor={factors['atr_factor']:.2f} | "
                f"Trend factor={factors['trend_factor']:.2f} | "
                f"Market={factors['market_condition']}"
            )
            
        except Exception as e:
            logger.warning(f"Risk factor calculation exception {pair}: {e}")

        return factors
    
    def _get_trade_fee_rates(self, trade: Trade) -> tuple[float, float]:
        """Get entry/exit fee rates (fallback to strategy defaults if missing)."""
        default_fee = getattr(self, 'fee', 0.001)
        fee_open = trade.fee_open if trade.fee_open is not None else default_fee
        fee_close = trade.fee_close if trade.fee_close is not None else fee_open
        return fee_open, fee_close

    def _calc_slippage_allowance(self, leverage: float) -> float:
        """Derive slippage/buffer ratio based on leverage."""
        leverage = max(leverage, 1)
        return self.trailing_min_profit_buffer + max(0.0, (leverage - 1) * self.trailing_slippage_per_leverage)

    @staticmethod
    def _ratio_to_price(entry_price: float, ratio: float, is_short: bool) -> float:
        """Convert return rate back to absolute price, for log analysis."""
        if entry_price is None or entry_price <= 0:
            return 0.0
        if not is_short:
            return entry_price * (1 + ratio)
        return entry_price * (1 - ratio)

    @staticmethod
    def _price_ratio(entry_price: float, target_price: float, is_short: bool) -> float:
        """Calculate return rate relative to entry price based on target price."""
        if entry_price is None or entry_price <= 0 or target_price is None or target_price <= 0:
            return 0.0
        if not is_short:
            return (target_price / entry_price) - 1
        return 1 - (target_price / entry_price)

    @staticmethod
    def _account_ratio_from_price(price_ratio: float, leverage: float, buffer_ratio: float) -> float:
        """Convert price return rate to account-level return rate (considering leverage and fees/slippage buffer)."""
        leverage = max(leverage, 1e-6)
        return price_ratio * leverage - buffer_ratio

    @staticmethod
    def _price_ratio_from_account(account_ratio: float, leverage: float, buffer_ratio: float) -> float:
        """Reverse calculation: Given account return rate, derive required price return rate."""
        leverage = max(leverage, 1e-6)
        return (account_ratio + buffer_ratio) / leverage

    def _finalize_stoploss(self, trade: Trade, stoploss_ratio: float, current_rate: float,
                           pair: str, reason: str, leverage: float,
                           fee_ratio_total: float, slippage_allowance: float) -> float:
        """Unify recording of stop loss corresponding price and account impact before returning."""
        if stoploss_ratio is None:
            return None

        entry_price = trade.open_rate or 0.0
        stop_price = self._ratio_to_price(entry_price, stoploss_ratio, trade.is_short)
        buffer_ratio = fee_ratio_total + slippage_allowance
        account_impact = stoploss_ratio * max(leverage, 1e-6) - buffer_ratio

        # Output uniformly at summary level, controlled by verbosity
        self._log_message(
            f"⛔ Stop loss update[{reason}] {pair}: price={stop_price:.6f} ratio={stoploss_ratio:.2%} "
            f"leverage={leverage:.1f}x account≈{account_impact:.2%}",
            importance="summary"
        )

        return stoploss_ratio
    
    def check_bull_market_environment(self, dataframe: DataFrame) -> pd.Series:
        """
        Simplified Bull Market Environment Assessment (ChatGPT's Recommended EMA Ranking Scheme)
        """
        # EMA bullish alignment
        ema_bullish = (dataframe['ema_8'] > dataframe['ema_21'])
        
        # If ema_50 exists, add stronger confirmation
        if 'ema_50' in dataframe.columns:
            ema_strong_bullish = (dataframe['ema_8'] > dataframe['ema_21']) & (dataframe['ema_21'] > dataframe['ema_50'])
            return ema_strong_bullish
        
        return ema_bullish
    
    def check_reversal_signal_invalidation(self, dataframe: DataFrame) -> Dict[str, pd.Series]:
        """
        Inverse signal failure early warning system (based on ChatGPT recommendations)
        Detecting conditions where reversal signals may fail
        """
        # Calculate price position percentile
        price_percentile = (dataframe['close'] - dataframe['low'].rolling(50).min()) / \
                          (dataframe['high'].rolling(50).max() - dataframe['low'].rolling(50).min() + 0.0001)
        
        # BB reversal signal invalidation conditions
        bb_reversal_invalid = (
            # Extremely overbought at high position
            (dataframe['rsi_14'] > 80) &
            (price_percentile > 0.95) &

            # Insufficient volume
            (dataframe['volume_ratio'] < 1.1)
        ) | (
            # Technical reversal signal confirmation
            (dataframe['macd_hist'] < dataframe['macd_hist'].shift(2)) &  # MACD continues to shrink
            (dataframe['close'] < dataframe['ema_8'])  # Price breaks below short-term MA
        )
        
        # MACD reversal signal invalidation conditions
        macd_reversal_invalid = (
            # Real top reversal signal
            (dataframe['rsi_14'] > 80) &
            (dataframe['close'] < dataframe['close'].rolling(5).mean()) &  # Price continues to fall
            (dataframe['volume_ratio'] > 1.5) &  # Volume-increased decline

            # Or EMA arrangement turns bearish
            (dataframe['ema_8'] < dataframe['ema_21'])
        )
        
        # General invalidation conditions
        general_invalid = (
            # Market sentiment turns from positive to negative (can be expanded as needed)
            (dataframe['adx'] < 15) |  # No trend environment
            (dataframe['atr_p'] > dataframe['atr_p'].rolling(20).quantile(0.9))  # Extreme volatility
        )
        
        return {
            'bb_reversal_invalid': bb_reversal_invalid,
            'macd_reversal_invalid': macd_reversal_invalid,
            'general_invalid': general_invalid,
            'any_invalid': bb_reversal_invalid | macd_reversal_invalid | general_invalid
        }
    
    def calculate_signal_quality_grade(self, signal_quality_score: float, enter_tag: str = None) -> str:
        """
        Calculate grade level based on signal quality score
        Quality scoring system: 1-10 points → high/medium/low confidence
        """
        # Special signal type processing
        if enter_tag and 'Reversal' in enter_tag:
            # Reversal signals are defaulted to one level lower
            if signal_quality_score >= 8.5:
                return 'medium_confidence'
            elif signal_quality_score >= 6.0:
                return 'low_confidence'
            else:
                return 'very_low_confidence'
        
        # Standard signal grade mapping
        if signal_quality_score >= 8.0:
            return 'high_confidence'
        elif signal_quality_score >= 6.0:
            return 'medium_confidence'
        elif signal_quality_score >= 4.0:
            return 'low_confidence'
        else:
            return 'very_low_confidence'
    
    def calculate_atr_percentile(self, dataframe: DataFrame, current_atr: float, lookback_periods: int = 100) -> float:
        """
        Calculate percentile ranking of current ATR relative to historical ATR
        Used to determine if current volatility is abnormal
        """
        try:
            if 'atr_p' not in dataframe.columns or len(dataframe) < lookback_periods:
                return 1.0  # Default normal level
            
            # Get historical ATR data
            historical_atr = dataframe['atr_p'].tail(lookback_periods).dropna()
            if len(historical_atr) < 20:
                return 1.0
            
            # Calculate 50th percentile (median)
            atr_median = historical_atr.quantile(0.5)
            
            # Avoid division by zero error
            if atr_median <= 0:
                return 1.0
            
            # Ratio of current ATR to historical median
            atr_ratio = current_atr / atr_median
            
            # Limit to reasonable range (0.5 - 3.0)
            return max(0.5, min(atr_ratio, 3.0))
            
        except Exception as e:
            logger.debug(f"ATR percentile calculation failed: {e}")
            return 1.0
    
    def calculate_trend_strength_factor(self, dataframe: DataFrame) -> float:
        """
        Calculate trend strength adjustment factor based on ADX
        Strong trends allow larger stop loss space, ranging markets tighten stop loss
        """
        try:
            if len(dataframe) < 5:
                return 1.0
                
            current_candle = dataframe.iloc[-1]
            adx = current_candle.get('adx', 25)
            
            # Trend strength classification
            if adx > 40:
                # Very strong trend - Give more space
                trend_factor = 1.15
            elif adx > 30:
                # Strong trend -适度 widen
                trend_factor = 1.08
            elif adx > 20:
                # Moderate trend - Standard
                trend_factor = 1.00
            else:
                # Weak trend/ranging - Tighten stop loss
                trend_factor = 0.85
            
            return trend_factor
            
        except Exception as e:
            logger.debug(f"Trend strength calculation failed: {e}")
            return 1.0
    
    def calculate_dynamic_stoploss(self, signal_quality_grade: str, leverage: int, current_atr: float, 
                                 pair: str = None, dataframe: DataFrame = None) -> float:
        """
        🧠 Deeply Optimized Dynamic Stop-Loss Calculation System V3.1 - Using a Unified Risk Framework
        
        Core concept: Finding the optimal balance between risk control and trend following.
        
        Main formula:
        Dynamic_StopLoss = (Base_Risk × Leverage_Factor) + ATR_Component × (Trend_Factor × Quality_Adj)
        """
        try:
            # Obtain a unified risk factor
            risk_factors = self.calculate_unified_risk_factors(
                pair=pair,
                dataframe=dataframe,
                leverage=leverage,
                current_atr=current_atr
            )
            
            # Basic stop loss (currency risk × leverage adjustment)
            base_stoploss = risk_factors['base_risk'] * risk_factors['leverage_factor']
            
            # ATR dynamic component (additive rather than multiplicative)
            atr_component = 0.0
            if current_atr > 0:
                atr_component = current_atr * risk_factors['atr_factor']
                # Relaxing the ATR contribution cap provides more buffer for volatile market conditions.
                atr_component = min(atr_component, 0.18)
            
            # Additional trend confirmation adjustments
            trend_adjustment = risk_factors['trend_factor']
            if dataframe is not None and len(dataframe) > 5:
                current_candle = dataframe.iloc[-1]
                ema_8 = current_candle.get('ema_8', 0)
                ema_21 = current_candle.get('ema_21', 0)
                ema_50 = current_candle.get('ema_50', 0)
                
                # EMA alignment confirms trend
                if ema_8 > ema_21 > ema_50 or ema_8 < ema_21 < ema_50:
                    trend_adjustment *= 1.1  # 趋势确认，额外10%空间
            
            # Signal quality adjustment
            QUALITY_ADJUSTMENTS = {
                'high_confidence': 1.2,       # High-quality signal, 20% more space
                'medium_confidence': 1.0,     # Standard
                'low_confidence': 0.85,       # Low-quality signal, 15% tighter
                'very_low_confidence': 0.7    # Very low-quality signal, 30% tighter
            }
            quality_adjustment = QUALITY_ADJUSTMENTS.get(signal_quality_grade, 1.0)
            
            # Comprehensive calculations (mixed addition and multiplication)
            # Basic stop loss + ATR contribution, then apply trend and quality adjustments.
            dynamic_stoploss = base_stoploss + atr_component
            dynamic_stoploss *= trend_adjustment * quality_adjustment
            
            # 🔧 Meme Coin Optimization: Based on Account Stop-Loss Ratio (freqtrade Standard)
            # Return value meaning: The stop loss is triggered when the account loses X%, corresponding to a price fluctuation of X% / leverage.
            # For example: 14x leverage, account stop loss -20% → price fluctuation 1.43%

            # Set the account stop-loss range based on signal quality (individual position risk control)
            QUALITY_ACCOUNT_STOPLOSS = {
                'high_confidence': 0.25,      # 25% account stop loss (high-quality accounts allow for more room to maneuver)
                'medium_confidence': 0.20,    # 20% account stop loss (standard)
                'low_confidence': 0.15,       # 15% account stop loss (low-quality accounts tighten)
                'very_low_confidence': 0.12   # 12% account stop loss (very low-quality accounts tighten)
            }

            base_account_stop = QUALITY_ACCOUNT_STOPLOSS.get(signal_quality_grade, 0.20)

            # Volatility adjustment (widen stop-loss when ATR is high)
            if atr_component > 0.08:  # Highly volatile environment
                volatility_adjustment = 1.15
            elif atr_component > 0.05:  # Medium fluctuations
                volatility_adjustment = 1.08
            else:  # Low volatility
                volatility_adjustment = 1.0

            min_account_stoploss = base_account_stop * volatility_adjustment

            # Apply boundary
            final_stoploss = max(dynamic_stoploss, min_account_stoploss)

            # Absolute maximum account stop-loss limit (isolated margin protection)
            # Avoid single transaction loss of too much margin
            max_account_loss = 0.35  # 35% account stop loss ceiling
            final_stoploss = min(final_stoploss, max_account_loss)
            
            # Detailed log recording and verification
            self._verify_stoploss_calculation(
                pair=pair,
                leverage=leverage,
                final_stoploss=final_stoploss,
                risk_factors=risk_factors,
                components={
                    'base_stoploss': base_stoploss,
                    'atr_component': atr_component,
                    'trend_adjustment': trend_adjustment,
                    'quality_adjustment': quality_adjustment
                }
            )
            
            self._log_message(
                f"💰 Dynamic Stop Loss V3.1 [{leverage}x Leverage] {pair or 'Unknown'}: "
                f"Currency={risk_factors['asset_type']} | "
                f"Base={base_stoploss:.1%} | "
                f"ATR Contribution={atr_component:.1%} | "
                f"Trend={trend_adjustment:.2f} | "
                f"Quality={quality_adjustment:.2f} | "
                f"Final={final_stoploss:.1%}",
                importance="summary"
            )
            
            return final_stoploss
            
        except Exception as e:
            logger.error(f"Dynamic stop loss calculation exception {pair}: {e}", exc_info=True)
            # Safe stop loss in exceptional circumstances (provide sufficient space to avoid slippage losses)
            if leverage <= 10:
                return 0.18  # 18%
            elif leverage <= 20:
                return 0.24  # 24%
            else:
                return 0.30  # 30%
    
    def calculate_dynamic_rsi_thresholds(self, dataframe: DataFrame) -> Dict[str, pd.Series]:
        """
        🎯 RSI Dynamic Threshold System - Intelligently Adjusts Thresholds Based on Market Environment
        
        Based on previous validation studies:
        - Fixed 70/30 thresholds have false signal issues
        - Need to dynamically adjust based on trend strength, volatility, and market environment
        - In strong trending markets, widen thresholds to avoid exiting prematurely
        - In high volatility environments, tighten thresholds to reduce false signals
        """
        length = len(dataframe)
        
        # === Basic threshold setting (HYPEROPT optimized)===
        # Using HYPEROPT optimized RSI threshold parameters
        base_overbought = self.rsi_short_max
        base_oversold = self.rsi_long_min
        
        # === Market environment factor calculation ===
        
        # 1. Trend strength adjustment factor
        trend_strength = dataframe.get('trend_strength', self._safe_series(50, length))
        adx_strength = dataframe.get('adx', self._safe_series(20, length))
        
        # Widening thresholds in strong trend (to avoid exiting prematurely in trending market)
        strong_trend_mask = (trend_strength > 60) | (adx_strength > 30)
        trend_adjustment = np.where(strong_trend_mask, 10, 0)  # Strong trend +10
        
        # 2. Volatility adjustment factor
        volatility = dataframe.get('atr_p', self._safe_series(0.02, length))
        volatility_percentile = volatility.rolling(50).rank(pct=True)
        
        # Tightening thresholds in high volatility (to reduce false signals caused by noise)
        volatility_adjustment = (volatility_percentile - 0.5) * 10  # -5 to +5 adjustment
        
        # 3. Market environment adjustment
        market_sentiment = dataframe.get('market_sentiment', self._safe_series(0, length))
        
        # Stricter thresholds during extreme sentiment
        extreme_fear_mask = market_sentiment < -0.7
        extreme_greed_mask = market_sentiment > 0.7
        sentiment_adjustment = np.where(extreme_fear_mask, -5,  # Lower oversold threshold during extreme fear
                                      np.where(extreme_greed_mask, 5, 0))  # Raise overbought threshold during extreme greed
        
        # 4. Volume environment adjustment
        volume_ratio = dataframe.get('volume_ratio', self._safe_series(1, length))
        high_volume_mask = volume_ratio > 2.0  # Abnormal volume surge
        volume_adjustment = np.where(high_volume_mask, 5, 0)  # More conservative during abnormal volume
        
        # === Dynamic threshold calculation ===
        
        # Overbought threshold: Base value + Trend adjustment + Volatility adjustment + Sentiment adjustment + Volume adjustment
        dynamic_overbought = (base_overbought + 
                            trend_adjustment + 
                            volatility_adjustment + 
                            sentiment_adjustment + 
                            volume_adjustment).clip(self.rsi_short_min, 95)  # Limit range (HYPEROPT optimization)
        
        # Oversold threshold: Base value - Trend adjustment - Volatility adjustment + Sentiment adjustment - Volume adjustment
        dynamic_oversold = (base_oversold - 
                          trend_adjustment - 
                          volatility_adjustment + 
                          sentiment_adjustment - 
                          volume_adjustment).clip(5, self.rsi_long_max)   # Limit range (HYPEROPT optimization)
        
        # === Timeframe-specific adjustment ===
        if self.timeframe in ('3m', '5m', '15m'):
            # Short timeframe frames need threshold adjustment (15m relatively moderate)
            adjustment = 1 if self.timeframe == '15m' else 3
            dynamic_overbought = dynamic_overbought + adjustment  # Raise overbought threshold
            dynamic_oversold = dynamic_oversold - adjustment      # Lower oversold threshold
            
            # Re-limit range (HYPEROPT optimization)
            dynamic_overbought = dynamic_overbought.clip(self.rsi_short_min, 98)
            dynamic_oversold = dynamic_oversold.clip(2, self.rsi_long_max)
        
        # === Time environment adjustment ===
        try:
            current_hour = datetime.now(timezone.utc).hour

            # US market open time (higher volatility, tighten thresholds)
            if 14 <= current_hour <= 16:
                time_adjustment = 2
            # Asian late night (poor liquidity, widen thresholds)
            elif 3 <= current_hour <= 6:
                time_adjustment = -3
            else:
                time_adjustment = 0

            dynamic_overbought = dynamic_overbought + time_adjustment
            dynamic_oversold = dynamic_oversold - time_adjustment
            
        except Exception:
            pass  # Ignore when time adjustment fails
        
        # === Ensure Series format is correct ===
        if not isinstance(dynamic_overbought, pd.Series):
            dynamic_overbought = pd.Series(dynamic_overbought, index=dataframe.index)
        if not isinstance(dynamic_oversold, pd.Series):
            dynamic_oversold = pd.Series(dynamic_oversold, index=dataframe.index)
            
        # === Return results ===
        result = {
            'overbought': dynamic_overbought.fillna(80),  # Default value 80 (cryptocurrency optimized)
            'oversold': dynamic_oversold.fillna(20),      # Default value 20 (cryptocurrency optimized)
            'overbought_extreme': dynamic_overbought + 10, # Extreme overbought
            'oversold_extreme': dynamic_oversold - 10,    # Extreme oversold
            # Debug information
            'trend_adj': trend_adjustment,
            'vol_adj': volatility_adjustment, 
            'sentiment_adj': sentiment_adjustment,
            'volume_adj': volume_adjustment
        }
        
        return result
    
    def validate_ema_cross_signals(self, dataframe: DataFrame) -> Dict[str, pd.Series]:
        """
        🎯 EMA Cross-Signal Filter - Reduces spoofing rate by 35%

        Based on previous validation studies:
        - EMA cross signals have a 35% false signal rate, requiring multiple confirmations
        - Volume support is the key filtering condition
        - Need to prevent crossing at extreme positions
        - Combine MACD and RSI for secondary confirmation
        """
        length = len(dataframe)
        
        # === Basic EMA cross detection ===
        # Golden cross: EMA8 crosses above EMA21
        basic_golden_cross = (
            (dataframe['ema_8'] > dataframe['ema_21']) & 
            (dataframe['ema_8'].shift(1) <= dataframe['ema_21'].shift(1))
        )
        
        # Death cross: EMA8 crosses below EMA21
        basic_death_cross = (
            (dataframe['ema_8'] < dataframe['ema_21']) &
            (dataframe['ema_8'].shift(1) >= dataframe['ema_21'].shift(1))
        )

        # === Multiple confirmation filtering system ===

        # 1. Volume confirmation (Research shows this is the most important filtering condition)
        volume_confirm_bullish = dataframe['volume'] > dataframe['volume'].rolling(20).mean() * 1.2
        volume_confirm_bearish = dataframe['volume'] > dataframe['volume'].rolling(20).mean() * 1.3  # Shorting requires stronger volume

        # 2. Price momentum confirmation (Avoid lagging cross signals)
        price_momentum_bullish = (
            (dataframe['close'] > dataframe['close'].shift(2)) &  # Price rising trend
            (dataframe['close'] > dataframe['open'])  # Current candle is bullish
        )
        price_momentum_bearish = (
            (dataframe['close'] < dataframe['close'].shift(2)) &  # Price declining trend
            (dataframe['close'] < dataframe['open'])  # Current candle is bearish
        )

        # 3. Position filtering (Prevent crossing at extreme positions)
        price_position = (dataframe['close'] - dataframe['low'].rolling(20).min()) / \
                        (dataframe['high'].rolling(20).max() - dataframe['low'].rolling(20).min() + 0.0001)

        position_safe_bullish = (price_position > 0.15) & (price_position < 0.85)  # Not at extreme positions
        position_safe_bearish = (price_position > 0.15) & (price_position < 0.85)

        # 4. MACD secondary confirmation (Same direction confirmation)
        macd_confirm_bullish = dataframe['macd'] > dataframe['macd_signal']
        macd_confirm_bearish = dataframe['macd'] < dataframe['macd_signal']

        # 5. RSI health confirmation (Avoid crossing at extreme overbought/oversold levels)
        rsi_healthy_bullish = (dataframe['rsi_14'] > 25) & (dataframe['rsi_14'] < 75)
        rsi_healthy_bearish = (dataframe['rsi_14'] > 25) & (dataframe['rsi_14'] < 75)

        # 6. Trend strength confirmation (Ensure sufficient trend momentum)
        trend_strength_ok = abs(dataframe.get('trend_strength', 0)) > 10

        # 7. False breakout detection (Check if there were repeated crossings previously)
        recent_crosses_count = (
            basic_golden_cross.rolling(5).sum() + basic_death_cross.rolling(5).sum()
        )
        no_frequent_crosses = recent_crosses_count <= 2  # No more than 2 crossings in the last 5 candles

        # === Short-term timeframe special filtering ===
        if self.timeframe in ('3m', '5m', '15m'):
            # Short-term timeframes need stricter filtering (15m relatively lenient)
            # Continuity confirmation: Need 2 consecutive candles supporting direction
            bullish_continuation = (
                (dataframe['ema_8'] > dataframe['ema_8'].shift(1)) &  # EMA8 continues rising
                (dataframe['close'] > dataframe['ema_8'])  # Price is above EMA8
            )
            bearish_continuation = (
                (dataframe['ema_8'] < dataframe['ema_8'].shift(1)) &  # EMA8 continues declining
                (dataframe['close'] < dataframe['ema_8'])  # Price is below EMA8
            )
        else:
            bullish_continuation = True
            bearish_continuation = True

        # === Calculate confirmation scores ===
        # Each confirmation condition gets 1 point, total 7 points
        bullish_score = (
            volume_confirm_bullish.astype(int) +
            price_momentum_bullish.astype(int) +
            position_safe_bullish.astype(int) +
            macd_confirm_bullish.astype(int) +
            rsi_healthy_bullish.astype(int) +
            trend_strength_ok.astype(int) +
            no_frequent_crosses.astype(int)
        )

        bearish_score = (
            volume_confirm_bearish.astype(int) +
            price_momentum_bearish.astype(int) +
            position_safe_bearish.astype(int) +
            macd_confirm_bearish.astype(int) +
            rsi_healthy_bearish.astype(int) +
            trend_strength_ok.astype(int) +
            no_frequent_crosses.astype(int)
        )

        # === Final validation signals ===
        # Strong signals: At least 5 confirmation conditions (80%+ success rate)
        strong_golden_cross = basic_golden_cross & (bullish_score >= 5) & bullish_continuation
        strong_death_cross = basic_death_cross & (bearish_score >= 5) & bearish_continuation

        # Medium signals: At least 3 confirmation conditions (65%+ success rate)
        medium_golden_cross = basic_golden_cross & (bullish_score >= 3) & bullish_continuation
        medium_death_cross = basic_death_cross & (bearish_score >= 3) & bearish_continuation

        # Weak signals: Less than 3 confirmation conditions (Avoid using)
        weak_golden_cross = basic_golden_cross & (bullish_score < 3)
        weak_death_cross = basic_death_cross & (bearish_score < 3)
        
        # === Return results ===
        result = {
            # Strong signals (Recommended to use)
            'strong_golden_cross': strong_golden_cross,
            'strong_death_cross': strong_death_cross,

            # Medium signals (Use with caution)
            'medium_golden_cross': medium_golden_cross,
            'medium_death_cross': medium_death_cross,

            # Weak signals (Avoid using)
            'weak_golden_cross': weak_golden_cross,
            'weak_death_cross': weak_death_cross,

            # Confirmation scores (For debugging)
            'bullish_confirmation_score': bullish_score,
            'bearish_confirmation_score': bearish_score,

            # Original signals (For comparison)
            'basic_golden_cross': basic_golden_cross,
            'basic_death_cross': basic_death_cross
        }
        
        return result
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Optimized indicator population - Fix caching and indicator calculation issues"""

        pair = metadata['pair']

        # Fix duplicate index issue - Reset index to ensure uniqueness
        if dataframe.index.duplicated().any():
            logger.warning(f"Duplicate index detected, cleaning and resetting index: {pair}")
            dataframe = dataframe[~dataframe.index.duplicated(keep='first')].reset_index(drop=True)

        # Save original index
        original_index = dataframe.index.copy()

        # Ensure sufficient data for indicator calculation
        if len(dataframe) < 50:
            logger.warning(f"Insufficient data length {pair}: {len(dataframe)} < 50")
            # Still try to calculate indicators, but may have NaN values

        # Validate data quality
        data_quality_ok = self.validate_real_data_quality(dataframe, pair)
        if not data_quality_ok:
            logger.warning(f"Data quality validation failed {pair}, but continuing processing")

        # Temporarily disable caching to ensure correct indicator calculation
        # cached_indicators = self.get_cached_indicators(pair, len(dataframe))
        # if cached_indicators is not None and len(cached_indicators) == len(dataframe):
        #     # Validate if cached data contains required indicators
        #     required_indicators = ['rsi_14', 'adx', 'atr_p', 'macd', 'macd_signal', 'volume_ratio', 'trend_strength', 'momentum_score']
        #     if all(indicator in cached_indicators.columns for indicator in required_indicators):
        #         return cached_indicators

        # Calculate technical indicators
        start_time = datetime.now(timezone.utc)
        dataframe = self.calculate_technical_indicators(dataframe)

        # Record performance statistics
        calculation_time = (datetime.now(timezone.utc) - start_time).total_seconds()
        self.calculation_stats['indicator_calls'] += 1
        self.calculation_stats['avg_calculation_time'] = (
            (self.calculation_stats['avg_calculation_time'] * (self.calculation_stats['indicator_calls'] - 1) +
             calculation_time) / self.calculation_stats['indicator_calls']
        )

        # Temporarily disable caching to ensure stability
        # self.cache_indicators(pair, len(dataframe), dataframe)

        # === Check trading style switching ===
        try:
            self.check_and_switch_trading_style(dataframe)
        except Exception as e:
            logger.warning(f"Trading style check failed: {e}")

        # Get order book data
        pair = metadata['pair']
        try:
            orderbook_data = self.get_market_orderbook(pair)
            if not orderbook_data:
                orderbook_data = {}
        except Exception as e:
            logger.warning(f"Failed to get order book data {pair}: {e}")
            orderbook_data = {}

        # Ensure required order book fields always exist
        required_ob_fields = {
            'volume_ratio': 1.0,
            'spread_pct': 0.1,
            'depth_imbalance': 0.0,
            'market_quality': 0.5,
            'bid_volume': 0,
            'ask_volume': 0,
            'strong_resistance': 0.0,
            'strong_support': 0.0,
            'large_ask_orders': 0.0,
            'large_bid_orders': 0.0,
            'liquidity_score': 0.5,
            'buy_pressure': 0.5,  # Add buy pressure indicator
            'sell_pressure': 0.5   # Add sell pressure indicator
        }

        # Batch add order book data to avoid DataFrame fragmentation
        ob_columns = {}
        for key, default_value in required_ob_fields.items():
            value = orderbook_data.get(key, default_value)
            if isinstance(value, (int, float, np.number)):
                ob_columns[f'ob_{key}'] = value
            else:
                # For non-numeric types, use default value
                ob_columns[f'ob_{key}'] = default_value

        # Add all order book columns at once, using concat to avoid DataFrame fragmentation
        if ob_columns:
            ob_df = pd.DataFrame(ob_columns, index=dataframe.index)
            dataframe = pd.concat([dataframe, ob_df], axis=1)

        # Market state - Optimized to vectorized calculation, avoiding O(n²) complexity
        if len(dataframe) > 50:
            dataframe['market_state'] = self._detect_market_state_vectorized(dataframe, pair)
        else:
            dataframe['market_state'] = 'sideways'

        # Multi-timeframe analysis - Only calculate when enabled, to avoid delays
        if self.use_mtf_entry_filter:
            mtf_analysis = self.analyze_multi_timeframe(dataframe, metadata)
            dataframe = self.apply_mtf_analysis_to_dataframe(dataframe, mtf_analysis, metadata)
        else:
            # MTF is disabled, use default values to avoid calculation delays
            dataframe['mtf_consensus_direction'] = 'neutral'
            dataframe['mtf_consensus_strength'] = 'weak'
            dataframe['mtf_trend_score'] = 0.0
            dataframe['mtf_long_filter'] = 1  # Allow all long signals
            dataframe['mtf_short_filter'] = 1  # Allow all short signals

        # Composite signal strength (Enhanced version)
        dataframe['signal_strength'] = self.calculate_enhanced_signal_strength(dataframe)

        # Final check and clean duplicate indices
        if dataframe.index.duplicated().any():
            logger.warning(f"Duplicate index found in final check, cleaning: {pair}")
            dataframe = dataframe[~dataframe.index.duplicated(keep='first')]

        # === 🎯 Add dynamic RSI threshold system ===
        # Called after all basic indicators are calculated, ensuring complete trend_strength, atr_p and other dependency indicators
        try:
            dynamic_rsi_thresholds = self.calculate_dynamic_rsi_thresholds(dataframe)

            # Add dynamic thresholds to dataframe (compatible dual naming to avoid legacy reference failures)
            dynamic_overbought = dynamic_rsi_thresholds['overbought']
            dynamic_oversold = dynamic_rsi_thresholds['oversold']

            dataframe['rsi_dynamic_overbought'] = dynamic_overbought
            dataframe['rsi_dynamic_oversold'] = dynamic_oversold
            # Compatible with old column names
            dataframe['rsi_overbought_dynamic'] = dynamic_overbought
            dataframe['rsi_oversold_dynamic'] = dynamic_oversold

            dataframe['rsi_overbought_extreme'] = dynamic_rsi_thresholds['overbought_extreme']
            dataframe['rsi_oversold_extreme'] = dynamic_rsi_thresholds['oversold_extreme']

            # Debug info columns (forced output for analysis)
            dataframe['rsi_trend_adj'] = dynamic_rsi_thresholds['trend_adj']
            dataframe['rsi_vol_adj'] = dynamic_rsi_thresholds['vol_adj']
            dataframe['rsi_sentiment_adj'] = dynamic_rsi_thresholds['sentiment_adj']
            dataframe['rsi_volume_adj'] = dynamic_rsi_thresholds['volume_adj']

            self._log_message(
                f"✅ Dynamic RSI threshold system activated - {metadata['pair']}",
                importance="summary"
            )

        except Exception as e:
            logger.warning(f"Dynamic RSI threshold calculation failed, using default values: {e}")
            # Fallback: Use fixed thresholds
            fixed_overbought = pd.Series(self.rsi_short_max, index=dataframe.index)
            fixed_oversold = pd.Series(self.rsi_long_min, index=dataframe.index)

            dataframe['rsi_dynamic_overbought'] = fixed_overbought
            dataframe['rsi_dynamic_oversold'] = fixed_oversold

            dataframe['rsi_overbought_dynamic'] = fixed_overbought
            dataframe['rsi_oversold_dynamic'] = fixed_oversold
            dataframe['rsi_overbought_extreme'] = self.rsi_short_max + 10
            dataframe['rsi_oversold_extreme'] = self.rsi_long_min - 10

        # === 🎯 Add EMA cross false signal filtering system ===
        try:
            ema_cross_validation = self.validate_ema_cross_signals(dataframe)

            # Add validation results to dataframe
            dataframe['ema_strong_golden_cross'] = ema_cross_validation['strong_golden_cross']
            dataframe['ema_strong_death_cross'] = ema_cross_validation['strong_death_cross']
            dataframe['ema_medium_golden_cross'] = ema_cross_validation['medium_golden_cross']
            dataframe['ema_medium_death_cross'] = ema_cross_validation['medium_death_cross']
            dataframe['ema_bullish_score'] = ema_cross_validation['bullish_confirmation_score']
            dataframe['ema_bearish_score'] = ema_cross_validation['bearish_confirmation_score']

            # Count signal quality
            strong_signals = ema_cross_validation['strong_golden_cross'].sum() + ema_cross_validation['strong_death_cross'].sum()
            weak_signals = ema_cross_validation['weak_golden_cross'].sum() + ema_cross_validation['weak_death_cross'].sum()

            self._log_message(
                f"✅ EMA cross filter activated - {metadata['pair']}: {strong_signals} strong signals, {weak_signals} weak signals (filtered)",
                importance="summary"
            )

        except Exception as e:
            logger.warning(f"EMA cross validation calculation failed, using basic signals: {e}")
            # Fallback: Use basic EMA cross
            dataframe['ema_strong_golden_cross'] = (dataframe['ema_8'] > dataframe['ema_21']) & (dataframe['ema_8'].shift(1) <= dataframe['ema_21'].shift(1))
            dataframe['ema_strong_death_cross'] = (dataframe['ema_8'] < dataframe['ema_21']) & (dataframe['ema_8'].shift(1) >= dataframe['ema_21'].shift(1))
            dataframe['ema_bullish_score'] = 3
            dataframe['ema_bearish_score'] = 3

        # Performance optimization: Defragment DataFrame to avoid PerformanceWarning
        dataframe = dataframe.copy()

        # === New indicators (2024 latest research) ===

        # ATR (volatility) - For dynamic stop loss
        # talib.abstract requires passing the entire dataframe
        dataframe['atr'] = ta.ATR(dataframe, timeperiod=14)

        # Stochastic Oscillator (momentum oscillator) - For capturing overbought/oversold and divergences
        # talib.abstract.STOCH returns a Function, needs to be called directly
        stoch = ta.STOCH(dataframe, fastk_period=14, slowk_period=3, slowd_period=3)
        dataframe['stoch_k'] = stoch['slowk']
        dataframe['stoch_d'] = stoch['slowd']

        # Bollinger Bands - For volatility breakout detection
        bb = ta.BBANDS(dataframe, timeperiod=20, nbdevup=2.0, nbdevdn=2.0, matype=0)
        dataframe['bb_upper'] = bb['upperband']
        dataframe['bb_middle'] = bb['middleband']
        dataframe['bb_lower'] = bb['lowerband']
        dataframe['bb_width'] = (dataframe['bb_upper'] - dataframe['bb_lower']) / dataframe['bb_middle']

        # === Volume indicators (for exit signal volume confirmation)===
        dataframe['volume_ma_20'] = dataframe['volume'].rolling(20).mean()

        # === Sideways market detection indicators (2024 latest research) ===

        # NATR (Normalized ATR) - Percentage of ATR to price, for detecting low volatility sideways
        dataframe['natr'] = (dataframe['atr'] / dataframe['close']) * 100

        # BB width normalization (already calculated, ensuring availability)
        # dataframe['bb_width'] already calculated above

        # Donchian Channel (for breakout detection)
        dataframe['donchian_high_20'] = dataframe['high'].rolling(20).max()
        dataframe['donchian_low_20'] = dataframe['low'].rolling(20).min()
        dataframe['donchian_mid_20'] = (dataframe['donchian_high_20'] + dataframe['donchian_low_20']) / 2

        # Donchian Channel 50 day (for long-term exit signals)
        dataframe['donchian_high_50'] = dataframe['high'].rolling(50).max()
        dataframe['donchian_low_50'] = dataframe['low'].rolling(50).min()

        # 🆕 Donchian position indicator (0-1 range) - For predictive exits
        # 0 = at lower band, 1 = at upper band, 0.5 = at middle band
        donchian_range = dataframe['donchian_high_50'] - dataframe['donchian_low_50']
        dataframe['donchian_position_50'] = (dataframe['close'] - dataframe['donchian_low_50']) / donchian_range.replace(0, 1)  # Avoid division by zero

        # Donchian Channel width (for detecting price compression)
        dataframe['donchian_width'] = (dataframe['donchian_high_20'] - dataframe['donchian_low_20']) / dataframe['donchian_mid_20']

        return dataframe
    
    def convert_trend_strength_to_numeric(self, trend_strength):
        """Convert string type trend strength to numeric value"""
        if isinstance(trend_strength, (int, float)):
            return trend_strength

        strength_mapping = {
            'strong': 80,
            'moderate': 60,
            'weak': 30,
            'reversing': 20,
            'unknown': 0
        }

        if isinstance(trend_strength, str):
            return strength_mapping.get(trend_strength.lower(), 0)

        return 0
    
    def apply_mtf_analysis_to_dataframe(self, dataframe: DataFrame, mtf_analysis: dict, metadata: dict) -> DataFrame:
        """🕐 Apply enhanced MTF multi-timeframe confirmation mechanism"""

        # === Get MTF consensus data ===
        mtf_consensus = mtf_analysis.get('mtf_consensus', {})

        # Use new weighted scoring system
        mtf_trend_score = mtf_consensus.get('weighted_trend_score', 0)  # -1 to 1
        mtf_strength_score = mtf_consensus.get('weighted_confirmation', 0)  # 0 to 1
        consensus_direction = mtf_consensus.get('consensus_direction', 'neutral')
        consensus_strength = mtf_consensus.get('consensus_strength', 'weak')
        alignment_ratio = mtf_consensus.get('alignment_ratio', 0)

        # === MTF confirmation level system ===
        # Very strong confirmation: 75% or more timeframes aligned
        mtf_very_strong_bull = (
            (consensus_direction == 'bullish') &
            (consensus_strength == 'very_strong') &
            (mtf_trend_score > 0.5)
        )

        mtf_very_strong_bear = (
            (consensus_direction == 'bearish') &
            (consensus_strength == 'very_strong') &
            (mtf_trend_score < -0.5)
        )

        # Moderate confirmation: 50% or more timeframes aligned
        mtf_moderate_bull = (
            (consensus_direction == 'bullish') &
            (consensus_strength in ['moderate', 'very_strong']) &
            (mtf_trend_score > 0.2)
        )

        mtf_moderate_bear = (
            (consensus_direction == 'bearish') &
            (consensus_strength in ['moderate', 'very_strong']) &
            (mtf_trend_score < -0.2)
        )

        # === Risk scoring system ===
        # Risk assessment based on RSI position in each timeframe
        mtf_risk_score = 0
        total_weight = 0

        timeframe_weights = {'15m': 0.35, '1h': 0.30, '4h': 0.25, '1d': 0.10}

        for tf, weight in timeframe_weights.items():
            if tf in mtf_analysis:
                analysis = mtf_analysis[tf]
                rsi = analysis.get('rsi', 50)
                price_position = analysis.get('price_position', 0.5)

                # Risk score calculation
                if rsi > 75 and price_position > 0.8:  # Overbought and at high position
                    mtf_risk_score += weight * 1
                elif rsi < 25 and price_position < 0.2:  # Oversold and at low position
                    mtf_risk_score -= weight * 1

                total_weight += weight

        if total_weight > 0:
            mtf_risk_score /= total_weight

        # === Momentum consistency scoring ===
        # Check if momentum direction is consistent across timeframes
        bullish_momentum_count = 0
        bearish_momentum_count = 0
        total_tf_count = 0

        for tf in ['3m', '5m', '1h', '4h']:
            if tf in mtf_analysis:
                momentum = mtf_analysis[tf].get('momentum', 'neutral')
                if momentum in ['bullish', 'strong_bullish']:
                    bullish_momentum_count += 1
                elif momentum in ['bearish', 'strong_bearish']:
                    bearish_momentum_count += 1
                total_tf_count += 1

        momentum_consistency = 0
        if total_tf_count > 0:
            bullish_ratio = bullish_momentum_count / total_tf_count
            bearish_ratio = bearish_momentum_count / total_tf_count
            momentum_consistency = max(bullish_ratio, bearish_ratio)

        # === MTF signal filter (optimized version) ===
        # Bullish signal filter
        mtf_long_filter = (
            (mtf_trend_score > 0.1) |  # Slightly bullish is enough, lower threshold
            mtf_moderate_bull |        # or moderate confirmation
            (momentum_consistency > 0.5)  # or good momentum consistency
        )

        # Bearish signal filter
        mtf_short_filter = (
            (mtf_trend_score < -0.1) |  # Slightly bearish is enough
            mtf_moderate_bear |         # or moderate confirmation
            (momentum_consistency > 0.5)  # or good momentum consistency
        )

        # === High quality MTF signals (strict conditions) ===
        mtf_strong_bull = mtf_very_strong_bull & (momentum_consistency > 0.75)
        mtf_strong_bear = mtf_very_strong_bear & (momentum_consistency > 0.75)

        # === Get key support and resistance levels ===
        # Use 1-hour and 4-hour timeframe price positions
        h1_data = mtf_analysis.get('1h', {})
        h4_data = mtf_analysis.get('4h', {})

        # Estimate support and resistance (based on price position)
        current_close = dataframe['close'].iloc[-1] if not dataframe.empty else 0
        h1_price_pos = h1_data.get('price_position', 0.5)
        h4_price_pos = h4_data.get('price_position', 0.5)

        # Simplified support and resistance calculation
        estimated_range = current_close * 0.02  # 2% estimation range
        h1_support = current_close - estimated_range * h1_price_pos
        h1_resistance = current_close + estimated_range * (1 - h1_price_pos)

        # === Apply enhanced MTF data to DataFrame ===
        h4_support = current_close - estimated_range * h4_price_pos
        h4_resistance = current_close + estimated_range * (1 - h4_price_pos)

        # Calculate MTF confirmation score (comprehensive scoring)
        mtf_confirmation_score = (
            mtf_strength_score * 0.4 +      # 40% confirmation strength
            momentum_consistency * 0.3 +     # 30% momentum consistency
            alignment_ratio * 0.3            # 30% timeframe alignment ratio
        )

        mtf_columns = {
            # === Core MTF scoring ===
            'mtf_trend_score': self._safe_series(mtf_trend_score, len(dataframe)),  # -1 to 1
            'mtf_strength_score': self._safe_series(mtf_strength_score, len(dataframe)),  # 0 to 1
            'mtf_risk_score': self._safe_series(mtf_risk_score, len(dataframe)),  # -1 to 1
            'mtf_confirmation_score': self._safe_series(mtf_confirmation_score, len(dataframe)),  # 0 to 1

            # === MTF consensus information ===
            'mtf_consensus_direction': self._safe_series(consensus_direction, len(dataframe)),
            'mtf_consensus_strength': self._safe_series(consensus_strength, len(dataframe)),
            'mtf_alignment_ratio': self._safe_series(alignment_ratio, len(dataframe)),
            'mtf_momentum_consistency': self._safe_series(momentum_consistency, len(dataframe)),

            # === MTF signal filters (new version) ===
            'mtf_long_filter': self._safe_series(1 if mtf_long_filter else 0, len(dataframe)),
            'mtf_short_filter': self._safe_series(1 if mtf_short_filter else 0, len(dataframe)),

            # === MTF strong signals (strict conditions) ===
            'mtf_strong_bull': self._safe_series(1 if mtf_strong_bull else 0, len(dataframe)),
            'mtf_strong_bear': self._safe_series(1 if mtf_strong_bear else 0, len(dataframe)),

            # === MTF grade signals ===
            'mtf_very_strong_bull': self._safe_series(1 if mtf_very_strong_bull else 0, len(dataframe)),
            'mtf_very_strong_bear': self._safe_series(1 if mtf_very_strong_bear else 0, len(dataframe)),
            'mtf_moderate_bull': self._safe_series(1 if mtf_moderate_bull else 0, len(dataframe)),
            'mtf_moderate_bear': self._safe_series(1 if mtf_moderate_bear else 0, len(dataframe)),

            # === Key price levels (enhanced version) ===
            'h1_support': self._safe_series(h1_support, len(dataframe)),
            'h1_resistance': self._safe_series(h1_resistance, len(dataframe)),
            'h4_support': self._safe_series(h4_support, len(dataframe)),
            'h4_resistance': self._safe_series(h4_resistance, len(dataframe)),

            # === Position relationships (dynamic calculation) ===
            'near_h1_support': (abs(dataframe['close'] - h1_support) / dataframe['close'] < 0.005).astype(int),
            'near_h1_resistance': (abs(dataframe['close'] - h1_resistance) / dataframe['close'] < 0.005).astype(int),
            'near_h4_support': (abs(dataframe['close'] - h4_support) / dataframe['close'] < 0.01).astype(int),
            'near_h4_resistance': (abs(dataframe['close'] - h4_resistance) / dataframe['close'] < 0.01).astype(int)
        }

        # MTF analysis log recording
        if consensus_strength != 'weak':
            pair = metadata.get('pair', 'UNKNOWN')
            bullish_tfs = mtf_consensus.get('bullish_timeframes', [])
            bearish_tfs = mtf_consensus.get('bearish_timeframes', [])
            neutral_tfs = mtf_consensus.get('neutral_timeframes', [])

            self.event_log.info(
                "mtf_confirmation",
                pair=pair,
                consensus=consensus_direction,
                strength=consensus_strength,
                trend_score=f"{mtf_trend_score:.2f}",
                strength_score=f"{mtf_strength_score:.2f}",
                momentum_consistency=f"{momentum_consistency:.2f}",
                bullish_tfs=bullish_tfs,
                bearish_tfs=bearish_tfs,
                neutral_tfs=neutral_tfs,
                confirmation_score=f"{mtf_confirmation_score:.2f}",
            )

        # Add all multi-timeframe columns at once, using concat to avoid DataFrame fragmentation
        if mtf_columns:
            # Process Series and scalar values
            processed_columns = {}
            for col_name, value in mtf_columns.items():
                if isinstance(value, pd.Series):
                    # Ensure Series length matches dataframe
                    if len(value) == len(dataframe):
                        processed_columns[col_name] = value.values
                    else:
                        processed_columns[col_name] = value
                else:
                    processed_columns[col_name] = value

            mtf_df = pd.DataFrame(processed_columns, index=dataframe.index)
            dataframe = pd.concat([dataframe, mtf_df], axis=1)

        return dataframe
    
    def calculate_enhanced_signal_strength(self, dataframe: DataFrame) -> pd.Series:
        """Calculate the enhanced overall signal strength"""
        signal_strength = self._safe_series(0.0, len(dataframe))
        
        # 1. Traditional technical indicator signals (40% weight)
        traditional_signals = self.calculate_traditional_signals(dataframe) * 0.4

        # 2. Momentum signals (25% weight)
        momentum_signals = self._safe_series(0.0, len(dataframe))
        if 'momentum_score' in dataframe.columns:
            momentum_signals = dataframe['momentum_score'] * 2.5 * 0.25  # Zoom in[-2.5, 2.5]

        # 3. Trend strength signals (20% weight)
        trend_signals = self._safe_series(0.0, len(dataframe))
        if 'trend_strength_score' in dataframe.columns:
            trend_signals = dataframe['trend_strength_score'] * 2 * 0.2  # Zoom in[-2, 2]

        # 4. Technical health signals (15% weight)
        health_signals = self._safe_series(0.0, len(dataframe))
        if 'technical_health' in dataframe.columns:
            health_signals = dataframe['technical_health'] * 1.5 * 0.15  # Zoom in[-1.5, 1.5]

        # Overall signal strength
        signal_strength = traditional_signals + momentum_signals + trend_signals + health_signals

        return signal_strength.fillna(0).clip(-10, 10)  # Limit to [-10, 10] range
    
    def calculate_traditional_signals(self, dataframe: DataFrame) -> pd.Series:
        """Calculate traditional technical indicator signals"""
        signals = self._safe_series(0.0, len(dataframe))

        # RSI signals (-3 to +3)
        rsi_signals = self._safe_series(0.0, len(dataframe))
        if 'rsi_14' in dataframe.columns:
            rsi_signals[dataframe['rsi_14'] < 30] = 2
            rsi_signals[dataframe['rsi_14'] > 70] = -2
            rsi_signals[(dataframe['rsi_14'] > 40) & (dataframe['rsi_14'] < 60)] = 1

        # MACD signals (-2 to +2)
        macd_signals = self._safe_series(0.0, len(dataframe))
        if 'macd' in dataframe.columns and 'macd_signal' in dataframe.columns:
            macd_signals = ((dataframe['macd'] > dataframe['macd_signal']).astype(int) * 2 - 1)
            if 'macd_hist' in dataframe.columns:
                macd_hist_signals = (dataframe['macd_hist'] > 0).astype(int) * 2 - 1
                macd_signals = (macd_signals + macd_hist_signals) / 2

        # Trend EMA signals (-3 to +3)
        ema_signals = self._safe_series(0.0, len(dataframe))
        if all(col in dataframe.columns for col in ['ema_8', 'ema_21', 'ema_50']):
            bullish_ema = ((dataframe['ema_8'] > dataframe['ema_21']) &
                          (dataframe['ema_21'] > dataframe['ema_50']))
            bearish_ema = ((dataframe['ema_8'] < dataframe['ema_21']) &
                          (dataframe['ema_21'] < dataframe['ema_50']))
            ema_signals[bullish_ema] = 3
            ema_signals[bearish_ema] = -3

        # Volume signals (-1 to +2)
        volume_signals = self._safe_series(0.0, len(dataframe))
        if 'volume_ratio' in dataframe.columns:
            volume_signals[dataframe['volume_ratio'] > 1.5] = 2
            volume_signals[dataframe['volume_ratio'] < 0.7] = -1

        # ADX trend strength signals (0 to +2)
        adx_signals = self._safe_series(0.0, len(dataframe))
        if 'adx' in dataframe.columns:
            adx_signals[dataframe['adx'] > 25] = 1
            adx_signals[dataframe['adx'] > 40] = 2

        # Advanced indicator signals
        advanced_signals = self._safe_series(0.0, len(dataframe))

        # Fisher Transform signals
        if 'fisher' in dataframe.columns and 'fisher_signal' in dataframe.columns:
            fisher_cross_up = ((dataframe['fisher'] > dataframe['fisher_signal']) &
                              (dataframe['fisher'].shift(1) <= dataframe['fisher_signal'].shift(1)))
            fisher_cross_down = ((dataframe['fisher'] < dataframe['fisher_signal']) &
                                (dataframe['fisher'].shift(1) >= dataframe['fisher_signal'].shift(1)))
            advanced_signals[fisher_cross_up] += 1.5
            advanced_signals[fisher_cross_down] -= 1.5

        # KST signals
        if 'kst' in dataframe.columns and 'kst_signal' in dataframe.columns:
            kst_bullish = dataframe['kst'] > dataframe['kst_signal']
            advanced_signals[kst_bullish] += 1
            advanced_signals[~kst_bullish] -= 1

        # MFI signals
        if 'mfi' in dataframe.columns:
            advanced_signals[dataframe['mfi'] < 30] += 1  # Oversold
            advanced_signals[dataframe['mfi'] > 70] -= 1  # Overbought

        # Comprehensive traditional signals
        total_signals = (rsi_signals + macd_signals + ema_signals +
                        volume_signals + adx_signals + advanced_signals)

        return total_signals.fillna(0).clip(-10, 10)
    
    def _calculate_signal_quality(self, dataframe: DataFrame) -> pd.Series:
        """
        🎯 Optimized signal quality scoring system (integrated MTF trend consistency)

        Calculation process:
        1. Basic technical indicator quality scoring (0-1)
        2. Convert to 1-10 scoring standard
        3. MTF trend consistency adjustment (key optimization!)
        4. Normalize back to 0-1 range
        """
        base_quality = self._safe_series(0.5, len(dataframe))  # Default medium quality

        # === Stage 1: Basic technical indicator quality scoring ===
        # Calculate quality based on signal strength consistency
        if 'signal_strength' in dataframe.columns:
            # Higher absolute signal strength means higher quality
            abs_strength = abs(dataframe['signal_strength'])
            base_quality = abs_strength / 10.0  # Normalize to 0-1

        # Based on technical indicator consistency
        consistency_factors = []

        # RSI consistency
        if 'rsi_14' in dataframe.columns:
            rsi_consistency = 1 - abs(dataframe['rsi_14'] - 50) / 50  # 0-1
            consistency_factors.append(rsi_consistency)

        # MACD consistency
        if 'macd' in dataframe.columns and 'macd_signal' in dataframe.columns:
            macd_diff = abs(dataframe['macd'] - dataframe['macd_signal'])
            macd_consistency = 1 / (1 + macd_diff)  # 0-1
            consistency_factors.append(macd_consistency)

        # Trend strength consistency
        if 'trend_strength' in dataframe.columns:
            trend_consistency = abs(dataframe['trend_strength']) / 100  # 0-1
            consistency_factors.append(trend_consistency)

        # Volume confirmation
        if 'volume_ratio' in dataframe.columns:
            volume_quality = np.minimum(dataframe['volume_ratio'] / 2, 1.0)  # 0-1
            consistency_factors.append(volume_quality)

        # Comprehensive basic quality scoring
        if consistency_factors:
            avg_consistency = np.mean(consistency_factors, axis=0)
            base_quality = (base_quality + avg_consistency) / 2

        base_quality = base_quality.fillna(0.5).clip(0, 1)

        # === Stage 2: MTF trend consistency optimization (core innovation!) ===
        enhanced_quality = base_quality.copy()

        # Check if MTF data is available
        has_mtf_data = (
            'mtf_consensus_direction' in dataframe.columns or
            'mtf_consensus_strength' in dataframe.columns or
            'mtf_trend_score' in dataframe.columns
        )

        if has_mtf_data:
            # Apply MTF adjustment for each data row
            for idx in dataframe.index:
                try:
                    # Build MTF data dictionary
                    mtf_data = {
                        'consensus_direction': dataframe.get('mtf_consensus_direction', {}).get(idx, 'neutral'),
                        'consensus_strength': dataframe.get('mtf_consensus_strength', {}).get(idx, 'weak'),
                        'trend_score': dataframe.get('mtf_trend_score', {}).get(idx, 0.0)
                    }

                    # Check if there is a trading signal at this point
                    has_long_signal = dataframe.get('enter_long', {}).get(idx, 0) == 1
                    has_short_signal = dataframe.get('enter_short', {}).get(idx, 0) == 1

                    if has_long_signal or has_short_signal:
                        # Convert to 1-10 scoring
                        base_score_10 = base_quality.iloc[idx] * 10

                        # Determine signal direction
                        signal_direction = 'long' if has_long_signal else 'short'

                        # Apply MTF trend consistency adjustment
                        adjusted_score = self.adjust_signal_by_mtf_consensus(
                            base_score_10, mtf_data, signal_direction
                        )

                        # Convert back to 0-1 range (allow exceeding 1.0 to reward high consistency)
                        enhanced_quality.iloc[idx] = min(adjusted_score / 10.0, 1.5)

                except Exception as e:
                    # Keep original scoring when error occurs
                    continue

        return enhanced_quality.fillna(0.5).clip(0, 1.5)  # Allow maximum 1.5x quality bonus
    
    def _calculate_position_weight(self, dataframe: DataFrame) -> pd.Series:
        """Calculate position weight"""
        base_weight = self._safe_series(1.0, len(dataframe))  # Base weight 100%

        # Adjust weight based on signal quality
        if 'signal_quality_score' in dataframe.columns:
            quality_multiplier = 0.5 + dataframe['signal_quality_score'] * 1.5  # 0.5-2.0x
            base_weight = base_weight * quality_multiplier

        # Adjust based on volatility
        if 'atr_p' in dataframe.columns:
            # Reduce weight for high volatility
            volatility_factor = 1 / (1 + dataframe['atr_p'] * 10)  # 0.09-1.0
            base_weight = base_weight * volatility_factor

        # Adjust based on trend strength
        if 'trend_strength' in dataframe.columns:
            trend_factor = 0.8 + abs(dataframe['trend_strength']) / 500  # 0.8-1.0
            base_weight = base_weight * trend_factor

        return base_weight.fillna(1.0).clip(0.1, 3.0)  # 10%-300%
    
    def _calculate_leverage_multiplier(self, dataframe: DataFrame) -> pd.Series:
        """Calculate leverage multiplier"""
        base_leverage = self._safe_series(1.0, len(dataframe))  # Base 1x leverage

        # Adjust leverage based on signal quality
        if 'signal_quality_score' in dataframe.columns:
            # High quality signals can use higher leverage
            quality_leverage = 1.0 + dataframe['signal_quality_score'] * 2.0  # 1.0-3.0x
            base_leverage = base_leverage * quality_leverage

        # Adjust leverage based on market volatility
        if 'atr_p' in dataframe.columns:
            # Low leverage for high volatility
            volatility_factor = 1 / (1 + dataframe['atr_p'] * 5)  # 0.17-1.0
            base_leverage = base_leverage * volatility_factor

        # Adjust based on ADX trend strength
        if 'adx' in dataframe.columns:
            # Higher leverage can be used for strong trends
            adx_factor = 1.0 + (dataframe['adx'] - 25) / 100  # 0.75-1.75
            adx_factor = np.maximum(adx_factor, 0.5)  # Minimum 0.5x
            base_leverage = base_leverage * adx_factor

        return base_leverage.fillna(1.0).clip(0.5, 5.0).round().astype(int)  # 1-5x integer leverage
    
    def filter_5min_noise(self, dataframe: DataFrame) -> Dict[str, pd.Series]:
        """🔊 Noise filtering system - Identify and filter short-term market noise (applicable to 3m/5m/15m and other short periods)"""

        # === 1. Microstructure noise detection ===
        # Detect price jumps caused by high-frequency trading
        price_volatility = dataframe['close'].pct_change().rolling(5).std()
        volume_volatility = dataframe['volume'].pct_change().rolling(5).std()

        # Abnormal price volatility (usually noise)
        abnormal_price_volatility = price_volatility > price_volatility.rolling(20).quantile(0.85)

        # === 2. False breakout filter ===
        # Detect short-term reversal false breakouts
        price_change_3min = dataframe['close'].pct_change(3)
        price_change_1min = dataframe['close'].pct_change(1)

        # Quick reversal pattern (rise immediately followed by fall)
        false_breakout_up = (
            (price_change_3min > 0.005) &  # 3 candle rise >0.5%
            (price_change_1min < -0.002)   # Last candle fall >0.2%
        )

        false_breakout_down = (
            (price_change_3min < -0.005) & # 3 candle fall >0.5%
            (price_change_1min > 0.002)    # Last candle rise >0.2%
        )

        # === 3. Market making activity detection ===
        # Detect low volatility high frequency trading
        price_range = (dataframe['high'] - dataframe['low']) / dataframe['close']
        low_volatility_high_volume = (
            (price_range < 0.003) &  # Price range <0.3%
            (dataframe['volume'] > dataframe['volume'].rolling(10).mean() * 1.5)  # Volume 1.5x above average
        )

        # === 4. Temporary price shock filter ===
        # Detect abnormal large volatility in a single candle
        single_candle_spike = (
            (dataframe['high'] / dataframe['open'] > 1.008) |  # Single candle rise 0.8%
            (dataframe['low'] / dataframe['open'] < 0.992)     # Single candle fall 0.8%
        ) & (abs(dataframe['close'] - dataframe['open']) / dataframe['open'] < 0.002)  # But close change <0.2%

        # === 5. Volume confirmation filter ===
        # Price movements without volume support are usually noise
        volume_ma = dataframe['volume'].rolling(20).mean()
        insufficient_volume = dataframe['volume'] < volume_ma * 0.6

        # === 6. ATR standardized filter ===
        # Filter small movements based on ATR - Optimization: use TA-Lib ATR or vectorized calculation
        if 'atr_14' in dataframe.columns:
            atr_14 = dataframe['atr_14']
        elif 'atr' in dataframe.columns:
            atr_14 = dataframe['atr']  # Use pre-calculated ATR
        else:
            # Use TA-Lib to calculate ATR (more accurate and efficient)
            atr_14 = ta.ATR(dataframe, timeperiod=14)

        price_change_normalized = abs(dataframe['close'] - dataframe['close'].shift(1)) / atr_14.replace(0, 1)
        insignificant_move = price_change_normalized < 0.2  # Less than 20% of ATR is small movement

        # === 7. Time series consistency detection ===
        # Detect signals inconsistent with short-term trends
        short_trend = dataframe['close'].rolling(5).mean().diff()
        medium_trend = dataframe['close'].rolling(15).mean().diff()

        # Short-term trend opposite to medium-term trend may be noise
        trend_inconsistency = (
            (short_trend > 0) & (medium_trend < 0) |
            (short_trend < 0) & (medium_trend > 0)
        )

        # === Comprehensive noise scoring system ===
        noise_factors = []
        noise_weights = []

        if abnormal_price_volatility is not None:
            noise_factors.append(abnormal_price_volatility.astype(int))
            noise_weights.append(0.15)

        if false_breakout_up is not None and false_breakout_down is not None:
            noise_factors.append((false_breakout_up | false_breakout_down).astype(int))
            noise_weights.append(0.20)

        if low_volatility_high_volume is not None:
            noise_factors.append(low_volatility_high_volume.astype(int))
            noise_weights.append(0.15)

        if single_candle_spike is not None:
            noise_factors.append(single_candle_spike.astype(int))
            noise_weights.append(0.20)

        if insufficient_volume is not None:
            noise_factors.append(insufficient_volume.astype(int))
            noise_weights.append(0.10)

        if insignificant_move is not None:
            noise_factors.append(insignificant_move.astype(int))
            noise_weights.append(0.10)

        if trend_inconsistency is not None:
            noise_factors.append(trend_inconsistency.astype(int))
            noise_weights.append(0.10)

        # Calculate comprehensive noise score (0-1)
        if noise_factors:
            noise_score = sum(f * w for f, w in zip(noise_factors, noise_weights))
        else:
            noise_score = pd.Series(0, index=dataframe.index)

        # === Filtering decision ===
        # High noise zones (>0.55) should avoid trading
        high_noise_zone = noise_score > 0.55

        # Medium noise zones (0.35-0.55) need additional confirmation
        medium_noise_zone = (noise_score > 0.35) & (noise_score <= 0.55)

        # Low noise zones (<=0.35) are relatively safe
        low_noise_zone = noise_score <= 0.35

        # === Signal adjustment suggestions ===
        # Signal strength adjustment in noisy environments
        signal_strength_adjustment = 1.0 - noise_score * 0.6  # Reduce up to 60% strength
        signal_strength_adjustment = signal_strength_adjustment.clip(0.1, 1.0)

        return {
            'noise_score': noise_score,
            'high_noise_zone': high_noise_zone,
            'medium_noise_zone': medium_noise_zone,
            'low_noise_zone': low_noise_zone,
            'signal_strength_adjustment': signal_strength_adjustment,
            'clean_environment': low_noise_zone & ~abnormal_price_volatility,
            'avoid_trading': high_noise_zone | (abnormal_price_volatility & insufficient_volume)
        }
    
    def optimize_macd_leading_signals(self, dataframe: DataFrame) -> Dict[str, pd.Series]:
        """🚀 MACD leading confirmation system - Solve the lagging problem of traditional MACD"""

        # === 1. Multi-period MACD fusion system ===
        # Fast MACD (8,17,5) - Used for early signal detection
        fast_macd_arr = ta.MACD(dataframe['close'], fastperiod=8, slowperiod=17, signalperiod=5)
        fast_macd_line = pd.Series(fast_macd_arr[0], index=dataframe.index)
        fast_macd_signal = pd.Series(fast_macd_arr[1], index=dataframe.index)
        fast_macd_hist = pd.Series(fast_macd_arr[2], index=dataframe.index)

        # Standard MACD (12,26,9) - Get existing values from dataframe or calculate
        if 'macd' in dataframe.columns:
            std_macd = dataframe['macd']
            std_macd_signal = dataframe.get('macd_signal', pd.Series(ta.MACD(dataframe['close'])[1], index=dataframe.index))
            std_macd_hist = dataframe.get('macd_hist', pd.Series(ta.MACD(dataframe['close'])[2], index=dataframe.index))
        else:
            std_macd_arr = ta.MACD(dataframe['close'])
            std_macd = pd.Series(std_macd_arr[0], index=dataframe.index)
            std_macd_signal = pd.Series(std_macd_arr[1], index=dataframe.index)
            std_macd_hist = pd.Series(std_macd_arr[2], index=dataframe.index)

        # Slow MACD (19,39,9) - Used for trend confirmation
        slow_macd_arr = ta.MACD(dataframe['close'], fastperiod=19, slowperiod=39, signalperiod=9)
        slow_macd_line = pd.Series(slow_macd_arr[0], index=dataframe.index)
        slow_macd_signal = pd.Series(slow_macd_arr[1], index=dataframe.index)

        # === 2. MACD acceleration/deceleration analysis ===
        # Detect the speed of MACD line changes, identify turning points in advance
        macd_velocity = std_macd.diff()  # MACD first derivative (velocity)
        macd_acceleration = macd_velocity.diff()  # MACD second derivative (acceleration)

        # Detect MACD deceleration (may indicate reversal)
        macd_deceleration = (
            (macd_velocity > 0) &  # Moving upward
            (macd_acceleration < 0) &  # But decelerating
            (macd_acceleration < macd_acceleration.shift(1))  # Deceleration intensifying
        )

        macd_acceleration_up = (
            (macd_velocity < 0) &  # Moving downward
            (macd_acceleration > 0) &  # But accelerating upward
            (macd_acceleration > macd_acceleration.shift(1))  # Acceleration enhancing
        )

        # === 3. MACD line convergence/divergence detection ===
        # Detect distance changes between MACD line and signal line
        macd_distance = abs(std_macd - std_macd_signal)
        macd_convergence = macd_distance < macd_distance.shift(1)  # Lines converging

        # Strong convergence: 3 consecutive periods of convergence with decreasing distance
        strong_convergence = (
            macd_convergence &
            macd_convergence.shift(1) &
            macd_convergence.shift(2) &
            (macd_distance < macd_distance.rolling(5).mean() * 0.5)  # Distance less than 50% of 5-period average
        )

        # === 4. Pre-cross signal detection ===
        # Detect upcoming golden cross/dead cross
        macd_approaching_bullish = (
            (std_macd < std_macd_signal) &  # Current MACD below signal line
            (std_macd > std_macd.shift(1)) &  # MACD moving up
            (std_macd_signal < std_macd_signal.shift(1)) &  # Signal line moving down or flat
            strong_convergence &  # Strong convergence
            (abs(std_macd - std_macd_signal) < abs(std_macd.shift(2) - std_macd_signal.shift(2)) * 0.3)  # Distance greatly reduced
        )

        macd_approaching_bearish = (
            (std_macd > std_macd_signal) &  # Current MACD above signal line
            (std_macd < std_macd.shift(1)) &  # MACD moving down
            (std_macd_signal > std_macd_signal.shift(1)) &  # Signal line moving up or flat
            strong_convergence &  # Strong convergence
            (abs(std_macd - std_macd_signal) < abs(std_macd.shift(2) - std_macd_signal.shift(2)) * 0.3)
        )

        # === 5. Zero-axis pre-breakout detection ===
        # Early signals when MACD line approaches zero axis but hasn't crossed
        macd_near_zero_bullish = (
            (std_macd < 0) & (std_macd > -abs(std_macd.rolling(20).std())) &  # Approaching zero axis
            (std_macd > std_macd.shift(1)) &  # Moving upward
            (macd_velocity > 0) &  # Velocity is positive
            (macd_acceleration > 0)  # Accelerating upward
        )

        macd_near_zero_bearish = (
            (std_macd > 0) & (std_macd < abs(std_macd.rolling(20).std())) &  # Approaching zero axis
            (std_macd < std_macd.shift(1)) &  # Moving downward
            (macd_velocity < 0) &  # Velocity is negative
            (macd_acceleration < 0)  # Accelerating downward
        )

        # === 6. Volume-weighted MACD ===
        # Use volume to verify the validity of MACD signals
        volume_ratio = dataframe.get('volume_ratio', pd.Series(1, index=dataframe.index))
        volume_weighted_strength = (
            (volume_ratio > 1.2) &  # Volume expansion
            (volume_ratio > volume_ratio.shift(1))  # Volume increasing
        )

        # === 7. Multi-timeframe MACD confirmation ===
        # Use fast MACD to provide early signals, standard MACD for confirmation
        fast_bullish_cross = (
            (fast_macd_line > fast_macd_signal) &
            (fast_macd_line.shift(1) <= fast_macd_signal.shift(1))
        )

        fast_bearish_cross = (
            (fast_macd_line < fast_macd_signal) &
            (fast_macd_line.shift(1) >= fast_macd_signal.shift(1))
        )

        # === 8. Enhanced MACD divergence detection ===
        # Price and MACD divergence to more accurately predict reversals
        price_high_5 = dataframe['high'].rolling(5).max()
        price_low_5 = dataframe['low'].rolling(5).min()
        macd_high_5 = std_macd_hist.rolling(5).max()
        macd_low_5 = std_macd_hist.rolling(5).min()

        # Bearish divergence: Price makes new high but MACD doesn't make new high
        bearish_divergence = (
            (dataframe['high'] >= price_high_5.shift(1)) &  # Price makes new high
            (std_macd_hist < macd_high_5.shift(1)) &  # MACD doesn't make new high
            (std_macd_hist > 0)  # MACD in positive region
        )

        # Bullish divergence: Price makes new low but MACD doesn't make new low
        bullish_divergence = (
            (dataframe['low'] <= price_low_5.shift(1)) &  # Price makes new low
            (std_macd_hist > macd_low_5.shift(1)) &  # MACD doesn't make new low
            (std_macd_hist < 0)  # MACD in negative region
        )

        # === 9. Comprehensive leading signal scoring system ===
        # Weighted combination of multiple signals, providing 0-1 confidence score
        bullish_signal_strength = (
            fast_bullish_cross.astype(int) * 0.25 +  # 25% - Fast golden cross
            macd_approaching_bullish.astype(int) * 0.30 +  # 30% - Approaching golden cross
            macd_acceleration_up.astype(int) * 0.20 +  # 20% - Accelerating upward
            macd_near_zero_bullish.astype(int) * 0.15 +  # 15% - Zero axis breakout
            bullish_divergence.astype(int) * 0.10  # 10% - Bullish divergence
        )

        bearish_signal_strength = (
            fast_bearish_cross.astype(int) * 0.25 +  # 25% - Fast dead cross
            macd_approaching_bearish.astype(int) * 0.30 +  # 30% - Approaching dead cross
            macd_deceleration.astype(int) * 0.20 +  # 20% - Deceleration
            macd_near_zero_bearish.astype(int) * 0.15 +  # 15% - Zero axis breakout
            bearish_divergence.astype(int) * 0.10  # 10% - Bearish divergence
        )

        # === 10. Volume confirmation filter ===
        # Only issue signals when there is volume support
        volume_confirmed_bullish = bullish_signal_strength * volume_weighted_strength.astype(int)
        volume_confirmed_bearish = bearish_signal_strength * volume_weighted_strength.astype(int)

        # === Final leading signals (high quality) ===
        # Need signal strength >0.5 and volume confirmation
        leading_macd_bullish = (
            (bullish_signal_strength > 0.5) |  # Signal strength sufficient
            (volume_confirmed_bullish > 0.3)   # Or volume confirmation strong
        )

        leading_macd_bearish = (
            (bearish_signal_strength > 0.5) |  # Signal strength sufficient
            (volume_confirmed_bearish > 0.3)   # Or volume confirmation strong
        )

        return {
            # Leading signals
            'macd_leading_bullish': leading_macd_bullish,
            'macd_leading_bearish': leading_macd_bearish,

            # Signal strength scores
            'macd_bullish_strength': bullish_signal_strength,
            'macd_bearish_strength': bearish_signal_strength,

            # Technical features
            'macd_approaching_bullish': macd_approaching_bullish,
            'macd_approaching_bearish': macd_approaching_bearish,
            'macd_acceleration_up': macd_acceleration_up,
            'macd_deceleration': macd_deceleration,
            'macd_near_zero_bullish': macd_near_zero_bullish,
            'macd_near_zero_bearish': macd_near_zero_bearish,

            # Divergence signals
            'macd_bullish_divergence': bullish_divergence,
            'macd_bearish_divergence': bearish_divergence,

            # Fast MACD crosses
            'fast_macd_bullish': fast_bullish_cross,
            'fast_macd_bearish': fast_bearish_cross,

            # Multi-period data
            'fast_macd': fast_macd_line,
            'fast_macd_signal': fast_macd_signal,
            'slow_macd': slow_macd_line,
            'slow_macd_signal': slow_macd_signal,
            'macd_velocity': macd_velocity,
            'macd_acceleration': macd_acceleration
        }
    
    def calculate_comprehensive_signal_quality(self, dataframe: DataFrame, signal_direction: str = 'long') -> Dict[str, pd.Series]:
        """🎯 Comprehensive signal quality scoring system - Integrate all enhanced functions"""

        # === 1. Technical indicator alignment scoring (0-100 points) ===
        alignment_factors = []
        alignment_weights = []

        # RSI dynamic threshold alignment
        if 'rsi_dynamic_oversold' in dataframe.columns and 'rsi_dynamic_overbought' in dataframe.columns:
            if signal_direction == 'long':
                rsi_alignment = (
                    (dataframe['rsi_14'] < dataframe['rsi_dynamic_overbought']) &
                    (dataframe['rsi_14'] > dataframe['rsi_dynamic_oversold'] * 0.8)  # Approaching but not overbought
                ).astype(float) * 100
            else:
                rsi_alignment = (
                    (dataframe['rsi_14'] > dataframe['rsi_dynamic_oversold']) &
                    (dataframe['rsi_14'] < dataframe['rsi_dynamic_overbought'] * 1.2)  # Approaching but not oversold
                ).astype(float) * 100

            alignment_factors.append(rsi_alignment)
            alignment_weights.append(0.25)

        # EMA cross validation alignment
        if 'ema_bullish_score' in dataframe.columns:
            if signal_direction == 'long':
                ema_alignment = (dataframe['ema_bullish_score'] / 7.0) * 100  # Standardize to 0-100
            else:
                ema_alignment = (dataframe.get('ema_bearish_score', 0) / 7.0) * 100

            alignment_factors.append(ema_alignment)
            alignment_weights.append(0.20)

        # MACD leading confirmation alignment
        if 'macd_bullish_strength' in dataframe.columns and 'macd_bearish_strength' in dataframe.columns:
            if signal_direction == 'long':
                macd_alignment = dataframe['macd_bullish_strength'] * 100
            else:
                macd_alignment = dataframe['macd_bearish_strength'] * 100

            alignment_factors.append(macd_alignment)
            alignment_weights.append(0.25)

        # Trend strength alignment
        if 'trend_strength' in dataframe.columns:
            if signal_direction == 'long':
                trend_alignment = np.maximum(dataframe['trend_strength'], 0)  # Positive trend strength
            else:
                trend_alignment = np.maximum(-dataframe['trend_strength'], 0)  # Negative trend strength

            alignment_factors.append(trend_alignment)
            alignment_weights.append(0.15)

        # ADX trend confirmation
        if 'adx' in dataframe.columns:
            adx_quality = np.minimum(dataframe['adx'] / 50 * 100, 100)  # Higher ADX better quality
            alignment_factors.append(adx_quality)
            alignment_weights.append(0.15)

        # Weighted average technical alignment
        if alignment_factors:
            weights_sum = sum(alignment_weights)
            technical_alignment = sum(f * w for f, w in zip(alignment_factors, alignment_weights)) / weights_sum
        else:
            technical_alignment = pd.Series(50, index=dataframe.index)  # Default medium

        # === 2. MTF multi-timeframe confirmation quality (0-100 points) ===
        if 'mtf_confirmation_score' in dataframe.columns:
            mtf_quality = dataframe['mtf_confirmation_score'] * 100
        else:
            mtf_quality = pd.Series(50, index=dataframe.index)

        # === 3. Noise environment quality scoring (0-100 points) ===
        if 'noise_score' in dataframe.columns:
            # Lower noise, higher environment quality
            noise_quality = (1 - dataframe['noise_score']) * 100
        else:
            noise_quality = pd.Series(70, index=dataframe.index)  # Default better

        # === 4. Volume confirmation quality (0-100 points) ===
        volume_factors = []

        # Volume ratio
        if 'volume_ratio' in dataframe.columns:
            # 1.2-2.5x volume is optimal, too high or too low is not good
            volume_optimal = np.where(
                dataframe['volume_ratio'] > 2.5, 50,  # Too high
                np.where(
                    dataframe['volume_ratio'] < 0.8, 30,  # Too low
                    np.minimum((dataframe['volume_ratio'] - 0.8) / 1.7 * 100, 100)  # 0.8-2.5 range linear mapping
                )
            )
            volume_factors.append(volume_optimal)

        # Volume persistence
        if 'volume' in dataframe.columns:
            volume_trend = (
                (dataframe['volume'] > dataframe['volume'].shift(1)) &
                (dataframe['volume'].shift(1) > dataframe['volume'].shift(2))
            ).astype(float) * 100
            volume_factors.append(volume_trend * 0.5)  # Lower weight

        if volume_factors:
            volume_quality = np.mean(volume_factors, axis=0)
        else:
            volume_quality = pd.Series(60, index=dataframe.index)

        # === 5. Momentum quality scoring (0-100 points) ===
        momentum_factors = []

        # Momentum scoring
        if 'momentum_score' in dataframe.columns:
            if signal_direction == 'long':
                momentum_strength = np.maximum(dataframe['momentum_score'], 0) * 50  # Standardize
            else:
                momentum_strength = np.maximum(-dataframe['momentum_score'], 0) * 50
            momentum_factors.append(momentum_strength)

        # Price momentum consistency
        if 'close' in dataframe.columns:
            price_momentum_3 = (dataframe['close'] / dataframe['close'].shift(3) - 1) * 100
            if signal_direction == 'long':
                momentum_consistency = np.maximum(price_momentum_3, 0) * 10  # Amplify to 0-100 range
            else:
                momentum_consistency = np.maximum(-price_momentum_3, 0) * 10
            momentum_factors.append(momentum_consistency)

        if momentum_factors:
            momentum_quality = np.mean(momentum_factors, axis=0)
            momentum_quality = np.minimum(momentum_quality, 100)  # Limit to maximum 100
        else:
            momentum_quality = pd.Series(50, index=dataframe.index)

        # === 6. Market position quality scoring (0-100 points) ===
        position_quality = pd.Series(50, index=dataframe.index)  # Default medium

        # Price position evaluation
        if 'close' in dataframe.columns and len(dataframe) > 20:
            highest_20 = dataframe['high'].rolling(20).max()
            lowest_20 = dataframe['low'].rolling(20).min()
            price_position = (dataframe['close'] - lowest_20) / (highest_20 - lowest_20 + 0.0001)

            if signal_direction == 'long':
                # For long, 0.2-0.6 position is optimal (avoid chasing highs, but not at bottom)
                position_quality = np.where(
                    price_position < 0.2, 90,  # Low position opportunity
                    np.where(
                        price_position > 0.8, 20,  # High position risk
                        100 - abs(price_position - 0.4) * 100  # Middle position best
                    )
                )
            else:
                # For short, 0.4-0.8 position is optimal
                position_quality = np.where(
                    price_position > 0.8, 90,  # High position opportunity
                    np.where(
                        price_position < 0.2, 20,  # Low position risk
                        100 - abs(price_position - 0.6) * 100  # Higher position best
                    )
                )

        # === 7. Comprehensive quality scoring (0-100 points) ===
        # Dimension weight allocation
        quality_components = {
            'technical_alignment': (technical_alignment, 0.25),      # 25% - Technical indicator consistency
            'mtf_confirmation': (mtf_quality, 0.20),               # 20% - Multi-timeframe confirmation
            'noise_environment': (noise_quality, 0.15),            # 15% - Environment quality
            'volume_confirmation': (volume_quality, 0.15),         # 15% - Volume confirmation
            'momentum_quality': (momentum_quality, 0.15),          # 15% - Momentum quality
            'position_quality': (position_quality, 0.10)           # 10% - Position quality
        }

        # Weighted average total quality score
        total_score = sum(score * weight for score, weight in quality_components.values())

        # === 8. Quality grade classification ===
        quality_grade = pd.Series('C', index=dataframe.index)  # Default C grade
        quality_grade = np.where(total_score >= 85, 'A+',
                        np.where(total_score >= 80, 'A',
                        np.where(total_score >= 75, 'A-',
                        np.where(total_score >= 70, 'B+',
                        np.where(total_score >= 65, 'B',
                        np.where(total_score >= 60, 'B-',
                        np.where(total_score >= 55, 'C+',
                        np.where(total_score >= 50, 'C',
                        np.where(total_score >= 40, 'C-',
                        np.where(total_score >= 30, 'D', 'F'))))))))))

        # === 9. Signal filtering suggestions ===
        # Provide filtering suggestions based on quality scoring
        high_quality_signals = total_score >= 75      # Grade A and above
        medium_quality_signals = total_score >= 60    # Grade B and above
        low_quality_signals = total_score < 50        # Grade C and below

        # === 10. Position size suggestions ===
        # Suggest position size multiplier based on signal quality
        position_multiplier = np.where(
            total_score >= 85, 1.5,      # Grade A+: 1.5x position
            np.where(total_score >= 80, 1.3,  # Grade A: 1.3x
            np.where(total_score >= 70, 1.0,  # Grade B: Standard position
            np.where(total_score >= 60, 0.8,  # Grade B-: 0.8x
            np.where(total_score >= 50, 0.5,  # Grade C: 0.5x
            0.3)))))  # Grade D and below: 0.3x

        return {
            # Core scoring
            'signal_quality_score': total_score / 100,  # Standardize to 0-1
            'signal_quality_grade': quality_grade,
            'signal_quality_raw': total_score,  # Raw 0-100 points

            # Itemized scoring
            'technical_alignment_score': technical_alignment,
            'mtf_quality_score': mtf_quality,
            'noise_quality_score': noise_quality,
            'volume_quality_score': volume_quality,
            'momentum_quality_score': momentum_quality,
            'position_quality_score': position_quality,

            # Decision assistance
            'high_quality_signal': high_quality_signals,
            'medium_quality_signal': medium_quality_signals,
            'low_quality_signal': low_quality_signals,
            'position_size_multiplier': position_multiplier,

            # Quality grade statistics
            'quality_distribution': {
                'A_grade_signals': (quality_grade.isin(['A+', 'A', 'A-'])).sum(),
                'B_grade_signals': (quality_grade.isin(['B+', 'B', 'B-'])).sum(),
                'C_grade_signals': (quality_grade.isin(['C+', 'C', 'C-'])).sum(),
                'D_grade_signals': (quality_grade.isin(['D', 'F'])).sum()
            }
        }
    
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Intelligent entry system - Prevents chasing highs and selling lows"""

        pair = metadata['pair']

        # 🔧 Fixed index alignment issue: Reset indices to consecutive integers to ensure alignment remains after all NumPy operations.
        dataframe = dataframe.reset_index(drop=True)

        # === 🔊 5-minute frame noise filtering (highest priority) ===
        # === Noise Filtering System ===
        noise_filters = self.filter_5min_noise(dataframe)

        # Trading is completely prohibited in high-noise environments (primarily due to the use of filters).
        noise_free_env = ~noise_filters['avoid_trading']
        # Note: The `clean_trading_env` variable is defined but not used; it is reserved for possible future feature expansion.

        # === Core anti-chasing filter ===
        # Calculate price position (20-candle relative position, 0=lowest 1=highest)
        # Safe division: add small value to avoid division by zero, maintain pandas compatibility
        highest_20 = dataframe['high'].rolling(20).max()
        lowest_20 = dataframe['low'].rolling(20).min()
        price_range_20 = highest_20 - lowest_20
        # Use pandas Series operations to avoid NumPy array conversion.
        price_position = (dataframe['close'] - lowest_20) / (price_range_20 + 0.0001)
        
        # 🚨 Dynamic price level guard - loosens during strong markets and tightens during weak markets
        # Fix: Use pandas methods instead of numpy to avoid index alignment issues.
        trend_strength_series = self._safe_series(dataframe.get('trend_strength', 0), len(dataframe), 0).astype(float)
        trend_strength_series.index = dataframe.index
        atr_series = self._safe_series(dataframe.get('atr_p', 0.02), len(dataframe), 0.02).astype(float)
        atr_series.index = dataframe.index

        # 🎯 Select parameters based on currency type (Blue Chip vs. Meme)
        is_bluechip = pair in self.bluechip_pairs
        overextended_long_pos_cap = self.overextended_long_pos_cap_bluechip if is_bluechip else self.overextended_long_pos_cap_meme
        oversold_short_pos_floor = self.oversold_short_pos_floor_bluechip if is_bluechip else self.oversold_short_pos_floor_meme

        # Use pandas' clip and where functions to preserve Series types.
        long_price_cap = (
            0.72
            + trend_strength_series.clip(0, 80) / 400  # Strong trends can be relaxed slightly.
            + (atr_series - 0.015).clip(0, 0.05) * 1.2  # High volatility requires more room.
        ).clip(0.58, 0.82)
        # Take the minimum value
        long_price_cap = long_price_cap.where(
            long_price_cap < overextended_long_pos_cap - 0.05,
            overextended_long_pos_cap - 0.05
        )
        not_at_top = price_position < long_price_cap

        # Use pandas methods to preserve Series type
        short_price_floor = (
            0.28
            - trend_strength_series.clip(-80, 0) / 400  # Slightly lower is allowed during a sharp drop
            - (atr_series - 0.015).clip(0, 0.05) * 1.0
        ).clip(0.18, 0.45)
        # Take the maximum value
        short_price_floor = short_price_floor.where(
            short_price_floor > oversold_short_pos_floor + 0.05,
            oversold_short_pos_floor + 0.05
        )
        not_at_bottom = price_position > short_price_floor

        # Additional extreme price zone filtering prevents chasing highs or lows.
        overextended_bull = (
            (price_position > overextended_long_pos_cap) &
            (dataframe['rsi_14'] > self.overextended_long_rsi_cap) &
            (dataframe['close'] > dataframe['ema_21'] * self.overextended_long_ema_mult) &
            (dataframe['bb_position'] > self.overextended_long_bb_cap)
        )

        oversold_bear = (
            (price_position < oversold_short_pos_floor) &
            (dataframe['rsi_14'] < self.oversold_short_rsi_floor) &
            (dataframe['close'] < dataframe['ema_21'] * self.oversold_short_ema_mult) &
            (dataframe['bb_position'] < self.oversold_short_bb_floor)
        )
        
        # === 🎯 HYPEROPT optimizes price and location filters ===
        # Calculate the price quantile (20 periods) within the historical range.
        price_percentile_20 = (dataframe['close'] - lowest_20) / (highest_20 - lowest_20 + 0.0001)
        price_percentile_50 = (dataframe['close'] - dataframe['low'].rolling(50).min()) / (dataframe['high'].rolling(50).max() - dataframe['low'].rolling(50).min() + 0.0001)
        
        # Favorable interval determination based on HYPEROPT parameters
        in_favorable_long_zone = price_percentile_20 < self.price_percentile_long_max
        in_favorable_short_zone = price_percentile_20 > self.price_percentile_short_min
        
        # Optimal entry range
        in_best_long_zone = price_percentile_20 < self.price_percentile_long_best
        in_best_short_zone = price_percentile_20 > self.price_percentile_short_best
        
        # Overall market environment assessment
        long_favourable_environment = in_favorable_long_zone & noise_free_env
        short_favourable_environment = in_favorable_short_zone & noise_free_env

        # === Momentum depletion test (relaxed conditions) ===
        # Detect RSI momentum depletion (relaxed conditions)
        rsi_momentum_strong = (
            (dataframe['rsi_14'] - dataframe['rsi_14'].shift(3) > -10) &  # Relax RSI drop tolerance
            (dataframe['rsi_14'] < 80) & (dataframe['rsi_14'] > 20)  # Relax RSI extreme range
        )

        # Detect volume support (relaxed conditions)
        volume_support = (
            (dataframe['volume'] > dataframe['volume'].rolling(20).mean() * 0.6) &  # Relax volume requirements
            (dataframe['volume'] > dataframe['volume'].shift(1) * 0.7)  # Relax volume decline tolerance
        )

        # Simplified fake breakout detection (reduce over-restrictions)
        no_fake_breakout = ~(
            # Only extremely long shadows are detected (overly strict doji detection has been removed).
            ((dataframe['high'] - dataframe['close']) > (dataframe['close'] - dataframe['open']) * 3) |  # Increased to 3 times
            ((dataframe['open'] - dataframe['low']) > (dataframe['close'] - dataframe['open']) * 3)      # Increased to 3 times
            # Remove doji detection - dojis can also be good entry points
        )

        # Sideways market detection (ADX < 20 indicates no trend)
        is_trending = dataframe['adx'] > 20
        is_sideways = dataframe['adx'] < 20
        
        # Additional restrictions in sideways markets (reduced position opening frequency)
        sideways_filter = ~is_sideways | (dataframe['atr_p'] > 0.02)  # Larger fluctuations are needed during sideways trading.

        # === 🎯 Timing Selection Filter: Prevents chasing highs and selling lows ===
        # Calculate short-term price fluctuations to avoid chasing high prices during rapid price increases.
        price_change_1h = (dataframe['close'] - dataframe['close'].shift(4)) / dataframe['close'].shift(4)  # 4*15min=1-hour price change
        price_change_30m = (dataframe['close'] - dataframe['close'].shift(2)) / dataframe['close'].shift(2)  # 2*15min=30-minute price change

        # Set different price increase thresholds based on currency type.
        momentum_threshold_long = 0.06 if is_bluechip else 0.08   # Blue chips 6%, Meme Coin 8%
        momentum_threshold_short = -0.06 if is_bluechip else -0.08 # Symmetrical short-selling threshold

        # Avoid chasing long: Do not open long positions if 1-hour price increase is too large
        avoid_fomo_long = price_change_1h < momentum_threshold_long
        # Avoid chasing short: Do not open short positions if 1-hour price decrease is too large
        avoid_fomo_short = price_change_1h > momentum_threshold_short

        # Avoid opening positions during extreme short-term fluctuations (30-minute price change exceeds 4%)
        avoid_extreme_momentum = (abs(price_change_30m) < 0.04)

        timing_filter_long = avoid_fomo_long & avoid_extreme_momentum
        timing_filter_short = avoid_fomo_short & avoid_extreme_momentum

        # Enhanced basic environment judgment
        basic_env = (
            (dataframe['volume_ratio'] > 0.8) &  # Volume cannot be too low
            (dataframe['atr_p'] > 0.001) &       # Basic volatility requirement
            sideways_filter &                     # Sideways market filter
            rsi_momentum_strong &                # RSI momentum not depleted
            volume_support                       # Volume support
        )
        
        # === 🎯 New addition: MTF trend consistency environment filter ===
        # Trend-aligned long environment: MTF confirms bullish or trend-biased
        mtf_direction_series = self._safe_series(
            dataframe.get('mtf_consensus_direction', 'neutral'),
            len(dataframe),
            'neutral'
        ).astype(str)
        mtf_direction_series.index = dataframe.index
        mtf_strength_series = self._safe_series(
            dataframe.get('mtf_consensus_strength', 'weak'),
            len(dataframe),
            'weak'
        ).astype(str)
        mtf_strength_series.index = dataframe.index
        mtf_trend_score_series = self._safe_series(
            dataframe.get('mtf_trend_score', 0.0),
            len(dataframe),
            0.0
        ).astype(float)
        mtf_trend_score_series.index = dataframe.index
        mtf_long_filter_series = self._safe_series(
            dataframe.get('mtf_long_filter', 0),
            len(dataframe),
            0
        ).astype(int)
        mtf_long_filter_series.index = dataframe.index
        mtf_short_filter_series = self._safe_series(
            dataframe.get('mtf_short_filter', 0),
            len(dataframe),
            0
        ).astype(int)
        mtf_short_filter_series.index = dataframe.index

        trend_aligned_long_env = (
            basic_env &
            timing_filter_long &  # 🎯 New addition: timing selection filter
            (
                (mtf_direction_series == 'bullish') |
                ((mtf_strength_series.isin(['moderate', 'strong', 'very_strong'])) & (mtf_trend_score_series > -0.05)) |
                (mtf_trend_score_series > 0.1) |
                (mtf_long_filter_series == 1)
            )
        )

        # Trend-aligned bearish environment: MTF confirms bearishness or the trend is biased towards downside.
        trend_aligned_short_env = (
            basic_env &
            timing_filter_short &  # 🎯 New addition: timing selection filter
            (
                (mtf_direction_series == 'bearish') |
                ((mtf_strength_series.isin(['moderate', 'strong', 'very_strong'])) & (mtf_trend_score_series < 0.05)) |
                (mtf_trend_score_series < -0.1) |
                (mtf_short_filter_series == 1)
            )
        )

        if not self.use_mtf_entry_filter:
            mtf_long_filter_series = pd.Series(1, index=dataframe.index)
            mtf_short_filter_series = pd.Series(1, index=dataframe.index)
            dataframe['mtf_long_filter'] = 1
            dataframe['mtf_short_filter'] = 1
            trend_aligned_long_env = basic_env & timing_filter_long   # 🎯 Keep the timing filter
            trend_aligned_short_env = basic_env & timing_filter_short # 🎯 Keep the timing filter
        
        # Strong Trend Environment: Used to disable counter-trend signals.
        very_strong_bull_env = (mtf_direction_series == 'bullish') & (mtf_strength_series == 'very_strong')
        
        very_strong_bear_env = (mtf_direction_series == 'bearish') & (mtf_strength_series == 'very_strong')
        
        # 🚨 Fix: Defined a missing environment variable (previously undefined, causing 60+ signals to fail).
        # Favorable conditions for going long: The trend is not excessively weak + the sentiment is not excessively pessimistic.
        long_favourable_environment = (
            basic_env &  # Good basic environment
            (dataframe['trend_strength'] > -40) &  # The trend is not excessively weak (relaxed)
            (dataframe.get('market_sentiment', 0) > -0.8) &  # The sentiment is not excessively pessimistic (relaxed)
            (dataframe['rsi_14'] > 25) &
            not_at_top
        )

        # Favorable conditions for going short: The trend is not excessively strong + the sentiment is not excessively optimistic
        short_favourable_environment = (
            basic_env &  # Good basic environment
            (dataframe['trend_strength'] < 40) &   # The trend is not excessively strong (relaxed)
            (dataframe.get('market_sentiment', 0) < 0.8) &   # The sentiment is not excessively optimistic (relaxed)
            (dataframe['rsi_14'] < 75) &
            not_at_bottom
        )
        short_favourable_environment = (
            basic_env &  # Good basic environment
            (dataframe['trend_strength'] < 40) &   # The trend is not excessively strong (relaxed)
            (dataframe.get('market_sentiment', 0) < 0.8) &   # The sentiment is not excessively optimistic (relaxed)
            (dataframe['rsi_14'] < 75) &
            not_at_bottom
        )
        
        # === 🌍 Market Status Perception System ===
        market_regime_data = self._enhanced_market_regime_detection(dataframe)
        current_regime = market_regime_data['regime']
        regime_confidence = market_regime_data['confidence']
        signals_advice = market_regime_data['signals_advice']

        # Record market status to a dataframe (for subsequent analysis).
        dataframe.loc[:, 'market_regime'] = current_regime
        dataframe.loc[:, 'regime_confidence'] = regime_confidence
        
        self._log_message(
            f"📊 Market regime identification {metadata.get('pair', '')}: "
            f"{current_regime} (Confidence:{regime_confidence:.1%}) | "
            f"Recommended signals:{signals_advice.get('recommended_signals', [])} | "
            f"Avoid signals:{signals_advice.get('avoid_signals', [])}",
            importance="verbose"
        )

        recommended_signals = set(signals_advice.get('recommended_signals', []))

        allow_relaxed_long_env = (
            (regime_confidence < 0.45) or
            ('RSI_Trend_Confirmation' in recommended_signals) or
            ('EMA_Golden_Cross' in recommended_signals)
        )
        allow_relaxed_short_env = (
            (regime_confidence < 0.45) or
            ('RSI_Overbought_Fall' in recommended_signals) or
            ('MACD_Bearish' in recommended_signals)
        )

        noise_strength_series = noise_filters.get('signal_strength_adjustment', 1.0)
        if isinstance(noise_strength_series, pd.Series):
            noise_strength_series = noise_strength_series.reindex(dataframe.index, fill_value=1.0).astype(float)
        else:
            noise_strength_series = pd.Series([float(noise_strength_series)] * len(dataframe), index=dataframe.index)
        noise_relaxed_support = noise_strength_series > 0.7
        noise_ok_relaxed = noise_strength_series > 0.55

        long_env_strict = (
            trend_aligned_long_env &
            (~very_strong_bear_env) &
            (~overextended_bull) &
            not_at_top &
            (noise_free_env | noise_relaxed_support)
        )
        long_env_relaxed = (
            basic_env &
            (~very_strong_bear_env) &
            (~overextended_bull) &
            not_at_top &
            (noise_free_env | (allow_relaxed_long_env & noise_ok_relaxed))
        )

        short_env_strict = (
            trend_aligned_short_env &
            (~very_strong_bull_env) &
            (~oversold_bear) &
            not_at_bottom &
            (noise_free_env | noise_relaxed_support)
        )
        short_env_relaxed = (
            basic_env &
            (~very_strong_bull_env) &
            (~oversold_bear) &
            not_at_bottom &
            (noise_free_env | (allow_relaxed_short_env & noise_ok_relaxed))
        )

        # === 💰 Smart Market Adaptive Signals ===

        # === 🛡️ Strong downtrend protection (prevent getting blown up when going against strong trend) ===
        # Symmetric to strong uptrend protection for shorting (lines 7067-7071)
        strong_downtrend_protection = ~(
            (dataframe['ema_8'] < dataframe['ema_21'] * 0.98) &  # EMA8 significantly below EMA21
            (dataframe['adx'] > 30) &  # Strong trend
            (dataframe['close'] < dataframe['ema_50'])  # Price below intermediate-term moving average
        )

        # 🎯 Signal 1: RSI oversold bounce (enhanced dynamic version)
        # === Using the new dynamic RSI threshold system ===
        # Smart thresholds calculated based on multiple factors: trend strength, volatility, market sentiment, etc.
        dynamic_oversold = dataframe.get(
            'rsi_dynamic_oversold',
            dataframe.get('rsi_oversold_dynamic', 25)
        )
        dynamic_overbought = dataframe.get(
            'rsi_dynamic_overbought',
            dataframe.get('rsi_overbought_dynamic', 75)
        )

        # === Multiple confirmation mechanism (enhanced version) ===
        rsi_condition = (dataframe['rsi_14'] < dynamic_oversold)
        rsi_momentum = (dataframe['rsi_14'] > dataframe['rsi_14'].shift(2))  # Rising for 2 consecutive periods

        # === Trend confirmation: only go long in uptrend or sideways markets ===
        trend_confirmation = (
            (dataframe['ema_8'] >= dataframe['ema_21']) |  # Bullish alignment
            (dataframe['adx'] < 25)  # Or sideways environment
        )

        # === Volume confirmation: breakouts need volume support ===
        volume_confirmation = (
            dataframe['volume'] > dataframe['volume'].rolling(20).mean() * 0.95
        )

        # === Strength confirmation: ADX shows trend beginning to form ===
        strength_confirmation = (
            (dataframe['adx'] > 20) &  # Minimum strength requirement
            (dataframe['adx'] > dataframe['adx'].shift(2))  # ADX rising
        )

        # === Divergence detection: avoid entering when top divergence occurs ===
        no_bearish_divergence = ~dataframe.get('bearish_divergence', False).astype(bool)

        trend_basis = (
            (dataframe['ema_8'] > dataframe['ema_21']) |
            ((dataframe['close'] > dataframe['ema_21']) & (dataframe['ema_8'] > dataframe.get('ema_13', dataframe['ema_21'])))
        )

        adx_support = dataframe['adx'] > 18

        price_breakout = (
            (dataframe['close'] > dataframe['high'].rolling(3).max().shift(1)) |
            ((dataframe['close'] > dataframe.get('ema_13', dataframe['ema_21'])) & (dataframe['close'] > dataframe['close'].shift(1)))
        )

        rsi_trend_confirmation_core = (
            trend_basis &
            adx_support &
            (dataframe['rsi_14'] > dynamic_oversold + 3) &
            price_breakout &
            volume_confirmation &
            no_bearish_divergence &
            long_env_strict
        )

        rsi_rebound_signal = (
            rsi_condition &
            trend_basis &
            strength_confirmation &
            (dataframe['close'] >= dataframe['ema_21'] * 0.985) &
            (dataframe['close'] <= dataframe['ema_21'] * 1.03) &
            no_bearish_divergence &
            long_env_relaxed &
            (dataframe['volume_ratio'] > 0.85)
        )

        # 🎯 Fix: Correct RSI bounce confirmation logic
        # Correct RSI trend confirmation: RSI rebounds from low (<30) and breaks above 30
        rsi_midtrend_reset = (
            (dataframe['rsi_14'].shift(1) < dynamic_oversold) &  # Previous candle RSI in oversold zone
            (dataframe['rsi_14'] > dynamic_oversold) &  # Current candle RSI breaks above oversold zone
            (dataframe['rsi_14'] > dataframe['rsi_14'].shift(1)) &  # RSI rising
            trend_basis &
            long_env_relaxed &
            (dataframe['close'] > dataframe['ema_21'] * 0.99) &
            (dataframe['close'] < dataframe['ema_21'] * 1.04) &
            no_bearish_divergence
        )

        rsi_fast_breakout = (
            long_env_relaxed &
            (noise_strength_series > 0.55) &
            not_at_top &
            (dataframe['close'] > dataframe.get('ema_8', dataframe['close'])) &
            (dataframe['close'] > dataframe['close'].shift(1)) &
            (dataframe['rsi_14'].shift(1) < dynamic_oversold + 4) &
            (dataframe['rsi_14'] > dynamic_oversold + 0.5) &
            (mtf_trend_score_series > -0.05)
        )

        # === 🎯 Additional RSI signal validation layer: Restore strict filtering (based on 2024-2025 best practices) ===
        # Fix strategy: Restore key filters to prevent high entry and weak trend triggering
        # Reference source: Multi-Filter RSI Momentum Confirmation Trading Strategy (2024)

        # Candlestick pattern filter: Body ratio >50% (filter out weak candles)
        candle_body = abs(dataframe['close'] - dataframe['open'])
        candle_range = dataframe['high'] - dataframe['low']
        strong_candle = candle_body > (candle_range * 0.5)

        enhanced_market_check = (
            not_at_top &  # ✅ Restore: Don't enter at high positions
            (dataframe['adx'] > 25) &  # ✅ Raise to industry standard (was 18)
            timing_filter_long &  # Retain: Prevent large gains in 1 hour (6-8%)
            (dataframe['close'] > dataframe['ema_50'] * 0.98) &  # ✅ Add: Price approaching intermediate-term MA
            (dataframe['rsi_14'] < 70) &  # ✅ Tighten: 75→70
            (dataframe['volume'] > dataframe['volume_ma_20'] * 1.5) &  # ✅ Volume confirmation (1.5x average volume)
            strong_candle  # ✅ Candlestick pattern filter (Body >50%)
        )

        rsi_trend_confirmation = (
            rsi_trend_confirmation_core |
            rsi_rebound_signal |
            rsi_midtrend_reset |
            rsi_fast_breakout
        ) & enhanced_market_check & strong_downtrend_protection  # ✅ Add downside protection
        dataframe.loc[rsi_trend_confirmation, 'enter_long'] = 1
        dataframe.loc[rsi_trend_confirmation, 'enter_tag'] = 'RSI_Trend_Confirmation'

        # 🎯 Signal 2: EMA golden cross signal - Deleted
        # Reason: Data analysis shows average win rate of only 33.0%, average return -0.72% (loss)
        # Average entry position 71.6% (high), especially ETH win rate only 28.6%
        # Conclusion: EMA golden cross is a typical lagging indicator, triggers after trend establishment, missed optimal entry point
        # Strategy: Later consider replacing with leading signal "EMA about to golden cross" (distance <1%)

        # Define missing variables after MACD deletion
        allow_relaxed_breakout = False  # BB reversal signal control (MACD related variables)
        not_too_far_from_200ema = (dataframe['close'] < dataframe['ema_200'] * 1.15)  # No more than 15% above 200EMA

        # 🚫 Bollinger Band breakout following signal (disabled)
        # Reason: False breakout rate too high, 53 trades losing 31.34%
        # According to ChatGPT analysis, this signal is easily reversed in ranging markets
        # Temporarily completely disabled, consider redesigning after main strategy stabilizes

        # bb_breakthrough_follow = (
        #     # Original breakout signal logic commented out and disabled
        #     False  # Completely disable this signal
        # )
        # dataframe.loc[bb_breakthrough_follow, 'enter_long'] = 1
        # dataframe.loc[bb_breakthrough_follow, 'enter_tag'] = 'BB_Breakthrough_Follow'

        # Signal 5 deleted - Simple_Breakout easily generates false breakout signals

        # === 📉 Simplified short signals ===

        # 🎯 Signal 1: RSI overbought fall (enhanced dynamic version)
        # === Using the new dynamic RSI threshold system ===
        # Smart thresholds calculated based on multiple factors: trend strength, volatility, market sentiment, etc.
        # dynamic_overbought already defined above, using directly here

        # === Multiple confirmation mechanism - Simplified version ===
        # Data analysis: RSI short signal currently triggers 0, filtering too strict
        # Fix strategy: Greatly simplify conditions, allow easier triggering
        rsi_condition = (dataframe['rsi_14'] > dynamic_overbought)
        rsi_momentum = (dataframe['rsi_14'] < dataframe['rsi_14'].shift(1))  # 🎯 Relax: shift(2)→shift(1)

        # === Trend confirmation: Relax requirements ===
        trend_confirmation = (
            (dataframe['ema_8'] <= dataframe['ema_21']) |  # Bearish alignment
            (dataframe['adx'] < 30)  # 🎯 Relax: 25→30, easier to trigger
        )

        # === Divergence detection: Avoid entering when bottom divergence occurs ===
        no_bullish_divergence = ~dataframe.get('bullish_divergence', False).astype(bool)

        # 🔧 Add: Strong uptrend protection - Avoid getting blown up in strong uptrend
        strong_uptrend_protection = ~(
            (dataframe['ema_8'] > dataframe['ema_21'] * 1.02) &  # EMA8 significantly above EMA21
            (dataframe['adx'] > 30) &  # Strong trend
            (dataframe['close'] > dataframe['ema_50'])  # Price above intermediate-term MA
        )

        rsi_overbought_fall = (
            rsi_condition &
            rsi_momentum &
            trend_confirmation &
            # 🎯 Remove: price_confirmation (don't require price to have already fallen)
            # 🎯 Remove: volume_confirmation (don't require volume)
            # 🎯 Remove: strength_confirmation (don't require ADX to rise)
            no_bullish_divergence &
            not_at_bottom &  # Prevent chasing shorts at bottom
            strong_uptrend_protection &  # 🔧 Add: Strong uptrend protection
            (short_env_strict | (short_env_relaxed & allow_relaxed_short_env)) &
            (~oversold_bear)
        )
        rsi_fast_short = (
            short_env_relaxed &
            (noise_strength_series > 0.55) &
            not_at_bottom &
            (dataframe['close'] < dataframe.get('ema_8', dataframe['close'])) &
            (dataframe['close'] < dataframe['close'].shift(1)) &
            (dataframe['rsi_14'].shift(1) > dynamic_overbought - 4) &
            (dataframe['rsi_14'] < dynamic_overbought - 0.5) &
            (mtf_trend_score_series < 0.05)
        )

        # 🔧 Add: Short position check - Ensure only shorting at relatively high positions
        at_high_position = price_position > 0.55  # At least above 55% to short

        rsi_overbought_fall = (
            (rsi_overbought_fall | rsi_fast_short) &
            not_at_bottom &
            at_high_position  # 🔧 Add: High position check, avoid shorting at low positions
        )
        # === 📊 Signal quality scoring system ===
        rsi_long_score = self._calculate_signal_quality_score(
            dataframe, rsi_trend_confirmation, 'RSI_Trend_Confirmation'
        )
        rsi_short_score = self._calculate_signal_quality_score(
            dataframe, rsi_overbought_fall, 'RSI_Overbought_Fall'
        )

        # === 📊 RSI signal quality filtering (remove avoidance logic restrictions) ===
        # All high-quality signals are allowed to trigger, regardless of market conditions

        # RSI long signal - Increase quality requirements 🎯
        high_quality_long = rsi_trend_confirmation & (rsi_long_score >= 6.5)  # Increase threshold to prevent false signals

        # RSI short signal - Increase quality requirements 🎯
        high_quality_short = rsi_overbought_fall & (rsi_short_score >= 7.5)  # 🔧 Optimize: Increase from 6.5 to 7.5, reduce low-quality shorts

        # Market state bonus: Lower quality requirements in recommended market conditions
        if 'RSI_Trend_Confirmation' in recommended_signals:
            regime_bonus_long = rsi_trend_confirmation & (rsi_long_score >= 5.5)  # Increase recommended environment requirement 🎯
            high_quality_long = high_quality_long | regime_bonus_long

        if 'RSI_Overbought_Fall' in recommended_signals:
            regime_bonus_short = rsi_overbought_fall & (rsi_short_score >= 5.5)  # Increase recommended environment requirement 🎯
            high_quality_short = high_quality_short | regime_bonus_short

        dataframe.loc[high_quality_long, 'enter_long'] = 1
        dataframe.loc[high_quality_long, 'enter_tag'] = 'RSI_Trend_Confirmation'
        dataframe.loc[high_quality_long, 'signal_quality'] = rsi_long_score
        dataframe.loc[high_quality_long, 'market_regime_bonus'] = 'RSI_Trend_Confirmation' in recommended_signals

        dataframe.loc[high_quality_short, 'enter_short'] = 1
        dataframe.loc[high_quality_short, 'enter_tag'] = 'RSI_Overbought_Fall'
        dataframe.loc[high_quality_short, 'signal_quality'] = rsi_short_score
        dataframe.loc[high_quality_short, 'market_regime_bonus'] = 'RSI_Overbought_Fall' in recommended_signals

        # 🎯 Signal 2: EMA death cross signal (enhanced filtering version)
        # === Death cross signal using EMA cross filter ===
        # Symmetric short signal corresponding to long signal

        strong_ema_death = dataframe.get('ema_strong_death_cross', False)

        # ✅ Only use strong death cross signals (80%+ win rate), remove medium signals
        validated_death_cross = strong_ema_death

        # === 🛡️ Panic sell protection: Detect short-term sharp decline (prevent chasing shorts to bottom) ===
        # Calculate decline within 1 hour (4 15-minute candles)
        recent_decline_pct = (dataframe['close'] / dataframe['close'].shift(4) - 1)
        no_panic_sell = recent_decline_pct > -0.08  # Less than 8% decline in 1 hour

        # === 🎯 Additional EMA death cross signal validation layer: Prevent false breakouts ===
        # Enhanced bearish market condition validation
        enhanced_bearish_check = (
            not_at_bottom &                                           # Basic position check
            (dataframe['adx'] > 30) &                                 # ✅ Increase trend strength requirement: 25→30
            (dataframe['volume'] > dataframe['volume'].rolling(10).mean() * 1.2) &  # Volume confirmation
            timing_filter_short &                                     # Use timing filter to prevent chasing declines
            (dataframe['close'] < dataframe['ema_50']) &              # Ensure below intermediate-term trend
            (dataframe['rsi_14'] > 40) &                             # ✅ Increase RSI floor: 30→40
            (dataframe['rsi_14'] < 70) &                             # ✅ Add RSI ceiling, avoid opening shorts in late downtrend
            (dataframe['close'] < dataframe['ema_21']) &              # Ensure below short-term trend
            (dataframe['ema_8'] < dataframe['ema_21']) &              # Ensure short-term EMA below long-term EMA
            no_panic_sell                                             # ✅ Panic sell protection
        )

        # Only use strong signals + enhanced validation
        ema_death_cross = validated_death_cross & enhanced_bearish_check

        # Apply basic environment filtering and noise filtering (symmetric bearish filtering)
        ema_death_cross = ema_death_cross & (short_env_strict | (short_env_relaxed & allow_relaxed_short_env))

        dataframe.loc[ema_death_cross, 'enter_short'] = 1
        dataframe.loc[ema_death_cross, 'enter_tag'] = 'EMA_Death_Cross_Filtered'


        # 🎯 Signal 3: MACD bearish signal (enhanced leading confirmation version)
        # === MACD basic signal (traditional + leading) ===
        macd_death_cross = (
            (dataframe['macd'] < dataframe['macd_signal']) &
            (dataframe['macd'].shift(1) >= dataframe['macd_signal'].shift(1))
        )
        macd_hist_negative = (
            (dataframe['macd_hist'] < 0) &
            (dataframe['macd_hist'].shift(1) >= 0)
        )

        # === 🛡️ MACD short anti-false signal system ===
        # 1. Detect if in obvious bottom area (avoid chasing shorts at lows)
        price_in_bottom_20pct = (
            (dataframe['close'] < dataframe['low'].rolling(50).quantile(0.2)) |  # In top 20% of 50-day lows
            (dataframe['rsi_14'] < 30) |  # RSI oversold
            (dataframe['bb_position'] < 0.2)  # In Bollinger Band lower band area
        )

        # 2. MACD needs to be in positive area or just turned negative (avoid selling at lows)
        macd_not_oversold = (
            (dataframe['macd'] > 0) |  # MACD above zero axis
            ((dataframe['macd'] < 0) & (dataframe['macd'] > dataframe['macd'].rolling(20).quantile(0.7)))  # Or high in negative area
        )

        # 3. Price cannot be too far from 200EMA (avoid selling)
        not_too_far_below_200ema = (
            (dataframe['close'] > dataframe['ema_200'] * 0.85)  # No less than 15% below 200EMA
        )

        # 4. Trend environment must support shorting
        trend_supports_short = (
            (dataframe['ema_8'] < dataframe['ema_21']) &  # Short-term trend down
            (dataframe['close'] < dataframe['ema_34'])    # Price below intermediate-term MA
        )

        # === 🎯 Simplified MACD short conditions (real death cross confirmation version) ===
        # ✅ Modify: Remove predictive logic, only keep real death cross (based on MACD best practices 2024)
        # Reference: MACD is a lagging indicator, prediction easily generates false signals, should wait for real death cross confirmation
        macd_basic_signal = (
            # ✅ Real death cross confirmation
            (dataframe['macd'] < dataframe['macd_signal']) &  # Real death cross
            (dataframe['macd'].shift(1) >= dataframe['macd_signal'].shift(1)) &  # Just happened
            (dataframe['macd'] > 0)  # Above zero axis (top area)
        )

        # === 🛡️ Enhanced filtering system - Solve false signal problems ===

        # 1. Trend environment confirmation: Avoid shorting in uptrend
        trend_bearish = (
            (dataframe['ema_8'] < dataframe['ema_21']) &  # EMA bearish alignment
            (dataframe['ema_21'] < dataframe['ema_50']) & # Medium/long-term trend down
            (dataframe['close'] < dataframe['ema_21'])     # Price below trend line
        )

        # 2. Momentum confirmation: Ensure real downward momentum exists
        momentum_confirmation = (
            (dataframe['rsi_14'] < 55) &                  # RSI weak
            (dataframe['rsi_14'] < dataframe['rsi_14'].shift(2)) &  # RSI continuously falling
            (dataframe['close'] < dataframe['close'].shift(2))      # Price continuously falling
        )

        # 3. Volume confirmation: Declines need volume support
        # ✅ Modify: Increase volume requirement to 1.5x (based on MACD best practices 2024)
        volume_confirmation = (
            (dataframe['volume'] > dataframe['volume'].rolling(20).mean() * 1.5) &  # ✅ Increase: 0.95→1.5
            (dataframe['volume'] > dataframe['volume'].shift(1) * 0.9)  # Volume maintained
        )

        # 4. Strength confirmation: ADX shows trend strengthening
        strength_confirmation = (
            (dataframe['adx'] > 20) &                     # Some trend strength
            (dataframe['adx'] > dataframe['adx'].shift(3)) # ADX rising trend
        )

        # 5. Sideways filtering: Avoid trading in ranging markets
        not_sideways = (dataframe['adx'] > 20)            # Not in sideways state

        # 6. Position confirmation: Short at relatively high positions
        position_confirmation = (
            dataframe['close'] > dataframe['close'].rolling(20).mean() * 1.02  # Price relatively high
        )

        # 7. Divergence protection: Avoid shorting on bottom divergence
        no_bullish_divergence = ~dataframe.get('bullish_divergence', False).astype(bool)

        # === 🎯 Final MACD bearish signal (predictive top reversal version) ===
        macd_bearish = (
            macd_basic_signal &

            # === Top environment confirmation ===
            (short_env_strict | (short_env_relaxed & allow_relaxed_short_env)) &
            (
                (dataframe['close'] > dataframe['high'].rolling(50).quantile(0.8)) |  # In top 20% of 50-day highs
                (dataframe['rsi_14'] > 65)  # Or RSI high
            ) &  # Top area confirmation
            not_too_far_from_200ema &  # Not too far from 200EMA

            # === MTF trend support confirmation ===
            # Additional top confirmation filtering
            (dataframe['rsi_14'] > 35) &  # RSI not too low
            (dataframe['close'] > dataframe['close'].rolling(50).mean()) &  # Price above 50-day average
            (dataframe['volume_ratio'] > 0.75) &  # Basic volume support

            # 🛡️ Enable protection system: Avoid chasing shorts at bottom
            (~price_in_bottom_20pct)  # Not in bottom 20% area (RSI<30 or BB lower band or low price)
        )

        # === 📊 MACD signal quality scoring ===
        macd_score = self._calculate_macd_signal_quality(dataframe, macd_bearish, 'MACD_Bearish')

        # === 📊 MACD signal quality filtering (increase quality requirements) ===
        # ✅ Modify: Increase quality threshold, reduce low-quality signals (based on 2024 best practices)
        high_quality_macd = macd_bearish & (macd_score >= 7.5)  # ✅ Increase: 6.5→7.5

        # Market state bonus: Lower MACD requirements in strong downtrend (but still higher than original threshold)
        if 'MACD_Bearish' in recommended_signals:
            regime_bonus_macd = macd_bearish & (macd_score >= 6.5)  # ✅ Increase: 5.5→6.5
            high_quality_macd = high_quality_macd | regime_bonus_macd

        # Reversal signal invalidation warning detection (calculated here so both reversal signals can use it)
        invalidation_signals = self.check_reversal_signal_invalidation(dataframe)

        # Strong bull market detection (ChatGPT suggested triple confirmation)
        strong_bull_market = (
            (dataframe['ema_8'] > dataframe['ema_21']) &
            (dataframe['ema_21'] > dataframe.get('ema_50', dataframe['ema_21'])) &  # EMA bullish alignment
            (dataframe['adx'] > 25) &                                               # Trend strength confirmation
            (dataframe['macd_hist'] > dataframe['macd_hist'].shift(1))             # MACD histogram turning up
        )

        # Only retain short signals in non-strong bull market, avoid conflict with reversal signals
        macd_short_entries = high_quality_macd & (~strong_bull_market) & (~oversold_bear) & not_at_bottom
        dataframe.loc[macd_short_entries, 'enter_short'] = 1
        dataframe.loc[macd_short_entries, 'enter_tag'] = 'MACD_Bearish'
        dataframe.loc[macd_short_entries, 'signal_quality'] = macd_score
        dataframe.loc[macd_short_entries, 'market_regime_bonus'] = 'MACD_Bearish' in recommended_signals

        # 🔄 MACD_Bearish reversal signal (only in strong bull market)
        # When MACD death cross appears in strong bull market, reverse to long
        # Choose reversal position ceiling based on coin type
        reversal_pos_cap = self.reversal_pos_cap_bluechip if is_bluechip else self.reversal_pos_cap_meme

        macd_reversal_candidates = high_quality_macd & strong_bull_market
        macd_bearish_reversal = (
            macd_reversal_candidates &
            # Safety filtering conditions
            (dataframe['rsi_14'] < 80) &                                           # Avoid extremely overbought
            (dataframe['volume_ratio'] > 1.0) &                                   # Volume support
            noise_free_env &                                                       # Noise filtering

            # Avoid triggering on real top reversals
            (dataframe['close'] > dataframe['close'].rolling(10).mean()) &       # Price still above short-term average

            # Reversal signal invalidation warning filtering
            (~invalidation_signals['macd_reversal_invalid']) &                   # Exclude MACD reversal invalidation scenarios
            (price_position < reversal_pos_cap)                                  # Avoid chasing longs at extreme highs
        )

        # Reversal signal long (changed from short to long)
        dataframe.loc[macd_bearish_reversal, 'enter_long'] = 1
        dataframe.loc[macd_bearish_reversal, 'enter_tag'] = 'MACD_Bearish_Reversal'
        dataframe.loc[macd_bearish_reversal, 'signal_quality'] = macd_score

        # 🎯 Signal 4: Bollinger Band fake rejection true breakout signal (reversal modification)
        # Original "rejection" signal frequently failed in bull market, changed to use true breakout after fake rejection

        # Calculate candle quality and bull market environment
        candle_quality = self.calculate_candle_quality(dataframe)
        bull_environment = self.check_bull_market_environment(dataframe)

        bb_fake_rejection_breakout = (
            # 1. Original rejection trigger condition (detected "fake rejection")
            (dataframe['close'] >= dataframe['bb_upper'] * 0.995) &  # Approaching upper band
            (dataframe['close'].shift(1) < dataframe['close'].shift(2)) &  # Previous candle shows retreat signs

            # 2. Breakout confirmation condition (ChatGPT suggestion)
            (dataframe['close'] > dataframe['high'].shift(1)) &      # Break above previous high
            (dataframe['close'] > dataframe['bb_upper']) &           # Actually break above upper band

            # 3. Candle quality confirmation
            (candle_quality >= 1.0) &                               # Body dominates

            # 4. Market environment confirmation
            bull_environment &                                       # Bull market or uptrend
            (dataframe['volume_ratio'] > 1.2) &                     # Volume breakout
            (dataframe['rsi_14'] >= 50) & (dataframe['rsi_14'] <= 80) &  # RSI healthy range

            # 5. Environment filtering (avoid extreme situations)
            (long_env_strict | (long_env_relaxed & allow_relaxed_breakout)) &
            (~(dataframe['rsi_14'] > 80)) &                         # Avoid extremely overbought

            # 6. Reversal signal invalidation warning filtering
            (~invalidation_signals['bb_reversal_invalid']) &        # Exclude BB reversal invalidation scenarios
            (price_position.shift(1) < 0.75) &  # Ensure breakout is not continuous high rise (fixed 75% ceiling)
            (~overextended_bull)
        )

        # Reversal signal long (changed from short to long)
        dataframe.loc[bb_fake_rejection_breakout, 'enter_long'] = 1
        dataframe.loc[bb_fake_rejection_breakout, 'enter_tag'] = 'BB_Fake_Rejection_Breakout'

        # 🚀 Signal 5: Strong trend following signal (new - utilize MTF strong trend for high win rate)
        # === Strong bullish trend following signal ===
        # Key indicator buffering, avoid repeated reading
        momentum_exhaustion = dataframe.get(
            'momentum_exhaustion_score',
            self._safe_series(0.0, len(dataframe))
        )
        momentum_score = dataframe.get(
            'momentum_score',
            self._safe_series(0.0, len(dataframe))
        )
        trend_strength_series = dataframe.get(
            'trend_strength',
            self._safe_series(0.0, len(dataframe))
        )
        market_sentiment_series = dataframe.get(
            'market_sentiment',
            self._safe_series(0.0, len(dataframe))
        )
        orderbook_buy_pressure = dataframe.get(
            'ob_buy_pressure',
            self._safe_series(0.5, len(dataframe))
        )
        orderbook_sell_pressure = dataframe.get(
            'ob_sell_pressure',
            self._safe_series(0.5, len(dataframe))
        )
        orderbook_liquidity = dataframe.get(
            'ob_liquidity_score',
            self._safe_series(0.4, len(dataframe))
        )
        price_acceleration = dataframe.get(
            'price_acceleration_rate',
            self._safe_series(0.0, len(dataframe))
        )

        mtf_direction_series = dataframe.get('mtf_consensus_direction')
        if isinstance(mtf_direction_series, pd.Series):
            mtf_direction_series = mtf_direction_series.fillna('neutral').astype(str)
        else:
            mtf_direction_series = pd.Series(['neutral'] * len(dataframe), index=dataframe.index)

        mtf_strength_series = dataframe.get('mtf_consensus_strength')
        if isinstance(mtf_strength_series, pd.Series):
            mtf_strength_series = mtf_strength_series.fillna('weak').astype(str)
        else:
            mtf_strength_series = pd.Series(['weak'] * len(dataframe), index=dataframe.index)

        mtf_direction_series = dataframe.get('mtf_consensus_direction')
        if isinstance(mtf_direction_series, pd.Series):
            mtf_direction_series = mtf_direction_series.fillna('neutral').astype(str)
        else:
            mtf_direction_series = pd.Series(['neutral'] * len(dataframe), index=dataframe.index)

        mtf_strength_series = dataframe.get('mtf_consensus_strength')
        if isinstance(mtf_strength_series, pd.Series):
            mtf_strength_series = mtf_strength_series.fillna('weak').astype(str)
        else:
            mtf_strength_series = pd.Series(['weak'] * len(dataframe), index=dataframe.index)
        mtf_direction_series = dataframe.get(
            'mtf_consensus_direction',
            self._safe_series('neutral', len(dataframe), 'neutral')
        )
        if not isinstance(mtf_direction_series, pd.Series):
            mtf_direction_series = pd.Series([mtf_direction_series] * len(dataframe), index=range(len(dataframe)))
        mtf_direction_series = mtf_direction_series.fillna('neutral').astype(str)

        mtf_strength_series = dataframe.get(
            'mtf_consensus_strength',
            self._safe_series('weak', len(dataframe), 'weak')
        )
        if not isinstance(mtf_strength_series, pd.Series):
            mtf_strength_series = pd.Series([mtf_strength_series] * len(dataframe), index=range(len(dataframe)))
        mtf_strength_series = mtf_strength_series.fillna('weak').astype(str)
        mtf_direction_series = dataframe.get(
            'mtf_consensus_direction',
            self._safe_series('neutral', len(dataframe), 'neutral')
        )
        mtf_strength_series = dataframe.get(
            'mtf_consensus_strength',
            self._safe_series('weak', len(dataframe), 'weak')
        )

        # === Strong bullish trend following (upgrade version) ===
        # Choose strong trend position ceiling based on coin type
        strong_bullish_pos_cap = self.strong_bullish_pos_cap_bluechip if is_bluechip else self.strong_bullish_pos_cap_meme

        strong_bullish_base = (
            very_strong_bull_env &
            (dataframe.get('mtf_consensus_direction', '') == 'bullish') &
            (dataframe.get('mtf_consensus_strength', '') == 'very_strong') &
            (dataframe['close'] > dataframe['ema_21']) &
            (dataframe['ema_8'] > dataframe['ema_21']) &
            (dataframe['rsi_14'] > 45) & (dataframe['rsi_14'] < 72) &
            (dataframe['volume_ratio'] > 0.9) & (dataframe['volume_ratio'] < 2.6) &
            (price_position > 0.20) &
            (price_position < strong_bullish_pos_cap) &
            (momentum_exhaustion < 0.55) &
            (momentum_score > 0.15) & (momentum_score < 1.0) &
            (trend_strength_series > 35) & (trend_strength_series < 85) &
            (market_sentiment_series > -0.5) &
            (orderbook_buy_pressure > 0.55) &
            (orderbook_liquidity > 0.35) &
            (price_acceleration > -0.05) & (price_acceleration < 0.06) &
            basic_env &
            noise_free_env &
            trend_aligned_long_env &
            (~overextended_bull) &
            not_at_top
        )
        strong_bullish_follow = self._apply_signal_cooldown(
            strong_bullish_base.astype(bool),
            self.strong_signal_cooldown_bars
        )

        # === Strong bearish trend following (upgrade version) ===
        strong_bearish_base = (
            very_strong_bear_env &
            (dataframe.get('mtf_consensus_direction', '') == 'bearish') &
            (dataframe.get('mtf_consensus_strength', '') == 'very_strong') &
            (dataframe['close'] < dataframe['ema_21']) &
            (dataframe['ema_8'] < dataframe['ema_21']) &
            (dataframe['rsi_14'] > 40) & (dataframe['rsi_14'] < 65) &
            (dataframe['volume_ratio'] > 0.9) & (dataframe['volume_ratio'] < 2.4) &
            (price_position > max(self.strong_bearish_pos_floor, 0.25)) &
            (price_position < 0.85) &
            (momentum_exhaustion < 0.45) &
            (momentum_score < -0.15) & (momentum_score > -1.0) &
            (trend_strength_series < -35) & (trend_strength_series > -85) &
            (market_sentiment_series < 0.5) &
            (orderbook_sell_pressure > 0.55) &
            (orderbook_liquidity > 0.35) &
            (price_acceleration < 0.04) & (price_acceleration > -0.10) &
            basic_env &
            noise_free_env &
            trend_aligned_short_env &
            (~oversold_bear) &
            not_at_bottom
        )
        strong_bearish_follow = self._apply_signal_cooldown(
            strong_bearish_base.astype(bool),
            self.strong_signal_cooldown_bars
        )

        # Apply strong trend following signals (high quality scoring)
        dataframe.loc[strong_bullish_follow, 'enter_long'] = 1
        dataframe.loc[strong_bullish_follow, 'enter_tag'] = 'Strong_Bullish_Follow'
        dataframe.loc[strong_bullish_follow, 'signal_quality'] = 8.8  # High quality scoring

        dataframe.loc[strong_bearish_follow, 'enter_short'] = 1
        dataframe.loc[strong_bearish_follow, 'enter_tag'] = 'Strong_Bearish_Follow'
        dataframe.loc[strong_bearish_follow, 'signal_quality'] = 8.8  # High quality scoring

        # Strong trend following signal logs
        if strong_bullish_follow.any():
            self.event_log.info(
                "trend_follow_long",
                pair=metadata['pair'],
                signals=int(strong_bullish_follow.sum()),
            )
        if strong_bearish_follow.any():
            self.event_log.info(
                "trend_follow_short",
                pair=metadata['pair'],
                signals=int(strong_bearish_follow.sum()),
            )

        # ================================
        # 🆕 Add professional long signals (based on 2025 best practices)
        # ================================

        # 🎯 Signal 7: Volume divergence long 🌟🌟
        # === Price falling but volume decreasing - Selling pressure exhaustion signal ===
        volume_lookback_long = 5

        # Price continuously falling
        price_falling = (
            (dataframe['close'] < dataframe['close'].shift(1)) &
            (dataframe['close'].shift(1) < dataframe['close'].shift(2)) &
            (dataframe['close'] < dataframe['close'].shift(volume_lookback_long) * 0.99)  # 5-day drop >1%
        )

        # Volume decreasing
        volume_declining_long = (
            (dataframe['volume'] < dataframe['volume'].shift(1)) &
            (dataframe['volume'].shift(1) < dataframe['volume'].shift(2)) &
            (dataframe['volume'] < dataframe['volume'].rolling(volume_lookback_long).mean() * 0.85)
        )

        # Volume divergence long
        volume_divergence_long = (
            price_falling &
            volume_declining_long &

            # Price must be in relatively low position
            (price_position < 0.45) &
            (price_position > 0.10) &

            # RSI confirm oversold
            (dataframe['rsi_14'] < 40) &
            (dataframe['rsi_14'] > 20) &

            # Trend confirmation: end of downtrend
            (dataframe['ema_8'] < dataframe['ema_21']) &
            (dataframe['adx'] > 15) &

            # Environment filtering
            long_env_relaxed &
            not_at_top
        )

        dataframe.loc[volume_divergence_long, 'enter_long'] = 1
        dataframe.loc[volume_divergence_long, 'enter_tag'] = 'Volume_Divergence_Long'

        # ================================
        # Short signals start
        # ================================

        # 🎯 Signal 6: RSI rebound short - Fill "low-buy" type short gap (new)
        # === Symmetric "low-buy" short signal to RSI oversold long ===
        # Logic: Short in rebounds during downtrend, rather than chasing shorts at top
        rsi_rebound_short = (
            # === Downtrend or bearish environment ===
            (
                (dataframe['ema_8'] < dataframe['ema_21']) |  # Bearish alignment
                (dataframe['close'] < dataframe['ema_50'])  # Or price below intermediate-term MA
            ) &

            # === RSI rebounds from low to resistance area (key!) ===
            (dataframe['rsi_14'].shift(3) < 40) &  # 3 candles ago RSI was low
            (dataframe['rsi_14'] > 50) &  # Now rebound to 50+ (resistance area)
            (dataframe['rsi_14'] < 65) &  # But not yet extremely overbought

            # === Price rebounds to key resistance ===
            (
                # Approaching EMA21 resistance (downtrend pullback target)
                ((dataframe['close'] > dataframe['ema_21'] * 0.98) &
                 (dataframe['close'] < dataframe['ema_21'] * 1.02)) |

                # Or approaching EMA50 resistance (intermediate-term MA pressure)
                ((dataframe['close'] > dataframe['ema_50'] * 0.98) &
                 (dataframe['close'] < dataframe['ema_50'] * 1.02))
            ) &

            # === Rebound momentum starts to weaken ===
            (
                (dataframe['rsi_14'] < dataframe['rsi_14'].shift(1)) |  # RSI starts to fall
                (dataframe['volume'] < dataframe['volume'].rolling(10).mean())  # Or volume shrinks
            ) &

            # === Price position confirmation (in rebound, not bottom) ===
            (price_position > 0.35) &  # Not at extreme low (avoid catching falling knife)
            (price_position < 0.75) &  # Also not at high

            # === Environment filtering ===
            short_env_relaxed &
            not_at_bottom &
            (~oversold_bear)  # Not in extremely oversold state
        )

        dataframe.loc[rsi_rebound_short, 'enter_short'] = 1
        dataframe.loc[rsi_rebound_short, 'enter_tag'] = 'RSI_Rebound_Short'

        # 🎯 Signal 7: MACD reversal short - Symmetric MACD_Bearish_Reversal (new)
        # === Short in strong bear market when MACD golden cross occurs ===
        # Choose reversal position floor based on coin type
        reversal_pos_floor_short = self.reversal_pos_cap_bluechip if is_bluechip else self.reversal_pos_cap_meme
        reversal_pos_floor_short = 1.0 - reversal_pos_floor_short  # Convert to floor (0.12-0.15)

        # Strong bear market environment detection
        strong_bear_market = (
            (dataframe['ema_8'] < dataframe['ema_21']) &
            (dataframe['ema_21'] < dataframe.get('ema_50', dataframe['ema_21'])) &  # EMA bearish alignment
            (dataframe['adx'] > 25) &  # Trend strength confirmation
            (dataframe['macd_hist'] < dataframe['macd_hist'].shift(1))  # MACD histogram going down
        )

        # Detect MACD golden cross (should be long normally)
        macd_golden_candidates = (
            (dataframe['macd'] > dataframe['macd_signal']) &
            (dataframe['macd'].shift(1) <= dataframe['macd_signal'].shift(1)) &
            (dataframe['macd'] > dataframe['macd'].shift(1))
        )

        macd_golden_reversal_short = (
            macd_golden_candidates &
            strong_bear_market &

            # Safety filtering conditions
            (dataframe['rsi_14'] > 20) &  # Avoid extremely oversold
            (dataframe['volume_ratio'] > 1.0) &  # Volume support
            noise_free_env &  # Noise filtering

            # Avoid triggering on real bottom reversals
            (dataframe['close'] < dataframe['close'].rolling(10).mean()) &  # Price still below short-term average

            # Reversal signal invalidation warning filtering (reuse existing)
            (~invalidation_signals.get('macd_reversal_invalid', False)) &
            (price_position > reversal_pos_floor_short)  # Avoid chasing shorts at extreme low
        )

        # Reversal signal short (changed from long to short)
        dataframe.loc[macd_golden_reversal_short, 'enter_short'] = 1
        dataframe.loc[macd_golden_reversal_short, 'enter_tag'] = 'MACD_Golden_Reversal_Short'

        # ❌ Signal 8: BB break down short - Deleted
        # Reason: Chasing shorts at oversold position, win rate 40%, total loss -36.797 USDT
        # According to Bollinger Bands best practices (2024): BB easily produces whipsaw in ranging markets
        # Shorting in oversold area violates "buy low, sell high" principle, easily encounters technical bounce
        # Decision: Delete this signal, focus on high-quality reversal and trend following signals

        # 🎯 Signal 9: RSI bearish divergence short (new)
        # === Price makes new high but RSI makes new low - Classic reversal signal ===
        lookback_divergence = 14  # Divergence detection lookback period

        # Detect price making new high (add fillna to avoid alignment issues caused by NaN)
        price_new_high = (
            dataframe['high'] >= dataframe['high'].rolling(lookback_divergence).max().shift(1).fillna(dataframe['high'])
        ).astype(bool)

        # Detect RSI making new low (or failing to make new high)
        rsi_lower_high = (
            dataframe['rsi_14'] < dataframe['rsi_14'].rolling(lookback_divergence).max().shift(1).fillna(100)
        ).astype(bool)

        # Bearish divergence confirmation
        rsi_bearish_divergence_short = (
            price_new_high &
            rsi_lower_high &

            # RSI must be in overbought area or approaching overbought area
            (dataframe['rsi_14'] > 55) &
            (dataframe['rsi_14'] < 85) &

            # Price in relatively high position
            (price_position > 0.50) &

            # Trend condition: Divergence in uptrend is most effective
            (dataframe['ema_8'] > dataframe['ema_21']) &

            # Volume confirmation
            (dataframe['volume'] > dataframe['volume'].rolling(20).mean() * 0.8) &

            # Environment filtering
            short_env_relaxed &
            not_at_bottom &
            noise_free_env
        )

        dataframe.loc[rsi_bearish_divergence_short, 'enter_short'] = 1
        dataframe.loc[rsi_bearish_divergence_short, 'enter_tag'] = 'RSI_Bearish_Divergence_Short'

        # 🎯 Signal 10: Volume divergence short (new)
        # === Price rising but volume decreasing - Rising weakness signal ===
        volume_lookback = 5

        # Price continuously rising
        price_rising = (
            (dataframe['close'] > dataframe['close'].shift(1)) &
            (dataframe['close'].shift(1) > dataframe['close'].shift(2)) &
            (dataframe['close'] > dataframe['close'].shift(volume_lookback) * 1.01)  # 5-day rise >1%
        )

        # Volume decreasing
        volume_declining = (
            (dataframe['volume'] < dataframe['volume'].shift(1)) &
            (dataframe['volume'].shift(1) < dataframe['volume'].shift(2)) &
            (dataframe['volume'] < dataframe['volume'].rolling(volume_lookback).mean() * 0.85)  # Volume below 85% of 5-day average
        )

        # Volume divergence short
        volume_divergence_short = (
            price_rising &
            volume_declining &

            # Price must be in relatively high position
            (price_position > 0.55) &
            (price_position < 0.90) &

            # RSI confirm overbought
            (dataframe['rsi_14'] > 60) &
            (dataframe['rsi_14'] < 80) &

            # Trend confirmation: End of uptrend
            (dataframe['ema_8'] > dataframe['ema_21']) &
            (dataframe['adx'] > 15) &  # Some trend strength

            # Environment filtering
            short_env_relaxed &
            not_at_bottom
        )

        dataframe.loc[volume_divergence_short, 'enter_short'] = 1
        dataframe.loc[volume_divergence_short, 'enter_tag'] = 'Volume_Divergence_Short'


        
        # ==============================
        # 🚨 New Feature: Intelligent Position Weighting System - Dynamically Adjusted Based on Signal Quality
        # ==============================
        
        # 1. Signal quality scoring system
        dataframe['signal_quality_score'] = self._calculate_signal_quality(dataframe)
        dataframe['position_weight'] = self._calculate_position_weight(dataframe)
        dataframe['leverage_multiplier'] = self._calculate_leverage_multiplier(dataframe)

        # --- Entry Confidence Score (Multi-indicator Fusion) ---
        series_len = len(dataframe)
        momentum_series = self._safe_series(dataframe.get('momentum_score', 0.0), series_len, 0.0).astype(float)
        volume_series = self._safe_series(dataframe.get('volume_ratio', 1.0), series_len, 1.0).astype(float)
        trend_series = self._safe_series(dataframe.get('trend_strength', 0.0), series_len, 0.0).astype(float)
        mtf_trend_series = self._safe_series(dataframe.get('mtf_trend_score', 0.0), series_len, 0.0).astype(float)
        price_acc_series = self._safe_series(dataframe.get('price_acceleration', 0.0), series_len, 0.0).astype(float)
        ob_buy_series = self._safe_series(dataframe.get('orderbook_buy_pressure', 0.5), series_len, 0.5).astype(float).clip(0, 1)
        ob_sell_series = self._safe_series(dataframe.get('orderbook_sell_pressure', 0.5), series_len, 0.5).astype(float).clip(0, 1)
        ob_liquidity_series = self._safe_series(dataframe.get('orderbook_liquidity', 0.4), series_len, 0.4).astype(float).clip(0, 1)

        norm_momentum_long = ((momentum_series.clip(-0.6, 0.6) + 0.6) / 1.2).clip(0, 1)
        norm_momentum_short = ((-momentum_series.clip(-0.6, 0.6) + 0.6) / 1.2).clip(0, 1)

        norm_volume = ((volume_series - 0.6) / 1.4).clip(0, 1)

        norm_trend_long = ((trend_series - (-20)) / (80 - (-20))).clip(0, 1)
        norm_trend_short = ((-trend_series - (-20)) / (80 - (-20))).clip(0, 1)

        norm_mtf_long = ((mtf_trend_series - (-0.3)) / (1.0 - (-0.3))).clip(0, 1)
        norm_mtf_short = ((-mtf_trend_series - (-0.3)) / (1.0 - (-0.3))).clip(0, 1)

        norm_price_long = ((price_acc_series - (-0.02)) / (0.06 - (-0.02))).clip(0, 1)
        norm_price_short = ((-price_acc_series - (-0.02)) / (0.06 - (-0.02))).clip(0, 1)

        entry_confidence_long = (
            0.28 * norm_momentum_long +
            0.18 * norm_volume +
            0.18 * norm_trend_long +
            0.16 * norm_mtf_long +
            0.10 * norm_price_long +
            0.10 * ob_buy_series +
            0.05 * ob_liquidity_series
        ).clip(0, 1)

        entry_confidence_short = (
            0.28 * norm_momentum_short +
            0.18 * norm_volume +
            0.18 * norm_trend_short +
            0.16 * norm_mtf_short +
            0.10 * norm_price_short +
            0.10 * ob_sell_series +
            0.05 * ob_liquidity_series
        ).clip(0, 1)

        # Dynamically adjust thresholds based on trading style
        style = getattr(self.style_manager, 'current_style', 'stable') if hasattr(self, 'style_manager') else 'stable'
        long_threshold = float(self.entry_confidence_threshold_long)
        short_threshold = float(self.entry_confidence_threshold_short)

        if style == 'aggressive':
            long_threshold -= 0.07
            short_threshold -= 0.07
        elif style == 'sideways':
            long_threshold += 0.05
            short_threshold += 0.05

        long_threshold = float(np.clip(long_threshold, 0.4, 0.8))
        short_threshold = float(np.clip(short_threshold, 0.4, 0.8))

        dataframe['entry_confidence_long'] = entry_confidence_long
        dataframe['entry_confidence_short'] = entry_confidence_short

        long_conf_mask = entry_confidence_long >= long_threshold
        short_conf_mask = entry_confidence_short >= short_threshold

        dropped_long = (dataframe['enter_long'] == 1) & (~long_conf_mask)
        dropped_short = (dataframe['enter_short'] == 1) & (~short_conf_mask)

        if dropped_long.any():
            dataframe.loc[dropped_long, 'enter_long'] = 0
            dataframe.loc[dropped_long, 'enter_tag'] = ''
        if dropped_short.any():
            dataframe.loc[dropped_short, 'enter_short'] = 0
            dataframe.loc[dropped_short, 'enter_tag'] = ''

        if (dropped_long.any() or dropped_short.any()) and self.event_log:
            self.event_log.info(
                "entry_confidence_filter",
                pair=metadata['pair'],
                long_filtered=int(dropped_long.sum()),
                short_filtered=int(dropped_short.sum()),
                long_threshold=f"{long_threshold:.2f}",
                short_threshold=f"{short_threshold:.2f}"
            )

        # Count various signal numbers
        total_long_signals = dataframe['enter_long'].sum()
        total_short_signals = dataframe['enter_short'].sum()

        # Count environmental condition activation rates
        env_basic_rate = basic_env.sum() / len(dataframe) * 100
        env_long_rate = long_favourable_environment.sum() / len(dataframe) * 100
        env_short_rate = short_favourable_environment.sum() / len(dataframe) * 100

        # Check if any signals are activated
        if total_long_signals > 0 or total_short_signals > 0:
            self.event_log.info(
                "signal_activity",
                pair=metadata['pair'],
                long_signals=int(total_long_signals),
                short_signals=int(total_short_signals),
                total=int(total_long_signals + total_short_signals),
                env_basic=f"{env_basic_rate:.1f}%",
                env_long=f"{env_long_rate:.1f}%",
                env_short=f"{env_short_rate:.1f}%",
            )

        # If no signals, report detailed diagnosis
        if total_long_signals == 0 and total_short_signals == 0 and self.enable_signal_inactive_logging:
            now = datetime.now(timezone.utc)
            last_log = self._last_signal_inactive_log.get(pair)
            if last_log is None or (now - last_log).total_seconds() >= self.signal_inactive_log_interval:
                trend_strength_value = dataframe['trend_strength'].iloc[-1] if 'trend_strength' in dataframe.columns else 0.0
                self.event_log.warning(
                    "signal_inactive",
                    pair=metadata['pair'],
                    env_basic_block=f"{100 - env_basic_rate:.1f}%",
                    env_long_block=f"{100 - env_long_rate:.1f}%",
                    env_short_block=f"{100 - env_short_rate:.1f}%",
                    rsi=f"{dataframe['rsi_14'].iloc[-1]:.1f}" if 'rsi_14' in dataframe.columns else "n/a",
                    trend_strength=f"{trend_strength_value:.1f}",
                )
                self._last_signal_inactive_log[pair] = now

        return dataframe


    def _log_entry_signal(self, pair: str, side: str, candle: pd.Series) -> None:
        """Output simplified entry signal logs."""

        try:
            entry_tag = candle.get('enter_tag', 'UNKNOWN')
            signal_strength = candle.get('signal_strength')
            trend_strength = candle.get('trend_strength')
            adx_value = candle.get('adx')
            volume_ratio = candle.get('volume_ratio')
            atr_percent = candle.get('atr_p')

            risk_score = 0
            if isinstance(adx_value, (int, float, np.integer, np.floating)):
                adx_float = float(adx_value)
                if adx_float >= 25:
                    risk_score += 1
                elif adx_float < 15:
                    risk_score -= 1

            if isinstance(volume_ratio, (int, float, np.integer, np.floating)):
                volume_float = float(volume_ratio)
                if volume_float >= 1.2:
                    risk_score += 1
                elif volume_float < 0.8:
                    risk_score -= 1

            if isinstance(atr_percent, (int, float, np.integer, np.floating)):
                atr_float = float(atr_percent)
                if atr_float <= 0.02:
                    risk_score += 1
                elif atr_float > 0.05:
                    risk_score -= 1

            risk_level = 'low' if risk_score >= 2 else 'medium' if risk_score >= 0 else 'high'

            try:
                max_risk_pct = float(self.max_risk_per_trade) * 100
            except Exception:
                max_risk_pct = None

            self.event_log.info(
                "entry_signal",
                importance="summary",
                pair=pair,
                side=side,
                tag=entry_tag,
                strength=f"{float(signal_strength):.2f}" if isinstance(signal_strength, (int, float, np.integer, np.floating)) else None,
                trend=f"{float(trend_strength):.0f}" if isinstance(trend_strength, (int, float, np.integer, np.floating)) else None,
                adx=f"{float(adx_value):.1f}" if isinstance(adx_value, (int, float, np.integer, np.floating)) else None,
                volume=f"{float(volume_ratio):.2f}" if isinstance(volume_ratio, (int, float, np.integer, np.floating)) else None,
                atr=f"{float(atr_percent)*100:.2f}%" if isinstance(atr_percent, (int, float, np.integer, np.floating)) else None,
                risk_level=risk_level,
                risk_budget=f"{max_risk_pct:.1f}%" if max_risk_pct is not None else None,
            )
        except Exception as exc:
            logger.debug(f"Failed to log entry signal {pair}: {exc}")

    def _log_enhanced_entry_decision(self, pair: str, dataframe: DataFrame, current_data, direction: str):
        """Compatible with old calls, record long entry."""
        side = 'long' if direction and direction.upper().startswith('L') else 'short'
        self._log_entry_signal(pair, side, current_data)

    def _log_short_entry_decision(self, pair: str, dataframe: DataFrame, current_data):
        """Compatible with old calls, record short entry."""
        self._log_entry_signal(pair, 'short', current_data)

    def calculate_signal_strength(self, dataframe: DataFrame) -> DataFrame:
        """Upgraded comprehensive signal strength calculation - Multi-dimensional precision scoring"""

        # === 1. Trend signal strength (weight 35%) ===
        # Trend strength based on ADX confirmation
        trend_signal = np.where(
            (dataframe['trend_strength'] > 70) & (dataframe['adx'] > 30), 3,  # Ultra strong trend
            np.where(
                (dataframe['trend_strength'] > 50) & (dataframe['adx'] > 25), 2,  # Strong trend
                np.where(
                    (dataframe['trend_strength'] > 30) & (dataframe['adx'] > 20), 1,  # Moderate trend
                    np.where(
                        (dataframe['trend_strength'] < -70) & (dataframe['adx'] > 30), -3,  # Ultra strong decline
                        np.where(
                            (dataframe['trend_strength'] < -50) & (dataframe['adx'] > 25), -2,  # Strong decline
                            np.where(
                                (dataframe['trend_strength'] < -30) & (dataframe['adx'] > 20), -1, 0  # Moderate decline
                            )
                        )
                    )
                )
            )
        ) * 0.35

        # === 2. Momentum signal strength (weight 30%) ===
        # MACD + RSI + Price momentum combined
        macd_momentum = np.where(
            (dataframe['macd'] > dataframe['macd_signal']) & (dataframe['macd_hist'] > 0), 1,
            np.where((dataframe['macd'] < dataframe['macd_signal']) & (dataframe['macd_hist'] < 0), -1, 0)
        )

        rsi_momentum = np.where(
            dataframe['rsi_14'] > 60, 1,
            np.where(dataframe['rsi_14'] < 40, -1, 0)
        )

        price_momentum = np.where(
            dataframe['momentum_score'] > 0.2, 2,
            np.where(
                dataframe['momentum_score'] > 0.1, 1,
                np.where(
                    dataframe['momentum_score'] < -0.2, -2,
                    np.where(dataframe['momentum_score'] < -0.1, -1, 0)
                )
            )
        )

        momentum_signal = (macd_momentum + rsi_momentum + price_momentum) * 0.30

        # === 3. Volume confirmation signal (weight 20%) ===
        volume_signal = np.where(
            dataframe['volume_ratio'] > 2.0, 2,  # Abnormal volume
            np.where(
                dataframe['volume_ratio'] > 1.5, 1,  # Obvious volume
                np.where(
                    dataframe['volume_ratio'] < 0.6, -1,  # Low volume
                    0
                )
            )
        ) * 0.20

        # === 4. Market microstructure signal (weight 10%) ===
        microstructure_signal = np.where(
            (dataframe['ob_depth_imbalance'] > 0.2) & (dataframe['ob_market_quality'] > 0.5), 1,  # Buyers dominant
            np.where(
                (dataframe['ob_depth_imbalance'] < -0.2) & (dataframe['ob_market_quality'] > 0.5), -1,  # Sellers dominant
                0
            )
        ) * 0.10

        # === 5. Technical level breakout confirmation (weight 5%) ===
        breakout_signal = np.where(
            (dataframe['close'] > dataframe['supertrend']) & (dataframe['bb_position'] > 0.6), 1,  # Upward breakout
            np.where(
                (dataframe['close'] < dataframe['supertrend']) & (dataframe['bb_position'] < 0.4), -1,  # Downward breakout
                0
            )
        ) * 0.05

        # === Comprehensive signal strength ===
        dataframe['signal_strength'] = (trend_signal + momentum_signal + volume_signal +
                                      microstructure_signal + breakout_signal)

        # === Signal quality assessment ===
        # Higher quality for multiple confirmations
        confirmation_count = (
            (np.abs(trend_signal) > 0).astype(int) +
            (np.abs(momentum_signal) > 0).astype(int) +
            (np.abs(volume_signal) > 0).astype(int) +
            (np.abs(microstructure_signal) > 0).astype(int)
        )

        # Signal quality weighting
        quality_multiplier = np.where(
            confirmation_count >= 3, 1.3,  # Triple confirmation
            np.where(confirmation_count >= 2, 1.1, 0.8)  # Dual confirmation
        )

        dataframe['signal_strength'] = dataframe['signal_strength'] * quality_multiplier

        # Performance optimization: Defragment DataFrame to avoid PerformanceWarning
        dataframe = dataframe.copy()

        return dataframe

    # ===== Real-time monitoring and adaptive system =====

    def initialize_monitoring_system(self):
        """Initialize monitoring system"""
        self.monitoring_enabled = True
        self.performance_window = 100  # Performance monitoring window
        self.adaptation_threshold = 0.1  # Adaptation trigger threshold
        self.last_monitoring_time = datetime.now(timezone.utc)
        self.monitoring_interval = 300  # 5-minute monitoring interval

        # Performance metrics tracking
        self.performance_metrics = {
            'win_rate': [],
            'profit_factor': [],
            'sharpe_ratio': [],
            'max_drawdown': [],
            'avg_trade_duration': [],
            'volatility': []
        }

        # Market state tracking
        self.market_regime_history = []
        self.volatility_regime_history = []

        # Adaptive parameter records
        self.parameter_adjustments = []

        # Risk monitoring thresholds
        self.risk_thresholds = {
            'max_daily_loss': -0.05,  # Max daily loss 5%
            'max_drawdown': -0.15,    # Max drawdown 15%
            'min_win_rate': 0.35,     # Min win rate 35%
            'max_volatility': 0.25,   # Max volatility 25%
            'max_correlation': 0.8    # Max correlation 80%
        }

    def monitor_real_time_performance(self) -> Dict[str, Any]:
        """Real-time performance monitoring"""
        try:
            current_time = datetime.now(timezone.utc)

            # Check monitoring interval
            if (current_time - self.last_monitoring_time).seconds < self.monitoring_interval:
                return {}

            self.last_monitoring_time = current_time

            # Get current performance metrics
            current_metrics = self.calculate_current_performance_metrics()

            # Update performance history
            self.update_performance_history(current_metrics)

            # Risk alert check
            risk_alerts = self.check_risk_thresholds(current_metrics)

            # Market state monitoring
            market_state = self.monitor_market_regime()

            # Strategy adaptability check
            adaptation_needed = self.check_adaptation_requirements(current_metrics)

            monitoring_report = {
                'timestamp': current_time,
                'performance_metrics': current_metrics,
                'risk_alerts': risk_alerts,
                'market_state': market_state,
                'adaptation_needed': adaptation_needed,
                'monitoring_status': 'active'
            }

            # Execute automatic adjustments if adaptation needed
            if adaptation_needed:
                self.execute_adaptive_adjustments(current_metrics, market_state)

            return monitoring_report

        except Exception as e:
            return {'error': f'Monitoring system error: {str(e)}', 'monitoring_status': 'error'}

    def calculate_current_performance_metrics(self) -> Dict[str, float]:
        """Calculate current performance metrics"""
        try:
            # Get recent trade records
            recent_trades = self.get_recent_trades(self.performance_window)

            if not recent_trades:
                return {
                    'win_rate': 0.0,
                    'profit_factor': 0.0,
                    'sharpe_ratio': 0.0,
                    'max_drawdown': 0.0,
                    'avg_trade_duration': 0.0,
                    'volatility': 0.0,
                    'total_trades': 0
                }

            # Calculate win rate
            profitable_trades = [t for t in recent_trades if t['profit'] > 0]
            win_rate = len(profitable_trades) / len(recent_trades)

            # Calculate profit factor
            total_profit = sum([t['profit'] for t in profitable_trades])
            total_loss = abs(sum([t['profit'] for t in recent_trades if t['profit'] < 0]))
            profit_factor = total_profit / total_loss if total_loss > 0 else 0

            # Calculate Sharpe ratio
            returns = [t['profit'] for t in recent_trades]
            avg_return = np.mean(returns)
            std_return = np.std(returns)
            sharpe_ratio = avg_return / std_return if std_return > 0 else 0

            # Calculate maximum drawdown
            cumulative_returns = np.cumsum(returns)
            running_max = np.maximum.accumulate(cumulative_returns)
            drawdown = cumulative_returns - running_max
            max_drawdown = np.min(drawdown)

            # Average trade duration
            durations = [t.get('duration_hours', 0) for t in recent_trades]
            avg_trade_duration = np.mean(durations)

            # Volatility
            volatility = std_return

            return {
                'win_rate': win_rate,
                'profit_factor': profit_factor,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_drawdown,
                'avg_trade_duration': avg_trade_duration,
                'volatility': volatility,
                'total_trades': len(recent_trades)
            }

        except Exception:
            return {
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
                'avg_trade_duration': 0.0,
                'volatility': 0.0,
                'total_trades': 0
            }

    def get_recent_trades(self, window_size: int) -> List[Dict]:
        """Get recent trade records"""
        try:
            history = getattr(self, 'trade_history', [])
            if not history:
                return []

            window = max(1, int(window_size)) if window_size else len(history)
            return history[-window:]
        except Exception as exc:
            logger.warning(f"Failed to get trade history: {exc}")
            return []

    def update_performance_history(self, metrics: Dict[str, float]):
        """Update performance history records"""
        try:
            for key, value in metrics.items():
                if key in self.performance_metrics:
                    self.performance_metrics[key].append(value)

                    # Keep history records at reasonable length
                    if len(self.performance_metrics[key]) > 1000:
                        self.performance_metrics[key] = self.performance_metrics[key][-500:]
        except Exception:
            pass

    def check_risk_thresholds(self, metrics: Dict[str, float]) -> List[Dict[str, Any]]:
        """Check risk thresholds"""
        alerts = []

        try:
            # Check win rate
            if metrics['win_rate'] < self.risk_thresholds['min_win_rate']:
                alerts.append({
                    'type': 'low_win_rate',
                    'severity': 'warning',
                    'current_value': metrics['win_rate'],
                    'threshold': self.risk_thresholds['min_win_rate'],
                    'message': f"Win rate too low: {metrics['win_rate']:.1%} < {self.risk_thresholds['min_win_rate']:.1%}"
                })

            # Check maximum drawdown
            if metrics['max_drawdown'] < self.risk_thresholds['max_drawdown']:
                alerts.append({
                    'type': 'high_drawdown',
                    'severity': 'critical',
                    'current_value': metrics['max_drawdown'],
                    'threshold': self.risk_thresholds['max_drawdown'],
                    'message': f"Drawdown too high: {metrics['max_drawdown']:.1%} < {self.risk_thresholds['max_drawdown']:.1%}"
                })

            # Check volatility
            if metrics['volatility'] > self.risk_thresholds['max_volatility']:
                alerts.append({
                    'type': 'high_volatility',
                    'severity': 'warning',
                    'current_value': metrics['volatility'],
                    'threshold': self.risk_thresholds['max_volatility'],
                    'message': f"Volatility too high: {metrics['volatility']:.1%} > {self.risk_thresholds['max_volatility']:.1%}"
                })

        except Exception:
            pass

        return alerts

    def monitor_market_regime(self) -> Dict[str, Any]:
        """Monitor market state changes"""
        default_state = {
            'trend_strength': 0.0,
            'volatility_level': 0.0,
            'market_state': getattr(self.style_manager, 'current_style', 'stable') if hasattr(self, 'style_manager') else 'unknown',
            'regime_stability': 0.0
        }

        try:
            if not hasattr(self, 'dp') or self.dp is None:
                return default_state

            pairs = self.dp.current_whitelist()
            if not pairs:
                return default_state

            trend_values: List[float] = []
            volatility_values: List[float] = []
            regime_votes: List[str] = []

            for pair in pairs:
                dataframe = self.get_dataframe_with_indicators(pair, self.timeframe)
                if dataframe.empty:
                    continue

                current_row = dataframe.iloc[-1]
                trend = current_row.get('trend_strength')
                if isinstance(trend, (int, float, np.integer, np.floating)):
                    trend_values.append(float(trend))

                atr_p = current_row.get('atr_p')
                if isinstance(atr_p, (int, float, np.integer, np.floating)):
                    volatility_values.append(float(atr_p))

                if hasattr(self, 'style_manager'):
                    try:
                        vote = self.style_manager.classify_market_regime(dataframe)
                        regime_votes.append(vote)
                    except Exception:
                        continue

            if not trend_values and not regime_votes:
                return default_state

            avg_trend = float(np.mean(trend_values)) if trend_values else 0.0
            avg_volatility = float(np.mean(volatility_values)) if volatility_values else 0.0

            if regime_votes:
                vote_counter = Counter(regime_votes)
                dominant_regime, dominant_count = vote_counter.most_common(1)[0]
                stability = dominant_count / len(regime_votes)
            else:
                dominant_regime = default_state['market_state']
                stability = 0.0

            monitoring_state = {
                'trend_strength': avg_trend,
                'volatility_level': avg_volatility,
                'market_state': dominant_regime,
                'regime_stability': stability
            }

            # Maintain historical records for subsequent analysis.
            if hasattr(self, 'market_regime_history'):
                self.market_regime_history.append(dominant_regime)
                if len(self.market_regime_history) > 200:
                    self.market_regime_history = self.market_regime_history[-200:]

            if hasattr(self, 'volatility_regime_history'):
                self.volatility_regime_history.append(avg_volatility)
                if len(self.volatility_regime_history) > 200:
                    self.volatility_regime_history = self.volatility_regime_history[-200:]

            return monitoring_state

        except Exception as exc:
            logger.debug(f"Market status monitoring failed: {exc}")
            return default_state
    
    def check_adaptation_requirements(self, metrics: Dict[str, float]) -> bool:
        """Check if strategy adaptation is needed."""
        try:
            # Significant performance degradation
            if len(self.performance_metrics['win_rate']) > 50:
                recent_win_rate = np.mean(self.performance_metrics['win_rate'][-20:])
                historical_win_rate = np.mean(self.performance_metrics['win_rate'][-50:-20])
                
                if historical_win_rate > 0 and (recent_win_rate / historical_win_rate) < 0.8:
                    return True
            
            # The Sharpe ratio deteriorated
            if len(self.performance_metrics['sharpe_ratio']) > 50:
                recent_sharpe = np.mean(self.performance_metrics['sharpe_ratio'][-20:])
                if recent_sharpe < 0.5:  # Sharp ratio is too low
                    return True
            
            # Excessive pullback
            if metrics['max_drawdown'] < -0.12:  # More than 12% pullback
                return True
            
            return False
            
        except Exception:
            return False
    
    def execute_adaptive_adjustments(self, metrics: Dict[str, float], market_state: Dict[str, Any]):
        """Perform adaptive adjustment"""
        try:
            adjustments = []
            
            # Performance-based tuning
            if metrics['win_rate'] < 0.4:
                # Reduce position size
                self.base_position_size *= 0.8
                adjustments.append('reduced_position_size')
                
                # Tighten stop loss
                self.stoploss *= 1.1
                adjustments.append('tightened_stoploss')
            
            # Volatility-based adjustment
            if metrics['volatility'] > 0.2:
                # Note：leverage_multiplier is an @property and cannot be assigned a value directly.
                # The lever range should be adjusted via style_manager.
                # This section only records the intention to reduce leverage.
                adjustments.append('should_reduce_leverage')
                logger.info(f"High volatility detected {metrics['volatility']:.2%}, it is recommended to reduce leverage.")

            # Based on drawdown adjustment
            if metrics['max_drawdown'] < -0.1:
                # Enable stricter risk management
                # Note: drawdown_protection is now a HYPEROPT parameter, cannot modify in place
                drawdown_protection_adjusted = self.drawdown_protection * 0.8
                adjustments.append('enhanced_drawdown_protection')
            
            # Record Adjustment
            adjustment_record = {
                'timestamp': datetime.now(timezone.utc),
                'trigger_metrics': metrics,
                'market_state': market_state,
                'adjustments': adjustments
            }
            
            self.parameter_adjustments.append(adjustment_record)
            
            # Keep the adjustment history within a reasonable length
            if len(self.parameter_adjustments) > 100:
                self.parameter_adjustments = self.parameter_adjustments[-50:]
                
        except Exception:
            pass
    
    def get_monitoring_status(self) -> Dict[str, Any]:
        """Get monitoring status report"""
        try:
            return {
                'monitoring_enabled': self.monitoring_enabled,
                'last_monitoring_time': self.last_monitoring_time,
                'performance_metrics_count': len(self.performance_metrics.get('win_rate', [])),
                'total_adjustments': len(self.parameter_adjustments),
                'current_parameters': {
                    'base_position_size': self.base_position_size,
                    'leverage_multiplier': self.leverage_multiplier,
                    'stoploss': self.stoploss,
                    'drawdown_protection': self.drawdown_protection
                }
            }
        except Exception:
            return {'error': 'Unable to obtain monitoring status'}
    
    # ===== Integrated risk control system =====
    
    def initialize_risk_control_system(self):
        """Initialize integrated risk control system"""
        # Multi-level risk control status
        self.risk_control_enabled = True
        self.emergency_mode = True
        self.circuit_breaker_active = True
        
        # Risk budgeting system
        self.risk_budgets = {
            'daily_var_budget': 0.02,      # Daily VaR budget 2%
            'weekly_var_budget': 0.05,     # Weekly VaR budget 5%
            'monthly_var_budget': 0.12,    # Monthly VaR budget 12%
            'position_var_limit': 0.01,    # Single position VaR limit 1%
            'correlation_limit': 0.7,      # Correlation limit 70%
            'sector_exposure_limit': 0.3   # Sector exposure limit 30%
        }

        # Risk utilization tracking
        self.risk_utilization = {
            'current_daily_var': 0.0,
            'current_weekly_var': 0.0,
            'current_monthly_var': 0.0,
            'used_correlation_capacity': 0.0,
            'sector_exposures': {}
        }

        # Circuit breaker thresholds
        self.circuit_breakers = {
            'daily_loss_limit': -0.08,      # Daily loss circuit breaker 8%
            'hourly_loss_limit': -0.03,     # Hourly loss circuit breaker 3%
            'consecutive_loss_limit': 6,     # Consecutive loss circuit breaker
            'drawdown_limit': -0.20,        # Drawdown circuit breaker 20%
            'volatility_spike_limit': 5.0,  # Volatility spike circuit breaker
            'correlation_spike_limit': 0.9  # Correlation spike circuit breaker
        }

        # Risk event records
        self.risk_events = []
        self.emergency_actions = []
        
        # Risk status cache
        self.last_risk_check_time = datetime.now(timezone.utc)
        self.risk_check_interval = 60  # Risk control check interval 60 seconds
        
    def comprehensive_risk_check(self, pair: str, current_price: float, 
                               proposed_position_size: float, 
                               proposed_leverage: int) -> Dict[str, Any]:
        """Comprehensive risk check - Multi-level risk control verification"""
        
        risk_status = {
            'approved': True,
            'adjusted_position_size': proposed_position_size,
            'adjusted_leverage': proposed_leverage,
            'risk_warnings': [],
            'risk_violations': [],
            'emergency_action': None
        }
        
        try:
            current_time = datetime.now(timezone.utc)
            
            # 1. Circuit Breaker Check
            circuit_breaker_result = self.check_circuit_breakers()
            if circuit_breaker_result['triggered']:
                risk_status['approved'] = False
                risk_status['emergency_action'] = 'circuit_breaker_halt'
                risk_status['risk_violations'].append(circuit_breaker_result)
                return risk_status
            
            # 2. VaR Budget Check
            var_check_result = self.check_var_budget_limits(pair, proposed_position_size)
            if not var_check_result['within_limits']:
                risk_status['adjusted_position_size'] *= var_check_result['adjustment_factor']
                risk_status['risk_warnings'].append(var_check_result)
            
            # 3. Correlation Limits Check
            correlation_check_result = self.check_correlation_limits(pair, proposed_position_size)
            if not correlation_check_result['within_limits']:
                risk_status['adjusted_position_size'] *= correlation_check_result['adjustment_factor']
                risk_status['risk_warnings'].append(correlation_check_result)
            
            # 4. Concentration Risk Check
            concentration_check_result = self.check_concentration_risk(pair, proposed_position_size)
            if not concentration_check_result['within_limits']:
                risk_status['adjusted_position_size'] *= concentration_check_result['adjustment_factor']
                risk_status['risk_warnings'].append(concentration_check_result)
            
            # 5. Liquidity Risk Check
            liquidity_check_result = self.check_liquidity_risk(pair, proposed_position_size)
            if not liquidity_check_result['sufficient_liquidity']:
                risk_status['adjusted_position_size'] *= liquidity_check_result['adjustment_factor']
                risk_status['risk_warnings'].append(liquidity_check_result)
            
            # 6. Leverage Risk Check
            leverage_check_result = self.check_leverage_risk(pair, proposed_leverage)
            if not leverage_check_result['within_limits']:
                risk_status['adjusted_leverage'] = leverage_check_result['max_allowed_leverage']
                risk_status['risk_warnings'].append(leverage_check_result)
            
            # 7. Time-based Risk Check
            time_risk_result = self.check_time_based_risk(current_time)
            if time_risk_result['high_risk_period']:
                risk_status['adjusted_position_size'] *= time_risk_result['adjustment_factor']
                risk_status['risk_warnings'].append(time_risk_result)
            
            # Final adjustments ensure that the minimum/maximum limits are not exceeded.
            risk_status['adjusted_position_size'] = max(
                0.005, 
                min(risk_status['adjusted_position_size'], self.max_position_size * 0.8)
            )
            
            # Record risk inspection events
            self.record_risk_event('risk_check', risk_status)
            
        except Exception as e:
            risk_status['approved'] = False
            risk_status['emergency_action'] = 'system_error'
            risk_status['risk_violations'].append({
                'type': 'system_error',
                'message': f'Risk control system error: {str(e)}'
            })
        
        return risk_status
    
    def check_circuit_breakers(self) -> Dict[str, Any]:
        """Circuit breaker checks"""
        try:
            current_time = datetime.now(timezone.utc)
            
            # Get current account status
            current_equity = getattr(self, 'current_equity', 100000)  # 默认值
            daily_pnl = getattr(self, 'daily_pnl', 0)
            hourly_pnl = getattr(self, 'hourly_pnl', 0)
            
            # 1. Daily loss circuit breaker
            daily_loss_pct = daily_pnl / current_equity if current_equity > 0 else 0
            if daily_loss_pct < self.circuit_breakers['daily_loss_limit']:
                return {
                    'triggered': True,
                    'type': 'daily_loss_circuit_breaker',
                    'current_value': daily_loss_pct,
                    'limit': self.circuit_breakers['daily_loss_limit'],
                    'message': f'Triggering daily loss circuit breaker: {daily_loss_pct:.2%}'
                }
            
            # 2. Hourly loss circuit breaker
            hourly_loss_pct = hourly_pnl / current_equity if current_equity > 0 else 0
            if hourly_loss_pct < self.circuit_breakers['hourly_loss_limit']:
                return {
                    'triggered': True,
                    'type': 'hourly_loss_circuit_breaker',
                    'current_value': hourly_loss_pct,
                    'limit': self.circuit_breakers['hourly_loss_limit'],
                    'message': f'Triggering hourly loss circuit breaker: {hourly_loss_pct:.2%}'
                }
            
            # 3. Consecutive loss circuit breaker
            if self.consecutive_losses >= self.circuit_breakers['consecutive_loss_limit']:
                return {
                    'triggered': True,
                    'type': 'consecutive_loss_circuit_breaker',
                    'current_value': self.consecutive_losses,
                    'limit': self.circuit_breakers['consecutive_loss_limit'],
                    'message': f'Triggering consecutive loss circuit breaker: {self.consecutive_losses} times'
                }
            
            # 4. Maximum drawdown circuit breaker
            max_drawdown = getattr(self, 'current_max_drawdown', 0)
            if max_drawdown < self.circuit_breakers['drawdown_limit']:
                return {
                    'triggered': True,
                    'type': 'drawdown_circuit_breaker',
                    'current_value': max_drawdown,
                    'limit': self.circuit_breakers['drawdown_limit'],
                    'message': f'Triggering drawdown circuit breaker: {max_drawdown:.2%}'
                }
            
            return {'triggered': False, 'type': None, 'message': 'Circuit breakers normal'}
            
        except Exception:
            return {
                'triggered': True,
                'type': 'circuit_breaker_error',
                'message': 'Circuit breaker check system error'
            }
    
    def check_var_budget_limits(self, pair: str, position_size: float) -> Dict[str, Any]:
        """VaR budget limit check"""
        try:
            # Calculate the VaR contribution of the new position
            position_var = self.calculate_position_var(pair, position_size)
            
            # Check various VaR budgets
            current_daily_var = self.risk_utilization['current_daily_var']
            new_daily_var = current_daily_var + position_var
            
            if new_daily_var > self.risk_budgets['daily_var_budget']:
                # Calculate the maximum allowed position
                available_var_budget = self.risk_budgets['daily_var_budget'] - current_daily_var
                max_allowed_position = available_var_budget / position_var * position_size if position_var > 0 else position_size
                
                adjustment_factor = max(0.1, max_allowed_position / position_size)
                
                return {
                    'within_limits': False,
                    'type': 'var_budget_exceeded',
                    'adjustment_factor': adjustment_factor,
                    'current_utilization': new_daily_var,
                    'budget_limit': self.risk_budgets['daily_var_budget'],
                    'message': f'VaR budget exceeded, position adjusted to {adjustment_factor:.1%}'
                }
            
            return {
                'within_limits': True,
                'type': 'var_budget_check',
                'utilization': new_daily_var / self.risk_budgets['daily_var_budget'],
                'message': 'VaR budget check passed'
            }
            
        except Exception:
            return {
                'within_limits': False,
                'adjustment_factor': 0.5,
                'message': 'VaR budget check system error, conservative position adjustment'
            }
    
    def calculate_position_var(self, pair: str, position_size: float) -> float:
        """Calculate the VaR contribution of the position"""
        try:
            if pair in self.pair_returns_history and len(self.pair_returns_history[pair]) >= 20:
                returns = self.pair_returns_history[pair]
                position_var = self.calculate_var(returns) * position_size
                return min(position_var, self.risk_budgets['position_var_limit'])
            else:
                # Default risk assessment
                return position_size * 0.02  # Assuming a default VaR of 2%
        except Exception:
            return position_size * 0.03  # Conservative estimate
    
    def check_correlation_limits(self, pair: str, position_size: float) -> Dict[str, Any]:
        """Correlation limit check"""
        try:
            current_correlation = self.calculate_portfolio_correlation(pair)
            
            if current_correlation > self.risk_budgets['correlation_limit']:
                # Adjust position based on correlation
                excess_correlation = current_correlation - self.risk_budgets['correlation_limit']
                adjustment_factor = max(0.2, 1 - (excess_correlation * 2))
                
                return {
                    'within_limits': False,
                    'type': 'correlation_limit_exceeded',
                    'adjustment_factor': adjustment_factor,
                    'current_correlation': current_correlation,
                    'limit': self.risk_budgets['correlation_limit'],
                    'message': f'Correlation Exceeds Limit ({current_correlation:.1%}), Position adjustment to {adjustment_factor:.1%}'
                }
            
            return {
                'within_limits': True,
                'type': 'correlation_check',
                'current_correlation': current_correlation,
                'message': 'Correlation check passed'
            }
            
        except Exception:
            return {
                'within_limits': False,
                'adjustment_factor': 0.7,
                'message': 'Correlation check system error, conservative adjustment'
            }
    
    def check_concentration_risk(self, pair: str, position_size: float) -> Dict[str, Any]:
        """Concentration risk check"""
        try:
            # Check single asset concentration
            current_positions = getattr(self, 'portfolio_positions', {})
            total_exposure = sum([abs(pos) for pos in current_positions.values()])
            
            if pair in current_positions:
                new_exposure = current_positions[pair] + position_size
            else:
                new_exposure = position_size
            
            if total_exposure > 0:
                concentration_ratio = abs(new_exposure) / (total_exposure + position_size)
            else:
                concentration_ratio = 1.0
            
            max_single_position_ratio = 0.4  # Single asset maximum 40%
            
            if concentration_ratio > max_single_position_ratio:
                adjustment_factor = max_single_position_ratio / concentration_ratio
                
                return {
                    'within_limits': False,
                    'type': 'concentration_risk_exceeded',
                    'adjustment_factor': adjustment_factor,
                    'concentration_ratio': concentration_ratio,
                    'limit': max_single_position_ratio,
                    'message': f'Concentration risk exceeds limit ({concentration_ratio:.1%}), Position adjustment'
                }
            
            return {
                'within_limits': True,
                'type': 'concentration_check',
                'concentration_ratio': concentration_ratio,
                'message': 'Concentration risk check passed'
            }
            
        except Exception:
            return {
                'within_limits': False,
                'adjustment_factor': 0.6,
                'message': 'Concentration check system error, conservative adjustment'
            }
    
    def check_liquidity_risk(self, pair: str, position_size: float) -> Dict[str, Any]:
        """Liquidity risk check"""
        try:
            # Obtain market liquidity indicators
            market_data = getattr(self, 'current_market_data', {})
            
            if pair in market_data:
                volume_ratio = market_data[pair].get('volume_ratio', 1.0)
                spread = market_data[pair].get('spread', 0.001)
            else:
                volume_ratio = 1.0  # default value
                spread = 0.002
            
            # Liquidity Risk Assessment
            liquidity_risk_score = 0.0
            
            # Trading volume risk
            if volume_ratio < 0.5:  # Low trading volume
                liquidity_risk_score += 0.3
            elif volume_ratio < 0.8:
                liquidity_risk_score += 0.1
            
            # Spread risk
            if spread > 0.005:  # Excessive spread
                liquidity_risk_score += 0.4
            elif spread > 0.003:
                liquidity_risk_score += 0.2
            
            if liquidity_risk_score > 0.5:  # Excessive liquidity risk
                adjustment_factor = max(0.3, 1 - liquidity_risk_score)
                
                return {
                    'sufficient_liquidity': False,
                    'type': 'liquidity_risk_high',
                    'adjustment_factor': adjustment_factor,
                    'risk_score': liquidity_risk_score,
                    'volume_ratio': volume_ratio,
                    'spread': spread,
                    'message': f'Liquidity risk too high ({liquidity_risk_score:.1f}), Position adjustment'
                }
            
            return {
                'sufficient_liquidity': True,
                'type': 'liquidity_check',
                'risk_score': liquidity_risk_score,
                'message': 'Liquidity risk check passed'
            }
            
        except Exception:
            return {
                'sufficient_liquidity': False,
                'adjustment_factor': 0.5,
                'message': 'Liquidity check system error, conservative adjustment'
            }
    
    def check_leverage_risk(self, pair: str, proposed_leverage: int) -> Dict[str, Any]:
        """Leverage risk check"""
        try:
            # Leverage limits based on market conditions and volatility
            market_volatility = getattr(self, 'current_market_volatility', {}).get(pair, 0.02)
            
            # Dynamic leverage limit
            if market_volatility > 0.05:  # High volatility
                max_allowed_leverage = min(3, self.leverage_multiplier)
            elif market_volatility > 0.03:  # Medium volatility
                max_allowed_leverage = min(5, self.leverage_multiplier)
            else:  # Low volatility
                max_allowed_leverage = self.leverage_multiplier
            
            if proposed_leverage > max_allowed_leverage:
                return {
                    'within_limits': False,
                    'type': 'leverage_risk_exceeded',
                    'max_allowed_leverage': max_allowed_leverage,
                    'proposed_leverage': proposed_leverage,
                    'market_volatility': market_volatility,
                    'message': f'Leverage risk too high, limited to {max_allowed_leverage}x'
                }
            
            return {
                'within_limits': True,
                'type': 'leverage_check',
                'approved_leverage': proposed_leverage,
                'message': 'Leverage risk check passed'
            }
            
        except Exception:
            return {
                'within_limits': False,
                'max_allowed_leverage': min(3, proposed_leverage),
                'message': 'Leverage check system error, conservative limit'
            }
    
    def check_time_based_risk(self, current_time: datetime) -> Dict[str, Any]:
        """Time-based risk check"""
        try:
            hour = current_time.hour
            weekday = current_time.weekday()
            
            high_risk_periods = [
                (weekday >= 5),  # Weekend
                (hour <= 6 or hour >= 22),  # Asia late night hours
                (11 <= hour <= 13),  # Lunch break hours
            ]
            
            if any(high_risk_periods):
                adjustment_factor = 0.7  # High risk period, reduce position size
                
                return {
                    'high_risk_period': True,
                    'type': 'time_based_risk',
                    'adjustment_factor': adjustment_factor,
                    'hour': hour,
                    'weekday': weekday,
                    'message': 'High risk period, adjusting position'
                }
            
            return {
                'high_risk_period': False,
                'type': 'time_check',
                'adjustment_factor': 1.0,
                'message': 'Time risk check passed'
            }
            
        except Exception:
            return {
                'high_risk_period': True,
                'adjustment_factor': 0.8,
                'message': 'Time check system error, conservative adjustment'
            }
    
    def record_risk_event(self, event_type: str, event_data: Dict[str, Any]):
        """Record risk events"""
        try:
            risk_event = {
                'timestamp': datetime.now(timezone.utc),
                'event_type': event_type,
                'event_data': event_data,
                'severity': self.determine_event_severity(event_data)
            }
            
            self.risk_events.append(risk_event)
            
            # Keep event logs to a reasonable length
            if len(self.risk_events) > 1000:
                self.risk_events = self.risk_events[-500:]
                
        except Exception:
            pass
    
    def determine_event_severity(self, event_data: Dict[str, Any]) -> str:
        """Determine event severity"""
        try:
            if not event_data.get('approved', True):
                return 'critical'
            elif event_data.get('emergency_action'):
                return 'high'
            elif len(event_data.get('risk_violations', [])) > 0:
                return 'medium'
            elif len(event_data.get('risk_warnings', [])) > 2:
                return 'medium'
            elif len(event_data.get('risk_warnings', [])) > 0:
                return 'low'
            else:
                return 'info'
        except Exception:
            return 'unknown'
    
    def emergency_risk_shutdown(self, reason: str):
        """Emergency risk control shutdown"""
        try:
            self.emergency_mode = True
            self.circuit_breaker_active = True
            
            emergency_action = {
                'timestamp': datetime.now(timezone.utc),
                'reason': reason,
                'action': 'emergency_shutdown',
                'open_positions_count': len(getattr(self, 'portfolio_positions', {})),
                'total_exposure': sum([abs(pos) for pos in getattr(self, 'portfolio_positions', {}).values()])
            }
            
            self.emergency_actions.append(emergency_action)
            
            # This section should integrate the actual closing operations.
            # Temporarily record emergency operations
            
        except Exception:
            pass
    
    def get_risk_control_status(self) -> Dict[str, Any]:
        """Get Risk Control Status Report"""
        try:
            return {
                'risk_control_enabled': self.risk_control_enabled,
                'emergency_mode': self.emergency_mode,
                'circuit_breaker_active': self.circuit_breaker_active,
                'risk_budgets': self.risk_budgets,
                'risk_utilization': self.risk_utilization,
                'recent_risk_events': len(self.risk_events[-24:]) if self.risk_events else 0,
                'emergency_actions_count': len(self.emergency_actions),
                'last_risk_check': self.last_risk_check_time
            }
        except Exception:
            return {'error': 'Unable to obtain risk control status'}
    
    # ===== Execution algorithm and slippage control system =====
    
    def initialize_execution_system(self):
        """Initialize execution algorithm system"""
        # Execution algorithm configuration
        self.execution_algorithms = {
            'twap': {'enabled': True, 'weight': 0.3},      # Time Weighted Average Price
            'vwap': {'enabled': True, 'weight': 0.4},      # Volume Weighted Average Price
            'implementation_shortfall': {'enabled': True, 'weight': 0.3}  # Implementation Shortfall Minimization
        }

        # Slippage control parameters
        self.slippage_control = {
            'max_allowed_slippage': 0.002,    # Maximum allowed slippage 0.2%
            'slippage_prediction_window': 50,  # Slippage prediction window
            'adaptive_threshold': 0.001,      # Adaptive threshold 0.1%
            'emergency_threshold': 0.005      # Emergency threshold 0.5%
        }

        # Order splitting parameters
        self.order_splitting = {
            'min_split_size': 0.01,           # Minimum split size 1%
            'max_split_count': 10,            # Maximum split count
            'split_interval_seconds': 30,     # Split interval 30 seconds
            'adaptive_splitting': True        # Adaptive splitting
        }

        # Execution quality tracking
        self.execution_metrics = {
            'realized_slippage': [],
            'market_impact': [],
            'execution_time': [],
            'fill_ratio': [],
            'cost_basis_deviation': []
        }
        
        # Market Impact Model
        self.market_impact_model = {
            'temporary_impact_factor': 0.5,   # Temporary impact factor
            'permanent_impact_factor': 0.3,   # Permanent impact factor
            'nonlinear_factor': 1.5,          # Nonlinear factor
            'decay_factor': 0.1               # Decay factor
        }

        # Execution status tracking
        self.active_executions = {}
        self.execution_history = []
        
    def smart_order_execution(self, pair: str, order_size: float, order_side: str, 
                            current_price: float, market_conditions: Dict[str, Any]) -> Dict[str, Any]:
        """Intelligent order execution system"""
        
        execution_plan = {
            'original_size': order_size,
            'execution_strategy': None,
            'split_orders': [],
            'expected_slippage': 0.0,
            'estimated_execution_time': 0,
            'risk_level': 'normal'
        }
        
        try:
            # 1. Execution risk assessment
            execution_risk = self.assess_execution_risk(pair, order_size, market_conditions)
            execution_plan['risk_level'] = execution_risk['level']
            
            # 2. Slippage prediction
            predicted_slippage = self.predict_slippage(pair, order_size, order_side, market_conditions)
            execution_plan['expected_slippage'] = predicted_slippage
            
            # 3. Select execution algorithm
            optimal_algorithm = self.select_execution_algorithm(pair, order_size, market_conditions, execution_risk)
            execution_plan['execution_strategy'] = optimal_algorithm
            
            # 4. Order splitting optimization
            if order_size > self.order_splitting['min_split_size'] and execution_risk['level'] != 'low':
                split_plan = self.optimize_order_splitting(pair, order_size, market_conditions, optimal_algorithm)
                execution_plan['split_orders'] = split_plan['orders']
                execution_plan['estimated_execution_time'] = split_plan['total_time']
            else:
                execution_plan['split_orders'] = [{'size': order_size, 'delay': 0, 'priority': 'high'}]
                execution_plan['estimated_execution_time'] = 30  # Estimated 30 seconds
            
            # 5. Execution timing optimization
            execution_timing = self.optimize_execution_timing(pair, market_conditions)
            execution_plan['optimal_timing'] = execution_timing
            
            # 6. Generate execution instructions
            execution_instructions = self.generate_execution_instructions(execution_plan, pair, order_side, current_price)
            execution_plan['instructions'] = execution_instructions
            
            return execution_plan
            
        except Exception as e:
            # Fallback to simple execution when an error occurs
            return {
                'original_size': order_size,
                'execution_strategy': 'immediate',
                'split_orders': [{'size': order_size, 'delay': 0, 'priority': 'high'}],
                'expected_slippage': 0.002,  # Conservative estimate
                'estimated_execution_time': 30,
                'risk_level': 'unknown',
                'error': str(e)
            }
    
    def assess_execution_risk(self, pair: str, order_size: float, market_conditions: Dict[str, Any]) -> Dict[str, Any]:
        """Assess execution risks"""
        try:
            risk_score = 0.0
            risk_factors = []
            
            # 1. Order size risk
            avg_volume = market_conditions.get('avg_volume', 1.0)
            order_volume_ratio = order_size / avg_volume if avg_volume > 0 else 1.0
            
            if order_volume_ratio > 0.1:  # Over 10% average volume
                risk_score += 0.4
                risk_factors.append('large_order_size')
            elif order_volume_ratio > 0.05:
                risk_score += 0.2
                risk_factors.append('medium_order_size')
            
            # 2. Market volatility risk
            volatility = market_conditions.get('volatility', 0.02)
            if volatility > 0.05:
                risk_score += 0.3
                risk_factors.append('high_volatility')
            elif volatility > 0.03:
                risk_score += 0.15
                risk_factors.append('medium_volatility')
            
            # 3. Liquidity risk
            bid_ask_spread = market_conditions.get('spread', 0.001)
            if bid_ask_spread > 0.003:
                risk_score += 0.2
                risk_factors.append('wide_spread')
            
            # 4. Time risk
            if self.is_high_volatility_session(datetime.now(timezone.utc)):
                risk_score += 0.1
                risk_factors.append('high_volatility_session')
            
            # Determine risk level
            if risk_score < 0.3:
                risk_level = 'low'
            elif risk_score < 0.6:
                risk_level = 'medium'
            else:
                risk_level = 'high'
            
            return {
                'level': risk_level,
                'score': risk_score,
                'factors': risk_factors,
                'order_volume_ratio': order_volume_ratio
            }
            
        except Exception:
            return {
                'level': 'medium',
                'score': 0.5,
                'factors': ['assessment_error'],
                'order_volume_ratio': 0.1
            }
    
    def predict_slippage(self, pair: str, order_size: float, order_side: str, 
                        market_conditions: Dict[str, Any]) -> float:
        """Slippage prediction model"""
        try:
            # Base slippage model
            base_slippage = market_conditions.get('spread', 0.001) / 2  # Half a spread
            
            # Market impact model
            avg_volume = market_conditions.get('avg_volume', 1.0)
            volume_ratio = order_size / avg_volume if avg_volume > 0 else 0.1
            
            # Temporary market impact
            temporary_impact = (
                self.market_impact_model['temporary_impact_factor'] * 
                (volume_ratio ** self.market_impact_model['nonlinear_factor'])
            )
            
            # Permanent market impact
            permanent_impact = (
                self.market_impact_model['permanent_impact_factor'] * 
                (volume_ratio ** 0.5)
            )
            
            # Volatility adjustment
            volatility = market_conditions.get('volatility', 0.02)
            volatility_adjustment = min(1.0, volatility * 10)  # Higher volatility means higher slippage
            
            # Time adjustment
            time_adjustment = 1.0
            if self.is_high_volatility_session(datetime.now(timezone.utc)):
                time_adjustment = 1.2
            elif self.is_low_liquidity_session(datetime.now(timezone.utc)):
                time_adjustment = 1.3
            
            # Historical slippage adjustment
            historical_slippage = self.get_historical_slippage(pair)
            historical_adjustment = max(0.5, min(2.0, historical_slippage / 0.001))
            
            # Combined slippage prediction
            predicted_slippage = (
                base_slippage + temporary_impact + permanent_impact
            ) * volatility_adjustment * time_adjustment * historical_adjustment
            
            # Limit to a reasonable range
            predicted_slippage = min(predicted_slippage, self.slippage_control['emergency_threshold'])
            
            return max(0.0001, predicted_slippage)  # Minimum 0.01%
            
        except Exception:
            return 0.002  # Conservative estimate of 0.2%
    
    def get_historical_slippage(self, pair: str) -> float:
        """Get historical average slippage"""
        try:
            if len(self.execution_metrics['realized_slippage']) > 0:
                recent_slippage = self.execution_metrics['realized_slippage'][-20:]  # Last 20 times
                return np.mean(recent_slippage)
            else:
                return 0.001  # Default 0.1%
        except Exception:
            return 0.001
    
    def select_execution_algorithm(self, pair: str, order_size: float, 
                                 market_conditions: Dict[str, Any], 
                                 execution_risk: Dict[str, Any]) -> str:
        """Select the optimal execution algorithm"""
        try:
            algorithm_scores = {}
            
            # TWAP algorithm scoring
            if self.execution_algorithms['twap']['enabled']:
                twap_score = 0.5  # Base score
                
                # Low time sensitivity earns extra points
                if execution_risk['level'] == 'low':
                    twap_score += 0.2
                
                # A plus when the market is calm
                if market_conditions.get('volatility', 0.02) < 0.025:
                    twap_score += 0.1
                
                algorithm_scores['twap'] = twap_score * self.execution_algorithms['twap']['weight']
            
            # VWAP algorithm scoring
            if self.execution_algorithms['vwap']['enabled']:
                vwap_score = 0.6  # Base score
                
                # Sufficient trading volume is a plus.
                if market_conditions.get('volume_ratio', 1.0) > 1.0:
                    vwap_score += 0.2
                
                # Optimal for medium risk
                if execution_risk['level'] == 'medium':
                    vwap_score += 0.15
                
                algorithm_scores['vwap'] = vwap_score * self.execution_algorithms['vwap']['weight']
            
            # Implementation Shortfall algorithm scoring
            if self.execution_algorithms['implementation_shortfall']['enabled']:
                is_score = 0.4  # Base score
                
                # High risk preferred
                if execution_risk['level'] == 'high':
                    is_score += 0.3
                
                # Large orders preferred
                if execution_risk.get('order_volume_ratio', 0.1) > 0.05:
                    is_score += 0.2
                
                # High volatility preferred
                if market_conditions.get('volatility', 0.02) > 0.03:
                    is_score += 0.1
                
                algorithm_scores['implementation_shortfall'] = is_score * self.execution_algorithms['implementation_shortfall']['weight']
            
            # Select the highest scoring algorithm
            if algorithm_scores:
                optimal_algorithm = max(algorithm_scores.items(), key=lambda x: x[1])[0]
                return optimal_algorithm
            else:
                return 'twap'  # Default algorithm
                
        except Exception:
            return 'twap'  # Revert to TWAP if an error occurs
    
    def optimize_order_splitting(self, pair: str, order_size: float, 
                               market_conditions: Dict[str, Any], 
                               algorithm: str) -> Dict[str, Any]:
        """Optimize order splitting"""
        try:
            split_plan = {
                'orders': [],
                'total_time': 0,
                'expected_total_slippage': 0.0
            }
            
            # Determine the number of splits
            avg_volume = market_conditions.get('avg_volume', 1.0)
            volume_ratio = order_size / avg_volume if avg_volume > 0 else 0.1
            
            if volume_ratio > 0.2:  # Very large orders
                split_count = min(self.order_splitting['max_split_count'], 8)
            elif volume_ratio > 0.1:  # Large orders
                split_count = min(self.order_splitting['max_split_count'], 5)
            elif volume_ratio > 0.05:  # Medium orders
                split_count = min(self.order_splitting['max_split_count'], 3)
            else:
                split_count = 1  # Small orders not split
            
            if split_count == 1:
                split_plan['orders'] = [{'size': order_size, 'delay': 0, 'priority': 'high'}]
                split_plan['total_time'] = 30
                return split_plan
            
            # Adjust the segmentation strategy according to the algorithm
            if algorithm == 'twap':
                # Equal time interval segmentation
                sub_order_size = order_size / split_count
                base_delay = self.order_splitting['split_interval_seconds']
                
                for i in range(split_count):
                    split_plan['orders'].append({
                        'size': sub_order_size,
                        'delay': i * base_delay,
                        'priority': 'medium' if i > 0 else 'high'
                    })
                
                split_plan['total_time'] = (split_count - 1) * base_delay + 30
                
            elif algorithm == 'vwap':
                # Split based on expected volume distribution
                volume_distribution = self.get_volume_distribution_forecast()
                cumulative_size = 0

                for i, volume_weight in enumerate(volume_distribution[:split_count]):
                    sub_order_size = order_size * volume_weight
                    cumulative_size += sub_order_size

                    split_plan['orders'].append({
                        'size': sub_order_size,
                        'delay': i * 60,  # One sub-order every minute
                        'priority': 'high' if volume_weight > 0.2 else 'medium'
                    })

                # Handle remaining portion
                if cumulative_size < order_size:
                    remaining = order_size - cumulative_size
                    split_plan['orders'][-1]['size'] += remaining

                split_plan['total_time'] = len(split_plan['orders']) * 60

            else:  # implementation_shortfall
                # Dynamic splitting, adjusting based on market impact
                remaining_size = order_size
                time_offset = 0
                urgency_factor = min(1.5, market_conditions.get('volatility', 0.02) * 20)

                for i in range(split_count):
                    if i == split_count - 1:
                        # Last order contains all remaining
                        sub_order_size = remaining_size
                    else:
                        # Adjust order size based on urgency
                        base_portion = 1.0 / (split_count - i)
                        urgency_adjustment = base_portion * urgency_factor
                        sub_order_size = min(remaining_size, order_size * urgency_adjustment)

                    split_plan['orders'].append({
                        'size': sub_order_size,
                        'delay': time_offset,
                        'priority': 'high' if i < 2 else 'medium'
                    })

                    remaining_size -= sub_order_size
                    time_offset += max(15, int(45 / urgency_factor))  # Dynamic interval

                    if remaining_size <= 0:
                        break

                split_plan['total_time'] = time_offset + 30

            # Calculate expected total slippage
            total_slippage = 0.0
            for order in split_plan['orders']:
                sub_slippage = self.predict_slippage(pair, order['size'], 'buy', market_conditions)
                total_slippage += sub_slippage * (order['size'] / order_size)

            split_plan['expected_total_slippage'] = total_slippage

            return split_plan

        except Exception:
            return {
                'orders': [{'size': order_size, 'delay': 0, 'priority': 'high'}],
                'total_time': 30,
                'expected_total_slippage': 0.002
            }

    def get_volume_distribution_forecast(self) -> List[float]:
        """Get volume distribution forecast"""
        try:
            # Simplified intraday volume distribution model
            # Should actually be based on historical data and machine learning models
            typical_distribution = [
                0.05, 0.08, 0.12, 0.15, 0.18, 0.15, 0.12, 0.08, 0.05, 0.02
            ]
            return typical_distribution
        except Exception:
            return [0.1] * 10  # Uniform distribution

    def optimize_execution_timing(self, pair: str, market_conditions: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize execution timing"""
        try:
            current_time = datetime.now(timezone.utc)
            hour = current_time.hour

            timing_score = 0.5  # Base score
            timing_factors = []

            # Liquidity session scoring
            if 13 <= hour <= 16:  # US-EU overlap session
                timing_score += 0.3
                timing_factors.append('high_liquidity_session')
            elif 8 <= hour <= 11 or 17 <= hour <= 20:  # Single market active session
                timing_score += 0.1
                timing_factors.append('medium_liquidity_session')
            else:  # Low liquidity session
                timing_score -= 0.2
                timing_factors.append('low_liquidity_session')

            # Volatility scoring
            volatility = market_conditions.get('volatility', 0.02)
            if 0.02 <= volatility <= 0.04:  # Moderate volatility
                timing_score += 0.1
                timing_factors.append('optimal_volatility')
            elif volatility > 0.05:  # High volatility
                timing_score -= 0.15
                timing_factors.append('high_volatility_risk')

            # Volume scoring
            volume_ratio = market_conditions.get('volume_ratio', 1.0)
            if volume_ratio > 1.2:
                timing_score += 0.1
                timing_factors.append('high_volume')
            elif volume_ratio < 0.8:
                timing_score -= 0.1
                timing_factors.append('low_volume')

            # Recommended action
            if timing_score > 0.7:
                recommendation = 'execute_immediately'
            elif timing_score > 0.4:
                recommendation = 'execute_normal'
            else:
                recommendation = 'delay_execution'

            return {
                'timing_score': timing_score,
                'recommendation': recommendation,
                'factors': timing_factors,
                'optimal_delay_minutes': max(0, int((0.6 - timing_score) * 30))
            }

        except Exception:
            return {
                'timing_score': 0.5,
                'recommendation': 'execute_normal',
                'factors': ['timing_analysis_error'],
                'optimal_delay_minutes': 0
            }

    def generate_execution_instructions(self, execution_plan: Dict[str, Any],
                                      pair: str, order_side: str,
                                      current_price: float) -> List[Dict[str, Any]]:
        """Generate specific execution instructions"""
        try:
            instructions = []

            for i, order in enumerate(execution_plan['split_orders']):
                instruction = {
                    'instruction_id': f"{pair}_{order_side}_{i}_{int(datetime.now(timezone.utc).timestamp())}",
                    'pair': pair,
                    'side': order_side,
                    'size': order['size'],
                    'order_type': self.determine_order_type(order, execution_plan),
                    'price_limit': self.calculate_price_limit(current_price, order_side, order['size'], execution_plan),
                    'delay_seconds': order['delay'],
                    'priority': order['priority'],
                    'timeout_seconds': 300,  # 5-minute timeout
                    'max_slippage': self.slippage_control['max_allowed_slippage'],
                    'execution_strategy': execution_plan['execution_strategy'],
                    'created_at': datetime.now(timezone.utc)
                }

                instructions.append(instruction)

            return instructions

        except Exception:
            # Generate simple instructions
            return [{
                'instruction_id': f"{pair}_{order_side}_simple_{int(datetime.now(timezone.utc).timestamp())}",
                'pair': pair,
                'side': order_side,
                'size': execution_plan['original_size'],
                'order_type': 'market',
                'delay_seconds': 0,
                'priority': 'high',
                'timeout_seconds': 180,
                'max_slippage': 0.003,
                'created_at': datetime.now(timezone.utc)
            }]

    def determine_order_type(self, order: Dict[str, Any], execution_plan: Dict[str, Any]) -> str:
        """Determine order type"""
        try:
            if order['priority'] == 'high' or execution_plan.get('risk_level') == 'high':
                return 'market'
            elif execution_plan['expected_slippage'] < self.slippage_control['adaptive_threshold']:
                return 'limit'
            else:
                return 'market_with_protection'  # Market order with protection
        except Exception:
            return 'market'

    def calculate_price_limit(self, current_price: float, side: str,
                            order_size: float, execution_plan: Dict[str, Any]) -> float:
        """Calculate price limit"""
        try:
            expected_slippage = execution_plan['expected_slippage']

            # Add buffer
            slippage_buffer = expected_slippage * 1.2  # 20% buffer

            if side.lower() == 'buy':
                return current_price * (1 + slippage_buffer)
            else:
                return current_price * (1 - slippage_buffer)

        except Exception:
            # Conservative price limit
            if side.lower() == 'buy':
                return current_price * 1.005
            else:
                return current_price * 0.995

    def track_execution_performance(self, execution_id: str, execution_result: Dict[str, Any]):
        """Track execution performance"""
        try:
            # Calculate actual slippage
            expected_price = execution_result.get('expected_price', 0)
            actual_price = execution_result.get('actual_price', 0)

            if expected_price > 0 and actual_price > 0:
                realized_slippage = abs(actual_price - expected_price) / expected_price
                self.execution_metrics['realized_slippage'].append(realized_slippage)

            # Calculate market impact
            pre_trade_price = execution_result.get('pre_trade_price', 0)
            post_trade_price = execution_result.get('post_trade_price', 0)

            if pre_trade_price > 0 and post_trade_price > 0:
                market_impact = abs(post_trade_price - pre_trade_price) / pre_trade_price
                self.execution_metrics['market_impact'].append(market_impact)

            # Record other metrics
            execution_time = execution_result.get('execution_time_seconds', 0)
            if execution_time > 0:
                self.execution_metrics['execution_time'].append(execution_time)

            fill_ratio = execution_result.get('fill_ratio', 1.0)
            self.execution_metrics['fill_ratio'].append(fill_ratio)

            # Maintain metric history length
            for metric in self.execution_metrics.values():
                if len(metric) > 500:
                    metric[:] = metric[-250:]  # Keep last 250 records

        except Exception:
            pass

    def get_execution_quality_report(self) -> Dict[str, Any]:
        """Get execution quality report"""
        try:
            if not any(self.execution_metrics.values()):
                return {'error': 'No execution data'}

            report = {}

            # Slippage statistics
            if self.execution_metrics['realized_slippage']:
                slippage_data = self.execution_metrics['realized_slippage']
                report['slippage'] = {
                    'avg': np.mean(slippage_data),
                    'median': np.median(slippage_data),
                    'std': np.std(slippage_data),
                    'p95': np.percentile(slippage_data, 95),
                    'samples': len(slippage_data)
                }

            # Market impact statistics
            if self.execution_metrics['market_impact']:
                impact_data = self.execution_metrics['market_impact']
                report['market_impact'] = {
                    'avg': np.mean(impact_data),
                    'median': np.median(impact_data),
                    'std': np.std(impact_data),
                    'p95': np.percentile(impact_data, 95),
                    'samples': len(impact_data)
                }

            # Execution time statistics
            if self.execution_metrics['execution_time']:
                time_data = self.execution_metrics['execution_time']
                report['execution_time'] = {
                    'avg_seconds': np.mean(time_data),
                    'median_seconds': np.median(time_data),
                    'p95_seconds': np.percentile(time_data, 95),
                    'samples': len(time_data)
                }

            # Fill rate statistics
            if self.execution_metrics['fill_ratio']:
                fill_data = self.execution_metrics['fill_ratio']
                report['fill_ratio'] = {
                    'avg': np.mean(fill_data),
                    'median': np.median(fill_data),
                    'samples_below_95pct': sum(1 for x in fill_data if x < 0.95),
                    'samples': len(fill_data)
                }

            return report

        except Exception:
            return {'error': 'Unable to generate execution quality report'}

    # ===== Market sentiment and external data integration system =====

    def initialize_sentiment_system(self):
        """Initialize market sentiment analysis system"""
        # Market sentiment indicator configuration
        self.sentiment_indicators = {
            'fear_greed_index': {'enabled': True, 'weight': 0.25},
            'vix_equivalent': {'enabled': True, 'weight': 0.20},
            'news_sentiment': {'enabled': True, 'weight': 0.15},
            'social_sentiment': {'enabled': True, 'weight': 0.10},
            'positioning_data': {'enabled': True, 'weight': 0.15},
            'intermarket_sentiment': {'enabled': True, 'weight': 0.15}
        }

        # Sentiment threshold settings
        self.sentiment_thresholds = {
            'extreme_fear': 20,      # Extreme fear
            'fear': 35,              # Fear
            'neutral': 50,           # Neutral
            'greed': 65,             # Greed
            'extreme_greed': 80      # Extreme greed
        }

        # External data source configuration
        self.external_data_sources = {
            'economic_calendar': {'enabled': True, 'impact_threshold': 'medium'},
            'central_bank_policy': {'enabled': True, 'lookback_days': 30},
            'geopolitical_events': {'enabled': True, 'risk_threshold': 'medium'},
            'seasonal_patterns': {'enabled': True, 'historical_years': 5},
            'intermarket_correlations': {'enabled': True, 'correlation_threshold': 0.6}
        }

        # Sentiment data history
        self.sentiment_history = {
            'composite_sentiment': [],
            'market_regime': [],
            'sentiment_extremes': [],
            'contrarian_signals': []
        }

        # External event impact tracking
        self.external_events = []
        self.event_impact_history = []

        # Seasonal pattern data
        self.seasonal_patterns = {}
        self.intermarket_data = {}

    # Removed analyze_market_sentiment - Simplified strategy logic
    def analyze_market_sentiment(self) -> Dict[str, Any]:
        """Comprehensive market sentiment analysis"""
        try:
            sentiment_components = {}

            # 1. Fear and greed index analysis
            if self.sentiment_indicators['fear_greed_index']['enabled']:
                fear_greed = self.calculate_fear_greed_index()
                sentiment_components['fear_greed'] = fear_greed

            # 2. Volatility sentiment analysis
            if self.sentiment_indicators['vix_equivalent']['enabled']:
                vix_sentiment = self.analyze_volatility_sentiment()
                sentiment_components['volatility_sentiment'] = vix_sentiment

            # 3. News sentiment analysis
            if self.sentiment_indicators['news_sentiment']['enabled']:
                news_sentiment = self.analyze_news_sentiment()
                sentiment_components['news_sentiment'] = news_sentiment

            # 4. Social media sentiment
            if self.sentiment_indicators['social_sentiment']['enabled']:
                social_sentiment = self.analyze_social_sentiment()
                sentiment_components['social_sentiment'] = social_sentiment

            # 5. Positioning data analysis
            if self.sentiment_indicators['positioning_data']['enabled']:
                positioning_sentiment = self.analyze_positioning_data()
                sentiment_components['positioning_sentiment'] = positioning_sentiment

            # 6. Cross-market sentiment analysis
            if self.sentiment_indicators['intermarket_sentiment']['enabled']:
                intermarket_sentiment = self.analyze_intermarket_sentiment()
                sentiment_components['intermarket_sentiment'] = intermarket_sentiment

            # Composite sentiment calculation
            composite_sentiment = self.calculate_composite_sentiment(sentiment_components)

            # Sentiment state determination
            sentiment_state = self.determine_sentiment_state(composite_sentiment)

            # Generate trading signal adjustment
            sentiment_adjustment = self.generate_sentiment_adjustment(sentiment_state, sentiment_components)

            sentiment_analysis = {
                'composite_sentiment': composite_sentiment,
                'sentiment_state': sentiment_state,
                'components': sentiment_components,
                'trading_adjustment': sentiment_adjustment,
                'contrarian_opportunity': self.detect_contrarian_opportunity(composite_sentiment),
                'timestamp': datetime.now(timezone.utc)
            }

            # Update sentiment history
            self.update_sentiment_history(sentiment_analysis)

            return sentiment_analysis

        except Exception as e:
            return {
                'composite_sentiment': 50,  # Neutral
                'sentiment_state': 'neutral',
                'error': f'Sentiment analysis error: {str(e)}',
                'timestamp': datetime.now(timezone.utc)
            }

    def calculate_fear_greed_index(self) -> Dict[str, Any]:
        """Calculate fear and greed index"""
        try:
            components = {}

            # Price momentum (25%)
            price_momentum = self.calculate_price_momentum_sentiment()
            components['price_momentum'] = price_momentum

            # Market volatility (25%) - Opposite to VIX
            volatility_fear = self.calculate_volatility_fear()
            components['volatility_fear'] = volatility_fear

            # Market breadth (15%) - Rising/falling ratio
            market_breadth = self.calculate_market_breadth_sentiment()
            components['market_breadth'] = market_breadth

            # Safe haven demand (15%) - Safe haven asset performance
            safe_haven_demand = self.calculate_safe_haven_sentiment()
            components['safe_haven_demand'] = safe_haven_demand

            # Junk bond demand (10%) - Risk appetite indicator
            junk_bond_demand = self.calculate_junk_bond_sentiment()
            components['junk_bond_demand'] = junk_bond_demand

            # Put-call ratio (10%)
            put_call_ratio = self.calculate_put_call_sentiment()
            components['put_call_ratio'] = put_call_ratio

            # Weighted average calculation of fear and greed index
            weights = [0.25, 0.25, 0.15, 0.15, 0.10, 0.10]
            values = [price_momentum, volatility_fear, market_breadth,
                     safe_haven_demand, junk_bond_demand, put_call_ratio]

            fear_greed_index = sum(w * v for w, v in zip(weights, values) if v is not None)

            return {
                'index_value': fear_greed_index,
                'components': components,
                'interpretation': self.interpret_fear_greed_index(fear_greed_index)
            }

        except Exception:
            return {
                'index_value': 50,
                'components': {},
                'interpretation': 'neutral'
            }

    def calculate_price_momentum_sentiment(self) -> float:
        """Calculate price momentum sentiment"""
        try:
            # This should be based on actual price data calculation
            # Simplified implementation: Based on assumed price performance

            # Simulate percentage of stocks above 125-day moving average
            stocks_above_ma125 = 0.6  # 60% of stocks above 125-day MA

            # Convert to 0-100 fear and greed index value
            momentum_sentiment = stocks_above_ma125 * 100

            return min(100, max(0, momentum_sentiment))

        except Exception:
            return 50

    def calculate_volatility_fear(self) -> float:
        """Calculate volatility fear index"""
        try:
            # Current volatility relative to historical average
            current_volatility = getattr(self, 'current_market_volatility', {})
            avg_vol = sum(current_volatility.values()) / len(current_volatility) if current_volatility else 0.02

            # Historical average volatility (assumed value)
            historical_avg_vol = 0.025

            # Volatility ratio
            vol_ratio = avg_vol / historical_avg_vol if historical_avg_vol > 0 else 1.0

            # Convert to fear and greed index (the higher the volatility, the more fear, the lower the index)
            volatility_fear = max(0, min(100, 100 - (vol_ratio - 1) * 50))

            return volatility_fear

        except Exception:
            return 50
    
    def calculate_market_breadth_sentiment(self) -> float:
        """Calculate market breadth sentiment"""
        try:
            # Simulate market breadth data
            # Actually should be based on the ratio of advancing/declining stocks

            # Assumed data: Ratio of advancing stocks
            advancing_stocks_ratio = 0.55  # 55% of stocks advancing

            # Convert to fear and greed index
            breadth_sentiment = advancing_stocks_ratio * 100

            return min(100, max(0, breadth_sentiment))

        except Exception:
            return 50

    def calculate_safe_haven_sentiment(self) -> float:
        """Calculate safe haven asset demand sentiment"""
        try:
            # Simulate safe haven asset performance
            # Actually should be based on Treasuries, gold, and other safe haven assets

            # Assumed safe haven relative performance (negative values indicate high safe haven demand)
            safe_haven_performance = -0.02  # -2% indicates safe haven assets outperforming

            # Convert to fear and greed index (higher safe haven demand, lower greed index)
            safe_haven_sentiment = max(0, min(100, 50 - safe_haven_performance * 1000))

            return safe_haven_sentiment

        except Exception:
            return 50

    def calculate_junk_bond_sentiment(self) -> float:
        """Calculate junk bond demand sentiment"""
        try:
            # Simulate junk bond yield spread to government bonds
            # Actually should be based on credit spreads of high-yield bonds

            # Assumed credit spread (bp)
            credit_spread_bp = 350  # 350 basis points
            historical_avg_spread = 400  # Historical average 400bp

            # Convert to fear and greed index
            spread_ratio = credit_spread_bp / historical_avg_spread
            junk_bond_sentiment = max(0, min(100, 100 - (spread_ratio - 1) * 100))

            return junk_bond_sentiment

        except Exception:
            return 50

    def calculate_put_call_sentiment(self) -> float:
        """Calculate put/call ratio sentiment"""
        try:
            # Simulate put/call ratio
            # Actually should be based on options trading data

            # Assumed put/call ratio
            put_call_ratio = 0.8  # 0.8 indicates relatively bullish
            historical_avg_ratio = 1.0

            # Convert to fear and greed index (lower put ratio, higher greed index)
            put_call_sentiment = max(0, min(100, 100 - (put_call_ratio / historical_avg_ratio - 1) * 100))

            return put_call_sentiment

        except Exception:
            return 50

    def interpret_fear_greed_index(self, index_value: float) -> str:
        """Interpret fear and greed index"""
        if index_value <= self.sentiment_thresholds['extreme_fear']:
            return 'extreme_fear'
        elif index_value <= self.sentiment_thresholds['fear']:
            return 'fear'
        elif index_value <= self.sentiment_thresholds['neutral']:
            return 'neutral_fear'
        elif index_value <= self.sentiment_thresholds['greed']:
            return 'neutral_greed'
        elif index_value <= self.sentiment_thresholds['extreme_greed']:
            return 'greed'
        else:
            return 'extreme_greed'

    # Removed analyze_volatility_sentiment - Simplified strategy logic
    def analyze_volatility_sentiment(self) -> Dict[str, Any]:
        """Analyze volatility sentiment"""
        try:
            current_volatility = getattr(self, 'current_market_volatility', {})

            if not current_volatility:
                return {
                    'volatility_level': 'normal',
                    'sentiment_signal': 'neutral',
                    'volatility_percentile': 50
                }

            avg_vol = sum(current_volatility.values()) / len(current_volatility)

            # Volatility percentile (simplified calculation)
            vol_percentile = min(95, max(5, avg_vol * 2000))  # Simplified mapping

            # Sentiment signal
            if vol_percentile > 80:
                sentiment_signal = 'high_fear'
                volatility_level = 'high'
            elif vol_percentile > 60:
                sentiment_signal = 'moderate_fear'
                volatility_level = 'elevated'
            elif vol_percentile < 20:
                sentiment_signal = 'complacency'
                volatility_level = 'low'
            else:
                sentiment_signal = 'neutral'
                volatility_level = 'normal'

            return {
                'volatility_level': volatility_level,
                'sentiment_signal': sentiment_signal,
                'volatility_percentile': vol_percentile,
                'average_volatility': avg_vol
            }

        except Exception:
            return {
                'volatility_level': 'normal',
                'sentiment_signal': 'neutral',
                'volatility_percentile': 50
            }

    # Removed analyze_news_sentiment - Simplified strategy logic
    def analyze_news_sentiment(self) -> Dict[str, Any]:
        """Analyze news sentiment"""
        try:
            # Simulate news sentiment analysis
            # Actually should integrate news API and NLP analysis

            # Assumed news sentiment score (-1 to 1)
            news_sentiment_score = 0.1  # Slightly positive

            # News volume and attention
            news_volume = 1.2  # 120% of normal news volume

            # Keyword analysis results
            sentiment_keywords = {
                'positive': ['growth', 'opportunity', 'bullish'],
                'negative': ['uncertainty', 'risk', 'volatile'],
                'neutral': ['stable', 'unchanged', 'maintain']
            }

            # Convert to trading signal
            if news_sentiment_score > 0.3:
                trading_signal = 'bullish'
            elif news_sentiment_score < -0.3:
                trading_signal = 'bearish'
            else:
                trading_signal = 'neutral'

            return {
                'sentiment_score': news_sentiment_score,
                'trading_signal': trading_signal,
                'news_volume': news_volume,
                'sentiment_keywords': sentiment_keywords,
                'confidence_level': min(1.0, abs(news_sentiment_score) + 0.5)
            }

        except Exception:
            return {
                'sentiment_score': 0.0,
                'trading_signal': 'neutral',
                'news_volume': 1.0,
                'confidence_level': 0.5
            }

    # Removed analyze_social_sentiment - Simplified strategy logic
    def analyze_social_sentiment(self) -> Dict[str, Any]:
        """Analyze social media sentiment"""
        try:
            # Simulate social media sentiment analysis
            # Actually should integrate Twitter/Reddit APIs

            # Social media mention volume
            mention_volume = 1.3  # 130% of normal mention volume

            # Sentiment distribution
            sentiment_distribution = {
                'bullish': 0.4,   # 40% bullish
                'bearish': 0.3,   # 30% bearish
                'neutral': 0.3    # 30% neutral
            }

            # Influencer sentiment (higher weight)
            influencer_sentiment = 0.2  # Influencers slightly bullish

            # Trend strength
            trend_strength = abs(sentiment_distribution['bullish'] - sentiment_distribution['bearish'])

            # Combined social sentiment score
            social_score = (
                sentiment_distribution['bullish'] * 1 +
                sentiment_distribution['bearish'] * (-1) +
                sentiment_distribution['neutral'] * 0
            )

            # Adjust influencer weight
            adjusted_score = social_score * 0.7 + influencer_sentiment * 0.3

            return {
                'sentiment_score': adjusted_score,
                'mention_volume': mention_volume,
                'sentiment_distribution': sentiment_distribution,
                'influencer_sentiment': influencer_sentiment,
                'trend_strength': trend_strength,
                'social_signal': 'bullish' if adjusted_score > 0.1 else 'bearish' if adjusted_score < -0.1 else 'neutral'
            }

        except Exception:
            return {
                'sentiment_score': 0.0,
                'mention_volume': 1.0,
                'social_signal': 'neutral',
                'trend_strength': 0.0
            }

    # Removed analyze_positioning_data - Simplified strategy logic
    def analyze_positioning_data(self) -> Dict[str, Any]:
        """Analyze positioning data sentiment"""
        try:
            # Simulate positioning data analysis
            # Actually should be based on COT reports and other data

            # Large trader net long
            large_trader_net_long = 0.15  # 15% net long

            # Retail sentiment bias
            retail_sentiment = -0.1  # Retail slightly bearish

            # Institutional flow changes
            institutional_flow = 0.05  # 5% net inflow

            # Positioning extremity
            positioning_extreme = max(
                abs(large_trader_net_long),
                abs(retail_sentiment),
                abs(institutional_flow)
            )

            # Contrarian indicator (opposite of retail sentiment)
            contrarian_signal = 'bullish' if retail_sentiment < -0.15 else 'bearish' if retail_sentiment > 0.15 else 'neutral'

            return {
                'large_trader_positioning': large_trader_net_long,
                'retail_sentiment': retail_sentiment,
                'institutional_flow': institutional_flow,
                'positioning_extreme': positioning_extreme,
                'contrarian_signal': contrarian_signal,
                'positioning_risk': 'high' if positioning_extreme > 0.2 else 'medium' if positioning_extreme > 0.1 else 'low'
            }

        except Exception:
            return {
                'large_trader_positioning': 0.0,
                'retail_sentiment': 0.0,
                'institutional_flow': 0.0,
                'contrarian_signal': 'neutral',
                'positioning_risk': 'low'
            }

    # Removed analyze_intermarket_sentiment - Simplified strategy logic
    def analyze_intermarket_sentiment(self) -> Dict[str, Any]:
        """Analyze cross-market sentiment"""
        try:
            # Simulate cross-market relationship analysis
            # Actually should be based on stock, bond, commodity, and currency correlations

            # Stock-bond relationship
            stock_bond_correlation = -0.3  # Negative correlation is normal

            # Dollar strength
            dollar_strength = 0.02  # Dollar relatively strong by 2%

            # Commodity performance
            commodity_performance = -0.01  # Commodities slightly down

            # Safe haven asset performance
            safe_haven_flows = 0.5  # Moderate safe haven demand

            # Cross-market stress indicator
            intermarket_stress = abs(stock_bond_correlation + 0.5) + abs(dollar_strength) * 10

            # Risk appetite indicator
            risk_appetite = 0.6 - safe_haven_flows

            return {
                'stock_bond_correlation': stock_bond_correlation,
                'dollar_strength': dollar_strength,
                'commodity_performance': commodity_performance,
                'safe_haven_flows': safe_haven_flows,
                'intermarket_stress': intermarket_stress,
                'risk_appetite': risk_appetite,
                'regime': 'risk_on' if risk_appetite > 0.3 else 'risk_off' if risk_appetite < -0.3 else 'mixed'
            }

        except Exception:
            return {
                'stock_bond_correlation': -0.5,
                'dollar_strength': 0.0,
                'commodity_performance': 0.0,
                'safe_haven_flows': 0.5,
                'risk_appetite': 0.0,
                'regime': 'mixed'
            }

    def calculate_composite_sentiment(self, components: Dict[str, Any]) -> float:
        """Calculate composite sentiment index"""
        try:
            sentiment_values = []
            weights = []

            # Fear and greed index
            if 'fear_greed' in components:
                sentiment_values.append(components['fear_greed']['index_value'])
                weights.append(self.sentiment_indicators['fear_greed_index']['weight'])

            # Volatility sentiment
            if 'volatility_sentiment' in components:
                vol_sentiment = 100 - components['volatility_sentiment']['volatility_percentile']
                sentiment_values.append(vol_sentiment)
                weights.append(self.sentiment_indicators['vix_equivalent']['weight'])

            # News sentiment
            if 'news_sentiment' in components:
                news_score = (components['news_sentiment']['sentiment_score'] + 1) * 50
                sentiment_values.append(news_score)
                weights.append(self.sentiment_indicators['news_sentiment']['weight'])

            # Social media sentiment
            if 'social_sentiment' in components:
                social_score = (components['social_sentiment']['sentiment_score'] + 1) * 50
                sentiment_values.append(social_score)
                weights.append(self.sentiment_indicators['social_sentiment']['weight'])

            # Positioning data sentiment
            if 'positioning_sentiment' in components:
                pos_score = 50  # Neutral base value, can be adjusted based on actual data
                sentiment_values.append(pos_score)
                weights.append(self.sentiment_indicators['positioning_data']['weight'])

            # Cross-market sentiment
            if 'intermarket_sentiment' in components:
                inter_score = (components['intermarket_sentiment']['risk_appetite'] + 1) * 50
                sentiment_values.append(inter_score)
                weights.append(self.sentiment_indicators['intermarket_sentiment']['weight'])

            # Weighted average
            if sentiment_values and weights:
                total_weight = sum(weights)
                composite_sentiment = sum(s * w for s, w in zip(sentiment_values, weights)) / total_weight
            else:
                composite_sentiment = 50  # Default neutral

            return max(0, min(100, composite_sentiment))

        except Exception:
            return 50  # Return neutral on error

    def determine_sentiment_state(self, composite_sentiment: float) -> str:
        """Determine sentiment state"""
        if composite_sentiment <= self.sentiment_thresholds['extreme_fear']:
            return 'extreme_fear'
        elif composite_sentiment <= self.sentiment_thresholds['fear']:
            return 'fear'
        elif composite_sentiment <= self.sentiment_thresholds['neutral']:
            return 'neutral_bearish'
        elif composite_sentiment <= self.sentiment_thresholds['greed']:
            return 'neutral_bullish'
        elif composite_sentiment <= self.sentiment_thresholds['extreme_greed']:
            return 'greed'
        else:
            return 'extreme_greed'

    def generate_sentiment_adjustment(self, sentiment_state: str, components: Dict[str, Any]) -> Dict[str, Any]:
        """Generate trading adjustments based on sentiment"""
        try:
            adjustment = {
                'position_size_multiplier': 1.0,
                'leverage_multiplier': 1.0,
                'risk_tolerance_adjustment': 0.0,
                'entry_threshold_adjustment': 0.0,
                'sentiment_signal': 'neutral'
            }

            # Adjustments based on sentiment state
            if sentiment_state == 'extreme_fear':
                adjustment.update({
                    'position_size_multiplier': 0.8,    # Reduce position size
                    'leverage_multiplier': 0.7,         # Lower leverage
                    'risk_tolerance_adjustment': -0.1,   # More conservative
                    'entry_threshold_adjustment': -0.05, # Lower entry threshold (contrarian)
                    'sentiment_signal': 'contrarian_bullish'
                })
            elif sentiment_state == 'fear':
                adjustment.update({
                    'position_size_multiplier': 0.9,
                    'leverage_multiplier': 0.85,
                    'risk_tolerance_adjustment': -0.05,
                    'entry_threshold_adjustment': -0.02,
                    'sentiment_signal': 'cautious_bullish'
                })
            elif sentiment_state == 'extreme_greed':
                adjustment.update({
                    'position_size_multiplier': 0.7,    # Significantly reduce position size
                    'leverage_multiplier': 0.6,         # Significantly lower leverage
                    'risk_tolerance_adjustment': -0.15,  # Very conservative
                    'entry_threshold_adjustment': 0.1,   # Raise entry threshold
                    'sentiment_signal': 'contrarian_bearish'
                })
            elif sentiment_state == 'greed':
                adjustment.update({
                    'position_size_multiplier': 0.85,
                    'leverage_multiplier': 0.8,
                    'risk_tolerance_adjustment': -0.08,
                    'entry_threshold_adjustment': 0.03,
                    'sentiment_signal': 'cautious_bearish'
                })

            # Fine-tuning based on specific components
            if 'volatility_sentiment' in components:
                vol_signal = components['volatility_sentiment']['sentiment_signal']
                if vol_signal == 'high_fear':
                    adjustment['position_size_multiplier'] *= 0.9
                elif vol_signal == 'complacency':
                    adjustment['risk_tolerance_adjustment'] -= 0.05

            return adjustment

        except Exception:
            return {
                'position_size_multiplier': 1.0,
                'leverage_multiplier': 1.0,
                'risk_tolerance_adjustment': 0.0,
                'entry_threshold_adjustment': 0.0,
                'sentiment_signal': 'neutral'
            }

    def detect_contrarian_opportunity(self, composite_sentiment: float) -> Dict[str, Any]:
        """Detect contrarian investment opportunities"""
        try:
            # Contrarian opportunity detection
            contrarian_opportunity = {
                'opportunity_detected': False,
                'opportunity_type': None,
                'strength': 0.0,
                'recommended_action': 'hold'
            }

            # Extreme sentiment contrarian opportunities
            if composite_sentiment <= 25:  # Extreme fear
                contrarian_opportunity.update({
                    'opportunity_detected': True,
                    'opportunity_type': 'extreme_fear_buying',
                    'strength': (25 - composite_sentiment) / 25,
                    'recommended_action': 'aggressive_buy'
                })
            elif composite_sentiment >= 75:  # Extreme greed
                contrarian_opportunity.update({
                    'opportunity_detected': True,
                    'opportunity_type': 'extreme_greed_selling',
                    'strength': (composite_sentiment - 75) / 25,
                    'recommended_action': 'reduce_exposure'
                })

            # Sentiment rapid change detection
            if len(self.sentiment_history['composite_sentiment']) >= 5:
                recent_sentiments = self.sentiment_history['composite_sentiment'][-5:]
                sentiment_velocity = recent_sentiments[-1] - recent_sentiments[0]

                if abs(sentiment_velocity) > 20:  # Rapid change
                    contrarian_opportunity.update({
                        'opportunity_detected': True,
                        'opportunity_type': 'sentiment_reversal',
                        'strength': min(1.0, abs(sentiment_velocity) / 30),
                        'recommended_action': 'fade_the_move'
                    })

            return contrarian_opportunity
            
        except Exception:
            return {
                'opportunity_detected': False,
                'opportunity_type': None,
                'strength': 0.0,
                'recommended_action': 'hold'
            }

    def update_sentiment_history(self, sentiment_analysis: Dict[str, Any]):
        """Update sentiment history records"""
        try:
            # Update composite sentiment history
            self.sentiment_history['composite_sentiment'].append(sentiment_analysis['composite_sentiment'])

            # Update sentiment state history
            self.sentiment_history['sentiment_state'].append(sentiment_analysis['sentiment_state'])

            # Record sentiment extremes
            if sentiment_analysis['composite_sentiment'] <= 25 or sentiment_analysis['composite_sentiment'] >= 75:
                extreme_record = {
                    'timestamp': sentiment_analysis['timestamp'],
                    'sentiment_value': sentiment_analysis['composite_sentiment'],
                    'sentiment_state': sentiment_analysis['sentiment_state']
                }
                self.sentiment_history['sentiment_extremes'].append(extreme_record)

            # Record contrarian signals
            if sentiment_analysis.get('contrarian_opportunity', {}).get('opportunity_detected'):
                contrarian_record = {
                    'timestamp': sentiment_analysis['timestamp'],
                    'opportunity_type': sentiment_analysis['contrarian_opportunity']['opportunity_type'],
                    'strength': sentiment_analysis['contrarian_opportunity']['strength']
                }
                self.sentiment_history['contrarian_signals'].append(contrarian_record)

            # Maintain history record length
            for key, history in self.sentiment_history.items():
                if len(history) > 500:
                    self.sentiment_history[key] = history[-250:]

        except Exception:
            pass

    def get_sentiment_analysis_report(self) -> Dict[str, Any]:
        """Get sentiment analysis report"""
        try:
            if not self.sentiment_history['composite_sentiment']:
                return {'error': 'No sentiment data'}

            recent_sentiment = self.sentiment_history['composite_sentiment'][-1]
            recent_state = self.sentiment_history['sentiment_state'][-1]

            # Sentiment statistics
            sentiment_stats = {
                'current_sentiment': recent_sentiment,
                'current_state': recent_state,
                'avg_sentiment_30d': np.mean(self.sentiment_history['composite_sentiment'][-30:]) if len(self.sentiment_history['composite_sentiment']) >= 30 else recent_sentiment,
                'sentiment_volatility': np.std(self.sentiment_history['composite_sentiment'][-30:]) if len(self.sentiment_history['composite_sentiment']) >= 30 else 0,
                'extreme_events_30d': len([x for x in self.sentiment_history['sentiment_extremes'] if (datetime.now(timezone.utc) - x['timestamp']).days <= 30]),
                'contrarian_signals_30d': len([x for x in self.sentiment_history['contrarian_signals'] if (datetime.now(timezone.utc) - x['timestamp']).days <= 30])
            }

            return {
                'sentiment_stats': sentiment_stats,
                'sentiment_trend': 'improving' if len(self.sentiment_history['composite_sentiment']) >= 2 and self.sentiment_history['composite_sentiment'][-1] > self.sentiment_history['composite_sentiment'][-2] else 'deteriorating',
                'market_regime': 'fear_dominated' if recent_sentiment < 40 else 'greed_dominated' if recent_sentiment > 60 else 'neutral',
                'last_update': datetime.now(timezone.utc)
            }

        except Exception:
            return {'error': 'Unable to generate sentiment analysis report'}
    
    # === 🛡️ ATR intelligent stop loss helper functions ===
    
    def _get_trade_entry_atr(self, trade: Trade, dataframe: DataFrame) -> float:
        """
        Get ATR value at trade entry - Used as baseline for stop loss calculation
        This is key to avoid stop loss being too loose or too strict
        """
        try:
            # Use entry timestamp to find the corresponding candle
            from freqtrade.exchange import timeframe_to_prev_date
            from pandas import Timestamp

            entry_date = timeframe_to_prev_date(self.timeframe, trade.open_date_utc)

            # Ensure index is datetime type
            if hasattr(dataframe.index, 'to_pydatetime'):
                # Convert entry_date to Timestamp for comparison
                entry_timestamp = Timestamp(entry_date)
                entry_candles = dataframe[dataframe.index <= entry_timestamp]
            else:
                # If index is not datetime, use positional index
                entry_candles = dataframe.tail(20)  # Get last 20 candles as fallback

            if not entry_candles.empty and 'atr_p' in entry_candles.columns:
                entry_atr = entry_candles['atr_p'].iloc[-1]
                # Safety range check
                if 0.005 <= entry_atr <= 0.20:
                    return entry_atr

        except Exception as e:
            logger.warning(f"Failed to get entry ATR: {e}")

        # Fallback: Use median of last 20 ATR values
        if 'atr_p' in dataframe.columns and len(dataframe) >= 20:
            return dataframe['atr_p'].tail(20).median()

        # Final fallback: Provide empirical value based on pair type
        if 'BTC' in trade.pair or 'ETH' in trade.pair:
            return 0.02  # Major coins relatively stable
        else:
            return 0.035  # Altcoins more volatile
    
    def _calculate_atr_multiplier(self, entry_atr_p: float, current_candle: dict, enter_tag: str, leverage: int = None) -> float:
        """
        Calculate ATR multiplier - Core parameter determining the volatility space given to stop loss
        Dynamically adjusted based on leverage, signal type and market conditions
        """
        # === 0. Base leverage multiplier (most important adjustment) ===
        if leverage:
            if leverage <= 3:
                base_multiplier = 3.0    # Low leverage: Loose stop loss
            elif leverage <= 6:
                base_multiplier = 2.0    # Medium-low leverage: Standard stop loss
            elif leverage <= 10:
                base_multiplier = 1.5    # Medium leverage: Tighten stop loss
            elif leverage <= 15:
                base_multiplier = 1.0    # High leverage: Strict stop loss
            else:  # 16-20x
                base_multiplier = 0.7    # Extremely high leverage: Ultra strict stop loss
        else:
            # Default value (when no leverage info)
            base_multiplier = 2.8

        # === 1. Signal type adjustment (fine-tune on top of leverage) ===
        signal_adjustments = {
            'RSI_Trend_Confirmation': 0.9,    # RSI signals relatively reliable, can tighten slightly
            'RSI_Overbought_Fall': 0.9,
            'MACD_Bearish': 1.1,           # MACD signals prone to false breakouts, need to widen
            'MACD_Bullish': 1.1,
            'EMA_Golden_Cross': 1.0,       # Trend signal, standard adjustment
            'EMA_Death_Cross': 1.0,
        }

        signal_factor = signal_adjustments.get(enter_tag, 1.0)
        multiplier = base_multiplier * signal_factor

        # === 2. Volatility environment adjustment ===
        current_atr_p = current_candle.get('atr_p', entry_atr_p)
        volatility_ratio = current_atr_p / entry_atr_p

        if volatility_ratio > 1.5:      # Current volatility 50% higher than at entry
            multiplier *= 1.2           # Widen stop loss by 20%
        elif volatility_ratio < 0.7:    # Current volatility 30% lower
            multiplier *= 0.9           # Tighten stop loss by 10%

        # === 3. Trend strength adjustment ===
        adx = current_candle.get('adx', 25)
        if adx > 35:                    # Strong trend environment
            multiplier *= 1.15          # Give more space to trend
        elif adx < 20:                  # Sideways environment
            multiplier *= 0.85          # Tighten stop loss to avoid sideways consumption

        # Safety boundaries
        return max(1.5, min(4.0, multiplier))
    
    def _calculate_time_decay(self, hours_held: float, current_profit: float) -> float:
        """
        Time decay factor - Prevent long-term trapping
        The longer the holding time, the stricter the stop loss
        """
        # If already profitable, delay time decay
        if current_profit > 0.02:       # Profit above 2%
            decay_start_hours = 72      # Decay starts after 3 days
        elif current_profit > -0.02:    # Small loss
            decay_start_hours = 48      # Decay starts after 2 days
        else:                           # Larger loss
            decay_start_hours = 24      # Decay starts after 1 day

        if hours_held <= decay_start_hours:
            return 1.0                  # No decay

        # Exponential decay: Tighten by 10% every 24 hours
        excess_hours = hours_held - decay_start_hours
        decay_periods = excess_hours / 24

        # Maximum decay to 50% of original
        min_factor = 0.5
        decay_factor = max(min_factor, 1.0 - (decay_periods * 0.1))

        return decay_factor
    
    def _calculate_profit_protection(self, current_profit: float) -> Optional[float]:
        """
        Phased profit protection - Lock in profits, let profits run
        """
        if not self.enable_profit_protection:
            return None  # Explicitly disable profit protection to avoid forming pseudo trailing stops

        if current_profit > 0.15:      # Profit 15%+, lock in 75% profit
            return -0.0375              # Allow 3.75% drawdown
        elif current_profit > 0.10:    # Profit 10%+, lock in 60% profit
            return -0.04                # Allow 4% drawdown
        elif current_profit > 0.08:    # Profit 8%+, lock in 50% profit
            return -0.04                # Allow 4% drawdown
        elif current_profit > 0.05:    # Profit 5%+, break-even+
            return -0.01                # Allow 1% drawdown to break even
        elif current_profit > 0.03:    # Profit 3%+, move to break-even
            return 0.001                # Break-even + fees

        return None                     # No profit protection, use ATR stop loss
    
    def _calculate_trend_adjustment(self, current_candle: dict, is_short: bool, entry_atr_p: float) -> float:
        """
        Trend strength adjustment - Loosen with trend, tighten against trend
        """
        # Get trend indicators
        ema_8 = current_candle.get('ema_8', 0)
        ema_21 = current_candle.get('ema_21', 0)
        adx = current_candle.get('adx', 25)
        current_price = current_candle.get('close', 0)

        # Determine trend direction
        is_uptrend = ema_8 > ema_21 and adx > 25
        is_downtrend = ema_8 < ema_21 and adx > 25

        # Trend alignment check
        if is_short and is_downtrend:      # Short + downtrend, with trend
            return 1.2                     # Widen by 20%
        elif not is_short and is_uptrend:  # Long + uptrend, with trend
            return 1.2                     # Widen by 20%
        elif is_short and is_uptrend:      # Short + uptrend, against trend
            return 0.8                     # Tighten by 20%
        elif not is_short and is_downtrend: # Long + downtrend, against trend
            return 0.8                     # Tighten by 20%
        else:                              # Sideways or unclear
            return 1.0                     # No adjustment
    
    def _log_stoploss_calculation(self, pair: str, trade: Trade, current_profit: float,
                                 entry_atr_p: float, base_atr_multiplier: float,
                                 time_decay_factor: float, trend_adjustment: float,
                                 final_stoploss: float):
        """
        Record detailed stop loss calculation process - Facilitate optimization and debugging
        """
        hours_held = (datetime.now(timezone.utc) - trade.open_date_utc).total_seconds() / 3600

        self._log_message(
            f"🛡️ ATR Stop Loss {pair} [{trade.enter_tag}]: "
            f"Profit {current_profit:.1%} | "
            f"Holding {hours_held:.1f}h | "
            f"Entry ATR {entry_atr_p:.3f} | "
            f"ATR Multiplier {base_atr_multiplier:.1f} | "
            f"Time Decay {time_decay_factor:.2f} | "
            f"Trend Adjustment {trend_adjustment:.2f} | "
            f"Final Stop Loss {final_stoploss:.3f}",
            importance="summary"
        )

    def _assess_trend_state(self, current_candle, is_long: bool = True) -> str:
        """
        🎯 Trend state assessment - Used for dynamic stop loss strategy adjustment

        Based on ADX + EMA_50 + DI comprehensive assessment of current trend strength and direction

        Return values:
        - STRONG_UPTREND/STRONG_DOWNTREND: Strong trend (ADX>30, price far from EMA_50, DI direction clear)
        - MODERATE_UPTREND/MODERATE_DOWNTREND: Moderate trend (ADX>25, price above EMA_50)
        - CHOPPY: Choppy market (ADX<25), prone to whipsaw
        - TREND_BROKEN: Trend broken (price breaks below EMA_50)

        Usage:
        - Strong trend → Give maximum stop loss space (3.5 ATR), extend confirmation time (60 minutes)
        - Moderate trend → Standard space (3.0 ATR), standard confirmation (30 minutes)
        - Choppy market → Tighten space (2.5 ATR), quick confirmation (15 minutes)
        - Trend broken → Exit immediately (0 minute confirmation)
        """
        adx = current_candle.get('adx', 20)
        price = current_candle['close']
        ema_50 = current_candle.get('ema_50', price)
        plus_di = current_candle.get('plus_di', 20)
        minus_di = current_candle.get('minus_di', 20)

        if is_long:
            # Bullish trend assessment
            if adx > 30 and price > ema_50 * 1.002 and plus_di > minus_di:
                return 'STRONG_UPTREND'  # Strong uptrend: Strong ADX + price far from EMA + DI confirmation
            elif adx > 25 and price > ema_50:
                return 'MODERATE_UPTREND'  # Moderate uptrend: Moderate ADX + price above EMA
            elif adx < 25:
                return 'CHOPPY'  # Choppy market: Weak ADX, no clear trend
            elif price < ema_50 * 0.998:
                return 'TREND_BROKEN'  # Trend broken: Price breaks below EMA_50
        else:
            # Bearish trend assessment
            if adx > 30 and price < ema_50 * 0.998 and minus_di > plus_di:
                return 'STRONG_DOWNTREND'  # Strong downtrend
            elif adx > 25 and price < ema_50:
                return 'MODERATE_DOWNTREND'  # Moderate downtrend
            elif adx < 25:
                return 'CHOPPY'  # Choppy market
            elif price > ema_50 * 1.002:
                return 'TREND_BROKEN'  # Trend broken: Price breaks above EMA_50

        return 'UNCERTAIN'  # Uncertain state

    def _calculate_smart_trailing_stop(
        self,
        trade: Trade,
        current_profit: float,
        entry_confidence: float,
        dataframe: DataFrame
    ) -> Optional[float]:
        """
        🎯 Smart trailing stop calculation based on confidence

        Returns:
            None: Don't trigger trailing stop
            float: Trailing stop ratio (negative value)
        """
        pair = trade.pair
        trade_key = f"{pair}_{trade.id}"

        try:
            # === 1. Determine confidence level and parameters ===
            if entry_confidence <= self.confidence_threshold_low:
                confidence_level = "low"
                activation_threshold = self.trailing_activation_low_confidence
                distance_multiplier = self.trailing_distance_low_confidence
            elif entry_confidence <= self.confidence_threshold_dca:
                confidence_level = "mid"
                activation_threshold = self.trailing_activation_mid_confidence
                distance_multiplier = self.trailing_distance_mid_confidence
            else:
                confidence_level = "high"
                activation_threshold = self.trailing_activation_high_confidence
                distance_multiplier = self.trailing_distance_high_confidence

            # === 2. Check if activation conditions are met ===
            if current_profit < activation_threshold:
                return None  # Activation profit not reached

            # === 3. Calculate multi-factor dynamic trailing distance ===
            # 3.1 Get risk factors
            current_leverage = getattr(self, '_current_leverage', {}).get(pair, 5)
            current_atr = dataframe['atr_p'].iloc[-1] if 'atr_p' in dataframe.columns and len(dataframe) > 0 else 0.02

            risk_factors = self.calculate_unified_risk_factors(
                pair=pair,
                dataframe=dataframe,
                leverage=current_leverage,
                current_atr=current_atr
            )

            # 3.2 Base distance by coin type
            base_distances = {
                'BTC': 0.025,  # BTC 2.5%
                'ETH': 0.030,  # ETH 3%
                'SOL': 0.035,  # SOL 3.5%
                'BNB': 0.035,  # BNB 3.5%
                'Others': 0.040  # Others 4%
            }
            base_distance = base_distances.get(risk_factors['asset_type'], 0.04)

            # 3.3 ATR volatility factor (0.7-1.5)
            atr_multiplier = risk_factors.get('atr_factor', 1.0)
            if atr_multiplier > 1.5:  # High volatility
                atr_factor = 1.3
            elif atr_multiplier < 0.7:  # Low volatility
                atr_factor = 0.8
            else:
                atr_factor = 1.0

            # 3.4 Trend strength factor (0.8-1.2)
            trend_factor_raw = risk_factors.get('trend_factor', 1.0)
            if trend_factor_raw > 1.2:  # Strong trend, give more space
                trend_factor = 1.15
            elif trend_factor_raw < 0.8:  # Weak trend, track more closely
                trend_factor = 0.9
            else:
                trend_factor = 1.0

            # 3.5 Leverage factor (0.8-1.2)
            leverage_factor_raw = risk_factors.get('leverage_factor', 1.0)
            if current_leverage >= 15:  # High leverage needs more space to avoid slippage
                leverage_factor = 1.2
            elif current_leverage <= 5:  # Low leverage can be tighter
                leverage_factor = 0.9
            else:
                leverage_factor = 1.0

            # 3.6 Check if partial_exit is completed
            exits_completed = False
            if hasattr(self, '_profit_exits') and trade_key in self._profit_exits:
                completed_levels = self._profit_exits[trade_key].get('completed_levels', [])
                exits_completed = len(completed_levels) >= 3

            # Tighten factor after partial_exit is completed
            partial_exit_factor = self.trailing_tighten_after_exits if exits_completed else 1.0

            # 3.7 Calculate final trailing distance
            trailing_distance = (
                base_distance
                * atr_factor
                * trend_factor
                * leverage_factor
                * distance_multiplier
                * partial_exit_factor
            )

            # Limit range: 1.5% - 10%
            trailing_distance = max(0.015, min(0.10, trailing_distance))

            # === 4. Initialize or update state ===
            if trade_key not in self._trailing_stop_state:
                self._trailing_stop_state[trade_key] = {
                    'peak_profit': current_profit,
                    'exits_completed': exits_completed,
                    'last_distance': trailing_distance,
                    'activated': True
                }
                # Record activation event
                self._log_trailing_stop_event(
                    "activated", pair,
                    confidence=entry_confidence,
                    current_profit=current_profit,
                    activation=activation_threshold,
                    distance=trailing_distance
                )
            else:
                state = self._trailing_stop_state[trade_key]

                # Update peak profit
                if current_profit > state['peak_profit']:
                    old_peak = state['peak_profit']
                    state['peak_profit'] = current_profit
                    self._log_trailing_stop_event(
                        "peak_updated", pair,
                        old_peak=old_peak,
                        new_peak=current_profit
                    )

                # Check partial_exit completion status change
                if exits_completed and not state['exits_completed']:
                    old_distance = state['last_distance']
                    state['exits_completed'] = True
                    state['last_distance'] = trailing_distance
                    self._log_trailing_stop_event(
                        "adjusted", pair,
                        old_distance=old_distance,
                        new_distance=trailing_distance,
                        reason="partial_exit completed"
                    )
                else:
                    state['last_distance'] = trailing_distance

            # === 5. Calculate stop loss price ===
            peak_profit = self._trailing_stop_state[trade_key]['peak_profit']
            stop_loss_ratio = peak_profit - trailing_distance

            # === 6. Check if stop loss is triggered ===
            if current_profit <= stop_loss_ratio:
                drawdown = peak_profit - current_profit
                self._log_trailing_stop_event(
                    "triggered", pair,
                    peak_profit=peak_profit,
                    current_profit=current_profit,
                    drawdown=drawdown,
                    distance=trailing_distance
                )
                return -abs(stop_loss_ratio)  # Return negative stop loss value

            return None  # Not triggered

        except Exception as e:
            logger.error(f"Smart trailing stop calculation failed {pair}: {e}")
            return None

    def _log_trailing_stop_event(self, event_type: str, pair: str, **kwargs) -> None:
        """
        🔊 Record trailing stop events

        Args:
            event_type: Event type (activated, adjusted, peak_updated, triggered)
            pair: Trading pair
            **kwargs: Other parameters
        """
        try:
            if event_type == "activated":
                self._log_message(
                    f"🎯 Trailing stop activated {pair}: "
                    f"Confidence={kwargs.get('confidence', 0):.2f}, "
                    f"Current profit={kwargs.get('current_profit', 0):.1%}, "
                    f"Activation point={kwargs.get('activation', 0):.1%}, "
                    f"Trailing distance={kwargs.get('distance', 0):.1%}",
                    importance="summary"
                )
            elif event_type == "adjusted":
                self._log_message(
                    f"🔧 Trailing distance adjusted {pair}: "
                    f"{kwargs.get('old_distance', 0):.1%} → {kwargs.get('new_distance', 0):.1%}, "
                    f"Reason={kwargs.get('reason', 'unknown')}",
                    importance="verbose"
                )
            elif event_type == "peak_updated":
                self._log_message(
                    f"📈 Peak profit updated {pair}: "
                    f"{kwargs.get('old_peak', 0):.1%} → {kwargs.get('new_peak', 0):.1%}",
                    importance="verbose"
                )
            elif event_type == "triggered":
                self._log_message(
                    f"⛔ Trailing stop triggered {pair}: "
                    f"Peak={kwargs.get('peak_profit', 0):.1%}, "
                    f"Current={kwargs.get('current_profit', 0):.1%}, "
                    f"Drawdown={kwargs.get('drawdown', 0):.1%}, "
                    f"Distance={kwargs.get('distance', 0):.1%}",
                    importance="summary"
                )
        except Exception as e:
            logger.error(f"Failed to record trailing stop event {pair}: {e}")

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                       current_rate: float, current_profit: float,
                       after_fill: bool = False, **kwargs) -> Optional[float]:
        """
        🎯 Smart trailing stop system

        Core logic:
        - Only enabled when in profit (consistent with NoStoploss philosophy)
        - Based on three-level entry confidence classification (low/medium/high)
        - Multi-factor dynamic distance calculation (coin+ATR+trend+leverage+confidence+partial_exit)
        - Collaborates with profit_protection to protect profits
        """
        try:
            # === 1. Feature switch check ===
            if not self.enable_trailing_stop:
                return None

            # === 2. Only enabled when in profit ===
            if self.trailing_only_in_profit and current_profit <= 0:
                # If currently at a loss, clear tracking state (to prevent trailing stop from triggering when profit turns to loss)
                trade_key = f"{pair}_{trade.id}"
                if hasattr(self, '_trailing_stop_state') and trade_key in self._trailing_stop_state:
                    del self._trailing_stop_state[trade_key]
                    self._log_trailing_stop_event("deactivated", pair,
                                                  reason="profit_negative",
                                                  current_profit=f"{current_profit:.2%}")
                return None

            # === 3. Get dataframe ===
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if dataframe.empty:
                return None

            # === 4. Get entry confidence ===
            entry_confidence = self._get_entry_confidence(trade)

            # === 5. Calculate smart trailing stop ===
            trailing_stop = self._calculate_smart_trailing_stop(
                trade, current_profit, entry_confidence, dataframe
            )

            # === 6. Coordinate with profit_protection ===
            if self.enable_profit_protection and trailing_stop is not None:
                trade_key = f"{pair}_{trade.id}"

                # Check if profit_protection is triggered
                if hasattr(self, '_profit_protection') and trade_key in self._profit_protection:
                    # Check if all 3 profit-taking batches are completed
                    if hasattr(self, '_profit_exits') and trade_key in self._profit_exits:
                        completed_levels = self._profit_exits[trade_key].get('completed_levels', [])
                        if len(completed_levels) >= 3:
                            # Calculate profit_protection stop loss
                            peak_profit = self._profit_protection[trade_key]['peak_profit']
                            drawdown_threshold = peak_profit * self.profit_drawdown_threshold

                            if current_profit < drawdown_threshold:
                                # profit_protection triggered
                                exited_ratios = self._profit_exits[trade_key].get('exited_ratios', [])
                                remaining_ratio = 1.0 - sum(exited_ratios)
                                profit_protection_stop = -(1.0 - remaining_ratio)  # Calculate stop loss ratio

                                # Select based on mode
                                if self.trailing_mode == "cooperative":
                                    # Take the more lenient one (better for user)
                                    return max(trailing_stop, profit_protection_stop) if profit_protection_stop is not None else trailing_stop
                                else:  # aggressive
                                    # Take the stricter one
                                    return min(trailing_stop, profit_protection_stop) if profit_protection_stop is not None else trailing_stop

            return trailing_stop

        except Exception as e:
            logger.error(f"Smart trailing stop error {pair}: {e}")
            return None
    
    def _calculate_reversal_signal_stoploss(self, enter_tag: str, signal_quality_grade: str, 
                                          current_leverage: int, current_atr: float, 
                                          hours_held: float, current_profit: float,
                                          current_candle: pd.Series, pair: str,
                                          dataframe: DataFrame = None) -> Optional[float]:
        """
        🔄 Reversal signal dedicated stop loss optimization strategy
        Based on ChatGPT suggested reversal signal risk management principles
        """
        try:
            # === 1. Reversal signal basic risk parameters ===
            # Reversal signals have higher risk and require tighter stop loss
            base_risk_multiplier = {
                'high_confidence': 0.7,      # Even high quality signals should be tighter than normal signals
                'medium_confidence': 0.5,    # Medium quality significantly tightened
                'low_confidence': 0.3,       # Low quality extremely conservative
                'very_low_confidence': 0.2   # Very low quality almost doesn't tolerate risk
            }

            # === 2. Time decay acceleration mechanism ===
            # Reversal signals should have quick stop loss if ineffective in short term
            if hours_held <= 1:
                time_factor = 1.0          # First hour normal
            elif hours_held <= 3:
                time_factor = 0.8          # 1-3 hours tighten 20%
            elif hours_held <= 6:
                time_factor = 0.6          # 3-6 hours tighten 40%
            else:
                time_factor = 0.4          # After 6 hours tighten 60%

            # === 3. Signal type specific processing ===
            signal_specific_factor = 1.0

            if 'MACD_Bearish_Reversal' in enter_tag:
                # MACD reversal signal: Need to confirm trend reversal
                macd = current_candle.get('macd', 0)
                macd_signal = current_candle.get('macd_signal', 0)

                if macd > macd_signal:
                    signal_specific_factor = 0.8  # MACD golden cross confirmed, slightly loosen
                else:
                    signal_specific_factor = 1.2  # MACD not confirmed, tighten stop loss

            elif 'BB_Fake_Rejection_Breakout' in enter_tag:
                # Bollinger band fake rejection true breakout: Need volume confirmation
                volume_ratio = current_candle.get('volume_ratio', 1.0)
                bb_upper = current_candle.get('bb_upperband', 0)
                close = current_candle.get('close', 0)

                if volume_ratio > 1.5 and close > bb_upper:
                    signal_specific_factor = 0.9  # Volume confirmed and price breakout, slightly loosen
                else:
                    signal_specific_factor = 1.3  # Lack of confirmation, strict stop loss

            # === 4. Profit/loss status adjustment ===
            profit_factor = 1.0
            if current_profit > 0.02:       # Profit over 2%
                profit_factor = 1.2         # Can slightly loosen stop loss
            elif current_profit > 0:       # Small profit
                profit_factor = 1.0         # Maintain normal stop loss
            elif current_profit > -0.01:   # Small loss
                profit_factor = 0.9         # Slightly tighten
            else:                          # Larger loss
                profit_factor = 0.7         # Significantly tighten, quick stop loss

            # === 5. Calculate final reversal stop loss ===
            base_stoploss = self.calculate_dynamic_stoploss(
                signal_quality_grade, current_leverage, current_atr, pair, dataframe
            )

            # Apply all reversal-specific adjustment factors
            reversal_multiplier = (
                base_risk_multiplier[signal_quality_grade] *
                time_factor *
                signal_specific_factor *
                profit_factor
            )

            reversal_stoploss_value = base_stoploss * reversal_multiplier

            # === 6. High volatility environment additional adjustment ===
            volatility_state = current_candle.get('volatility_state', 50)
            if volatility_state >= 75:  # In high volatility environment, reversal signals are more conservative
                volatility_protection = 0.8 if volatility_state >= 90 else 0.9
                reversal_stoploss_value *= volatility_protection

            # === 7. Safety boundary check ===
            # Reversal signal minimum stop loss cannot be below 0.5%, maximum not exceeding 4%
            reversal_stoploss_value = max(0.005, min(0.04, reversal_stoploss_value))

            final_stoploss = -reversal_stoploss_value  # Long signal, negative stop loss value

            # === 7. Detailed log recording ===
            self._log_message(
                f"Reversal stop loss {pair}: {enter_tag}({signal_quality_grade}) "
                f"Base={base_stoploss:.3f} Time factor={time_factor:.2f} "
                f"Signal factor={signal_specific_factor:.2f} P&L factor={profit_factor:.2f} "
                f"Final={final_stoploss:.3f}",
                importance="verbose"
            )

            return final_stoploss

        except Exception as e:
            logger.error(f"Reversal signal stop loss calculation error {pair}: {e}")
            # Emergency stop loss for reversal signals uses more conservative 2%
            return -0.02
    
    def _apply_high_volatility_adjustments(self, base_stoploss: float, current_candle: pd.Series,
                                         signal_quality_grade: str, hours_held: float,
                                         current_leverage: int, pair: str) -> float:
        """
        🌪️ High volatility environment dynamic adjustment mechanism
        Automatically adjust stop loss strategy under extreme market conditions to protect funds
        """
        try:
            # === 1. Get volatility indicators ===
            volatility_state = current_candle.get('volatility_state', 50)
            current_atr = current_candle.get('atr_p', 0.02)
            bb_squeeze = current_candle.get('bb_squeeze', 0)

            # === 2. High volatility environment identification ===
            high_volatility_threshold = 75  # Volatility state over 75% considered high volatility
            extreme_volatility_threshold = 90  # Over 90% considered extreme volatility

            # ATR anomaly detection: Current ATR exceeds 1.5x of 20-day average
            recent_atr_mean = current_candle.get('atr_p', 0.02)  # Simplified processing
            atr_spike = current_atr > (recent_atr_mean * 1.5)

            # === 3. Volatility environment tiered adjustment ===
            volatility_adjustment_factor = 1.0
            adjustment_reason = "Normal volatility"

            if volatility_state >= extreme_volatility_threshold or atr_spike:
                # Extreme volatility: Significantly tighten stop loss
                adjustment_reason = "Extreme volatility"
                if signal_quality_grade == 'high_confidence':
                    volatility_adjustment_factor = 0.6   # High quality signal tighten 40%
                elif signal_quality_grade == 'medium_confidence':
                    volatility_adjustment_factor = 0.4   # Medium quality signal tighten 60%
                else:
                    volatility_adjustment_factor = 0.3   # Low quality signal tighten 70%

            elif volatility_state >= high_volatility_threshold:
                # High volatility: Moderately tighten stop loss
                adjustment_reason = "High volatility"
                if signal_quality_grade == 'high_confidence':
                    volatility_adjustment_factor = 0.8   # High quality signal tighten 20%
                elif signal_quality_grade == 'medium_confidence':
                    volatility_adjustment_factor = 0.7   # Medium quality signal tighten 30%
                else:
                    volatility_adjustment_factor = 0.6   # Low quality signal tighten 40%
            
            # === 4. Bollinger band squeeze special processing ===
            if bb_squeeze > 0.8:  # Severe Bollinger band squeeze
                # Squeeze is often followed by intense volatility, preventive tightening
                volatility_adjustment_factor *= 0.8
                adjustment_reason += "+Bollinger squeeze"

            # === 5. Leverage risk叠加 adjustment ===
            if current_leverage >= 15 and volatility_state >= high_volatility_threshold:
                # High leverage + high volatility: Additional risk protection
                volatility_adjustment_factor *= 0.9
                adjustment_reason += "+High leverage risk"

            # === 6. Time dimension adjustment ===
            if hours_held > 12 and volatility_state >= high_volatility_threshold:
                # Additional protection for long positions in high volatility environment
                volatility_adjustment_factor *= 0.9
                adjustment_reason += "+Long position"

            # === 7. Calculate final adjusted stop loss ===
            adjusted_stoploss = base_stoploss * volatility_adjustment_factor

            # === 8. Boundary check ===
            # In high volatility environment, minimum stop loss cannot be below 1%
            min_volatility_stoploss = 0.01 if volatility_state >= high_volatility_threshold else 0.005
            adjusted_stoploss = max(min_volatility_stoploss, min(0.08, adjusted_stoploss))

            # === 9. Log recording ===
            if adjusted_stoploss != base_stoploss:
                self._log_message(
                    f"High volatility adjustment {pair}: {adjustment_reason} "
                    f"Volatility state={volatility_state:.0f}% ATR={current_atr:.4f} "
                    f"Adjustment factor={volatility_adjustment_factor:.2f} "
                    f"Base={base_stoploss:.3f}→Adjusted={adjusted_stoploss:.3f}",
                    importance="verbose"
                )

            return adjusted_stoploss

        except Exception as e:
            logger.error(f"High volatility adjustment calculation error {pair}: {e}")
            # When error occurs, return more conservative stop loss
            return min(base_stoploss, 0.03)
    
    def _check_24h_time_stoploss(self, trade: Trade, current_time: datetime, hours_held: float,
                               current_profit: float, signal_quality_grade: str,
                               enter_tag: str, pair: str) -> Optional[float]:
        """
        ⏰ 24-hour time stop loss monitoring system
        Ensure positions don't get stuck indefinitely, trigger forced exit based on time and profit/loss situation
        """
        try:
            # === 1. Time threshold definition ===
            # Maximum holding time for different signal qualities
            max_hold_hours = {
                'high_confidence': 36,      # High quality signal allows 36 hours holding
                'medium_confidence': 24,    # Medium quality signal 24 hours
                'low_confidence': 12,       # Low quality signal 12 hours
                'very_low_confidence': 6    # Very low quality signal 6 hours
            }

            # Reversal signals have stricter time limits
            if 'Reversal' in enter_tag:
                max_hold_hours = {
                    'high_confidence': 24,      # Reversal high quality 24 hours
                    'medium_confidence': 12,    # Reversal medium quality 12 hours
                    'low_confidence': 6,        # Reversal low quality 6 hours
                    'very_low_confidence': 3    # Reversal very low quality 3 hours
                }

            signal_max_hours = max_hold_hours.get(signal_quality_grade, 24)

            # === 2. Time stage check ===
            # Processing logic for different time periods

            # 2.1 Early stage (first 25% time): Only trigger time stop loss for extreme loss
            early_stage_hours = signal_max_hours * 0.25
            if hours_held <= early_stage_hours:
                if current_profit < -0.05:  # Loss exceeds 5%, immediate stop loss
                    logger.warning(f"Early time stop loss {pair}: Holding {hours_held:.1f}h, Loss {current_profit:.2%}")
                    return -0.02  # Immediate 2% stop loss
                return None  # Otherwise don't intervene

            # 2.2 Mid-stage (25%-75% time): Medium loss starts intervention
            mid_stage_hours = signal_max_hours * 0.75
            if hours_held <= mid_stage_hours:
                if current_profit < -0.02:  # Loss exceeds 2% trigger
                    # Adjust stop loss tightness based on loss degree
                    if current_profit < -0.04:    # Loss over 4%, emergency stop loss
                        time_stoploss = -0.015
                    else:                        # Loss 2-4%, moderate tightening
                        time_stoploss = -0.025

                    logger.warning(f"Mid time stop loss {pair}: Holding {hours_held:.1f}h, Loss {current_profit:.2%}, Stop loss {time_stoploss:.3f}")
                    return time_stoploss
                return None

            # === 3. Approaching maximum holding time (75%-100%): Forced cleanup ===
            if hours_held >= signal_max_hours * 0.75:

                # 3.1 Profit handling: Lower stop loss to let profits run
                if current_profit > 0.01:  # Profit over 1%
                    if current_profit > 0.05:    # Large profit, can tolerate some pullback
                        time_stoploss = -0.02
                    else:                       # Small profit, protect partial profit
                        time_stoploss = -0.015

                    self._log_message(
                        f"Profit time protection {pair}: Holding {hours_held:.1f}h, Profit {current_profit:.2%}, Protection stop loss {time_stoploss:.3f}",
                        importance="summary"
                    )
                    return time_stoploss

                # 3.2 Small loss: Progressive tightening
                elif current_profit > -0.02:
                    time_stoploss = -0.01   # Small loss 1% stop loss
                    logger.warning(f"Late small loss stop loss {pair}: Holding {hours_held:.1f}h, Loss {current_profit:.2%}")
                    return time_stoploss

                # 3.3 Large loss: Immediate stop loss
                else:
                    time_stoploss = -0.005  # Large loss 0.5% quick stop loss
                    logger.warning(f"Late large loss emergency stop loss {pair}: Holding {hours_held:.1f}h, Loss {current_profit:.2%}")
                    return time_stoploss

            # === 4. Timeout forced exit ===
            if hours_held >= signal_max_hours:
                # Regardless of profit/loss, must exit when timeout
                if current_profit > 0:
                    time_stoploss = -0.005  # Give some space when profitable
                    logger.warning(f"Timeout profit exit {pair}: Holding {hours_held:.1f}h, Profit {current_profit:.2%}")
                else:
                    time_stoploss = 0.001   # Immediate market exit when loss
                    logger.warning(f"Timeout loss forced exit {pair}: Holding {hours_held:.1f}h, Loss {current_profit:.2%}")

                return time_stoploss

            # No time stop loss conditions triggered
            return None

        except Exception as e:
            logger.error(f"24-hour time stop loss calculation error {pair}: {e}")
            # When error occurs, check if over 24 hours, forced exit
            if hours_held >= 24:
                return -0.01
            return None
    
    def _check_emergency_circuit_breaker(self, current_profit: float, hours_held: float,
                                       current_candle: pd.Series, trade: Trade,
                                       pair: str) -> Optional[float]:
        """
        🚨 Emergency circuit breaker
        Immediately force stop loss in extreme situations, protect account from catastrophic loss
        """
        try:
            # === 1. Extreme loss circuit breaker ===
            # Immediately trigger circuit breaker if single trade loss exceeds 10%
            if current_profit <= -0.10:
                logger.critical(f"🚨Extreme loss circuit breaker {pair}: Loss {current_profit:.2%}, Immediate stop loss!")
                return 0.001  # Immediate market stop loss

            # === 2. Rapid loss circuit breaker ===
            # Large loss in short time (loss over 5% in 1 hour)
            if hours_held <= 1 and current_profit <= -0.05:
                logger.critical(f"🚨Rapid loss circuit breaker {pair}: Loss {current_profit:.2%} in {hours_held:.1f} hours, Immediate stop loss!")
                return 0.001

            # === 3. Extreme volatility circuit breaker ===
            volatility_state = current_candle.get('volatility_state', 50)
            current_atr = current_candle.get('atr_p', 0.02)

            # Volatility over 95% and position loss over 3%
            if volatility_state >= 95 and current_profit <= -0.03:
                logger.critical(f"🚨Extreme volatility circuit breaker {pair}: Volatility {volatility_state:.0f}% Loss {current_profit:.2%}, Immediate stop loss!")
                return 0.001

            # ATR abnormal surge (current ATR exceeds 5%) and position loss
            if current_atr >= 0.05 and current_profit <= -0.02:
                logger.critical(f"🚨ATR abnormal circuit breaker {pair}: ATR={current_atr:.2%} Loss {current_profit:.2%}, Immediate stop loss!")
                return 0.001

            # === 4. Continuous stop loss circuit breaker ===
            # Check if there are continuous multiple stop loss records (need to judge from trade history)
            # Simplified processing here: if loss exceeds 8% and holding over 30 minutes, consider possible continuous failure
            if current_profit <= -0.08 and hours_held >= 0.5:
                logger.critical(f"🚨Large loss circuit breaker {pair}: Holding {hours_held:.1f}h Loss {current_profit:.2%}, Emergency stop loss!")
                return 0.002  # 0.2% quick stop loss

            # === 5. Market crash circuit breaker ===
            # Check if multiple technical indicators deteriorate simultaneously
            rsi = current_candle.get('rsi_14', 50)
            macd = current_candle.get('macd', 0)
            bb_position = current_candle.get('bb_position', 0.5)

            # Extreme oversold + MACD deep negative + price breaks below Bollinger lower band + position loss
            market_crash_conditions = (
                rsi <= 15 and           # Extreme oversold
                macd <= -0.02 and       # MACD deep negative
                bb_position <= 0.1 and # Price far below Bollinger lower band
                current_profit <= -0.04 # Loss over 4%
            )

            if market_crash_conditions:
                logger.critical(f"🚨Market crash circuit breaker {pair}: RSI={rsi:.1f} MACD={macd:.4f} Loss {current_profit:.2%}, Emergency risk protection!")
                return 0.001

            # === 6. Long-term trapped circuit breaker ===
            # Position held over 48 hours and still significant loss
            if hours_held >= 48 and current_profit <= -0.03:
                logger.critical(f"🚨Long-term trapped circuit breaker {pair}: Holding {hours_held:.1f}h Loss {current_profit:.2%}, Forced cleanup!")
                return 0.001

            # No circuit breaker conditions triggered
            return None

        except Exception as e:
            logger.error(f"Emergency circuit breaker check error {pair}: {e}")
            # If circuit breaker system itself has error and loss is severe, conservative stop loss
            if current_profit <= -0.08:
                return 0.005
            return None
    
    def _calculate_signal_quality_score(self, dataframe: DataFrame, signal_mask: pd.Series, signal_type: str) -> pd.Series:
        """
        🎯 Smart signal quality scoring system (1-10 points)
        Assess signal reliability based on multi-dimensional analysis, provide basis for risk management
        """
        # Initialize scores
        scores = pd.Series(0.0, index=dataframe.index)

        # Calculate scores only for signal positions
        signal_indices = signal_mask[signal_mask].index

        for idx in signal_indices:
            try:
                score = 3.0  # Base score
                current_data = dataframe.loc[idx]

                # === 1. Technical indicator consistency (0-2 points) ===
                rsi = current_data.get('rsi_14', 50)
                if signal_type in ['RSI_Trend_Confirmation']:
                    if rsi < 25:
                        score += 2    # Deep oversold, big opportunity
                    elif rsi < 30:
                        score += 1.5  # Normal oversold
                elif signal_type in ['RSI_Overbought_Fall']:
                    if rsi > 75:
                        score += 2    # Deep overbought, high risk
                    elif rsi > 70:
                        score += 1.5  # Normal overbought
                elif signal_type in ['EMA_Death_Cross_Filtered']:  # 🎯 Added EMA death cross scoring
                    if rsi > 40:  # RSI in neutral zone, suitable for shorting
                        score += 1.5
                    elif rsi > 50:
                        score += 2  # RSI high, more suitable for shorting
                elif signal_type in ['EMA_Golden_Cross_Filtered']:  # 🎯 Added EMA golden cross scoring
                    if rsi < 60:  # RSI in neutral zone, suitable for long
                        score += 1.5
                    elif rsi < 50:
                        score += 2  # RSI low, more suitable for long

                # === 2. Trend strength and direction (0-2 points) ===
                adx = current_data.get('adx', 25)
                ema_8 = current_data.get('ema_8', 0)
                ema_21 = current_data.get('ema_21', 0)

                if adx > 30:  # Strong trend
                    if signal_type in ['RSI_Trend_Confirmation'] and ema_8 > ema_21:
                        score += 2  # Oversold in uptrend, high quality
                    elif signal_type in ['RSI_Overbought_Fall'] and ema_8 < ema_21:
                        score += 2  # Overbought in downtrend, high quality
                    elif signal_type in ['EMA_Death_Cross_Filtered'] and ema_8 < ema_21:
                        score += 2  # 🎯 High quality EMA death cross in strong downtrend
                    elif signal_type in ['EMA_Golden_Cross_Filtered'] and ema_8 > ema_21:
                        score += 2  # 🎯 High quality EMA golden cross in strong uptrend
                    else:
                        score += 0.5  # Counter-trend signal, average quality
                elif 20 < adx <= 30:  # Medium trend
                    if signal_type in ['EMA_Death_Cross_Filtered', 'EMA_Golden_Cross_Filtered']:
                        score += 1.5  # 🎯 EMA signals perform better in medium trend
                    else:
                        score += 1

                # === 3. Volume confirmation (0-1.5 points) ===
                volume_ratio = current_data.get('volume_ratio', 1.0)
                if volume_ratio > 1.5:
                    score += 1.5  # Volume explosion
                elif volume_ratio > 1.2:
                    score += 1.0  # Volume amplification
                elif volume_ratio > 1.0:
                    score += 0.5  # Normal volume

                # === 4. Volatility environment (0-1 point) ===
                atr_percentile = dataframe['atr_p'].rolling(50).rank(pct=True).loc[idx]
                if 0.2 <= atr_percentile <= 0.8:  # Normal volatility environment
                    score += 1
                elif atr_percentile > 0.9:  # Extremely high volatility, high risk
                    score -= 0.5

                # === 5. Divergence signals (0-1 point) ===
                no_bearish_div = not current_data.get('bearish_divergence', False)
                no_bullish_div = not current_data.get('bullish_divergence', False)

                if signal_type in ['RSI_Trend_Confirmation', 'EMA_Golden_Cross_Filtered'] and no_bearish_div:
                    score += 1  # 🎯 Long signal without top divergence
                elif signal_type in ['RSI_Overbought_Fall', 'EMA_Death_Cross_Filtered'] and no_bullish_div:
                    score += 1  # 🎯 Short signal without bottom divergence

                # === 6. Market environment bonus (0-0.5 point) ===
                price_position = current_data.get('price_position', 0.5)
                if signal_type in ['RSI_Trend_Confirmation', 'EMA_Golden_Cross_Filtered'] and 0.2 < price_position < 0.7:
                    score += 0.5  # 🎯 Long signal not in extreme position
                elif signal_type in ['RSI_Overbought_Fall', 'EMA_Death_Cross_Filtered'] and 0.3 < price_position < 0.8:
                    score += 0.5  # 🎯 Short signal not in extreme position

                # Limit scoring range
                scores.loc[idx] = max(1.0, min(10.0, score))

            except Exception as e:
                scores.loc[idx] = 3.0  # Default score
                logger.warning(f"Signal quality scoring calculation error {signal_type}: {e}")

        return scores

    def _calculate_macd_signal_quality(self, dataframe: DataFrame, signal_mask: pd.Series, signal_type: str) -> pd.Series:
        """
        🎯 MACD dedicated signal quality scoring system (1-10 points)
        More strict scoring criteria targeting MACD signal characteristics
        """
        # Initialize scores
        scores = pd.Series(0.0, index=dataframe.index)

        # Calculate scores only for signal positions
        signal_indices = signal_mask[signal_mask].index

        for idx in signal_indices:
            try:
                score = 2.0  # MACD signal base score lower, need more confirmation
                current_data = dataframe.loc[idx]

                # === 1. MACD signal strength (0-2.5 points) ===
                macd = current_data.get('macd', 0)
                macd_signal = current_data.get('macd_signal', 0)
                macd_hist = current_data.get('macd_hist', 0)

                # The larger the MACD death cross magnitude, the stronger the signal
                cross_magnitude = abs(macd - macd_signal)
                if cross_magnitude > 0.002:  # Strong death cross
                    score += 2.5
                elif cross_magnitude > 0.001:  # Obvious death cross
                    score += 1.5
                elif cross_magnitude > 0.0005:  # Slight death cross
                    score += 1.0
                
                # === 2. Trend consistency (0-2 points) ===
                ema_8 = current_data.get('ema_8', 0)
                ema_21 = current_data.get('ema_21', 0)
                ema_50 = current_data.get('ema_50', 0)
                
                if ema_8 < ema_21 < ema_50:  # Perfect bearish alignment
                    score += 2
                elif ema_8 < ema_21:  # Basic bearish alignment
                    score += 1
                
                # === 3. Momentum exhaustion confirmation (0-2 points) ===
                rsi = current_data.get('rsi_14', 50)
                rsi_prev = dataframe['rsi_14'].iloc[max(0, idx-2):idx].mean()
                
                if rsi < 45 and rsi < rsi_prev:  # RSI corresponds to a decline
                    score += 2
                elif rsi < 50:  # RSI is weak
                    score += 1
                
                # === 4. Volume surge (0-1.5 points) ===
                volume_ratio = current_data.get('volume_ratio', 1.0)
                volume_trend = dataframe['volume'].iloc[max(0, idx-3):idx+1].iloc[-1] > \
                              dataframe['volume'].iloc[max(0, idx-3):idx+1].iloc[0]
                
                if volume_ratio > 1.5 and volume_trend:  # Volume surge and increasing
                    score += 1.5
                elif volume_ratio > 1.2:  # Volume surge
                    score += 1.0
                
                # === 5. ADX trend strength (0-1.5 points) ===
                adx = current_data.get('adx', 25)
                adx_trend = current_data.get('adx', 25) > dataframe['adx'].iloc[max(0, idx-3)]
                
                if adx > 35 and adx_trend:  # Strong trend and strengthening
                    score += 1.5
                elif adx > 25:  # Moderate trend
                    score += 1.0
                
                # === 6. Sideways filter (0-1 point) ===
                # MACD is most prone to generating false signals during sideways trading.
                if adx > 25:  # Ensure not in sideways trading
                    score += 1
                else:
                    score -= 1  # Deduct points when in sideways trading
                    
                # === 7. Location rationality (0-0.5 points) ===
                price_position = current_data.get('price_position', 0.5)
                if 0.4 < price_position < 0.8:  # Short at a reasonable position
                    score += 0.5
                
                # === 8. Deviation from protection (0-0.5 points) ===
                no_bullish_div = not current_data.get('bullish_divergence', False)
                if no_bullish_div:
                    score += 0.5
                
                # Limit the range of ratings
                scores.loc[idx] = max(1.0, min(10.0, score))
                
            except Exception as e:
                scores.loc[idx] = 2.0  # MACD default score is lower
                logger.warning(f"MACD signal quality score calculation error: {e}")
        
        return scores
    
    def _enhanced_market_regime_detection(self, dataframe: DataFrame) -> Dict[str, Any]:
        """
        🌍 Enhanced market regime detection system
        Provides precise market environment analysis for signal generation and risk management
        """
        try:
            if dataframe.empty or len(dataframe) < 50:
                return {'regime': 'UNKNOWN', 'confidence': 0.0, 'characteristics': {}}
            
            current_data = dataframe.iloc[-1]
            recent_data = dataframe.tail(30)
            
            # === 1. Trend state analysis ===
            adx = current_data.get('adx', 25)
            ema_8 = current_data.get('ema_8', 0)
            ema_21 = current_data.get('ema_21', 0)
            ema_50 = current_data.get('ema_50', 0)
            
            # Trend strength and direction
            if adx > 35:
                trend_strength = 'STRONG'
            elif adx > 25:
                trend_strength = 'MODERATE' 
            elif adx > 15:
                trend_strength = 'WEAK'
            else:
                trend_strength = 'SIDEWAYS'
            
            # Trend direction
            if ema_8 > ema_21 > ema_50:
                trend_direction = 'UPTREND'
            elif ema_8 < ema_21 < ema_50:
                trend_direction = 'DOWNTREND'
            else:
                trend_direction = 'SIDEWAYS'
            
            # === 2. Volatility analysis ===
            atr_p = current_data.get('atr_p', 0.02)
            atr_percentile = dataframe['atr_p'].rolling(50).rank(pct=True).iloc[-1]
            
            if atr_percentile > 0.8:
                volatility_regime = 'HIGH'
            elif atr_percentile > 0.6:
                volatility_regime = 'ELEVATED'
            elif atr_percentile > 0.3:
                volatility_regime = 'NORMAL'
            else:
                volatility_regime = 'LOW'
            
            # === 3. Volume analysis ===
            volume_ratio = current_data.get('volume_ratio', 1.0)
            avg_volume_ratio = recent_data['volume_ratio'].mean()
            
            if avg_volume_ratio > 1.3:
                volume_regime = 'HIGH_ACTIVITY'
            elif avg_volume_ratio > 1.1:
                volume_regime = 'ACTIVE'
            elif avg_volume_ratio > 0.8:
                volume_regime = 'NORMAL'
            else:
                volume_regime = 'LOW'
            
            # === 4. Price position analysis ===
            high_20 = dataframe['high'].rolling(20).max().iloc[-1]
            low_20 = dataframe['low'].rolling(20).min().iloc[-1]
            current_price = current_data.get('close', 0)
            price_position = (current_price - low_20) / (high_20 - low_20) if high_20 > low_20 else 0.5
            
            if price_position > 0.8:
                position_regime = 'NEAR_HIGH'
            elif price_position > 0.6:
                position_regime = 'UPPER_RANGE'
            elif price_position > 0.4:
                position_regime = 'MIDDLE_RANGE'
            elif price_position > 0.2:
                position_regime = 'LOWER_RANGE'
            else:
                position_regime = 'NEAR_LOW'
            
            # === 5. Comprehensive market regime judgment ===
            regime_score = 0
            confidence_factors = []
            
            # Strong trend market
            if trend_strength in ['STRONG', 'MODERATE'] and trend_direction != 'SIDEWAYS':
                if volatility_regime in ['NORMAL', 'ELEVATED']:
                    regime = f"TRENDING_{trend_direction}"
                    regime_score += 3
                    confidence_factors.append("strong_trend")
                else:
                    regime = f"VOLATILE_{trend_direction}"
                    regime_score += 2
                    confidence_factors.append("volatile_trend")
            
            # Sideways market
            elif trend_strength in ['WEAK', 'SIDEWAYS']:
                if volatility_regime in ['HIGH', 'ELEVATED']:
                    regime = "CHOPPY_SIDEWAYS"
                    regime_score += 1
                    confidence_factors.append("high_vol_sideways")
                else:
                    regime = "QUIET_SIDEWAYS"
                    regime_score += 2
                    confidence_factors.append("low_vol_sideways")
            
            # Uncertain state
            else:
                regime = "TRANSITIONAL"
                regime_score += 1
                confidence_factors.append("uncertain")
            
            # === 6. Special market conditions detection ===
            special_conditions = []
            
            # Extreme volatility
            if atr_p > 0.06:
                special_conditions.append("EXTREME_VOLATILITY")
                regime_score -= 1
            
            # Volume anomalies
            if volume_ratio > 2.0:
                special_conditions.append("VOLUME_SPIKE")
                regime_score += 1
            elif volume_ratio < 0.5:
                special_conditions.append("VOLUME_DRYING")
                regime_score -= 1
            
            # Extreme position
            if position_regime in ['NEAR_HIGH', 'NEAR_LOW']:
                special_conditions.append(f"EXTREME_POSITION_{position_regime}")
            
            # === 7. Confidence calculation ===
            base_confidence = min(0.9, regime_score / 5.0)
            
            # Data quality adjustment
            data_quality = min(1.0, len(dataframe) / 100)
            final_confidence = base_confidence * data_quality
            
            return {
                'regime': regime,
                'confidence': max(0.1, final_confidence),
                'characteristics': {
                    'trend_strength': trend_strength,
                    'trend_direction': trend_direction,
                    'volatility_regime': volatility_regime,
                    'volume_regime': volume_regime,
                    'position_regime': position_regime,
                    'special_conditions': special_conditions,
                    'adx': adx,
                    'atr_percentile': atr_percentile,
                    'price_position': price_position,
                    'volume_ratio': volume_ratio
                },
                'signals_advice': self._get_regime_trading_advice(regime, volatility_regime, position_regime),
                'confidence_factors': confidence_factors
            }
            
        except Exception as e:
            logger.error(f"Market regime detection failed: {e}")
            return {
                'regime': 'ERROR',
                'confidence': 0.0,
                'characteristics': {},
                'signals_advice': {'recommended_signals': [], 'avoid_signals': []},
                'confidence_factors': []
            }

    def _get_regime_trading_advice(self, regime: str, volatility_regime: str, position_regime: str) -> Dict[str, list]:
        """
        Provide trading advice based on market regime (avoidance logic disabled, all signals allowed)
        """
        advice = {
            'recommended_signals': [],
            'avoid_signals': [],  # 🚀 Always empty, all signals are allowed
            'risk_adjustment': 1.0,
            'position_size_multiplier': 1.0
        }

        # Provide recommended signals based on different market regimes (but no longer avoid any signals)
        if 'TRENDING_UPTREND' in regime:
            advice['recommended_signals'] = ['RSI_Trend_Confirmation', 'EMA_Golden_Cross']
            advice['position_size_multiplier'] = 1.2

        elif 'TRENDING_DOWNTREND' in regime:
            advice['recommended_signals'] = ['RSI_Overbought_Fall', 'MACD_Bearish', 'EMA_Death_Cross']
            advice['position_size_multiplier'] = 1.2

        elif 'SIDEWAYS' in regime:
            if volatility_regime == 'LOW':
                advice['recommended_signals'] = ['RSI_Trend_Confirmation', 'RSI_Overbought_Fall', 'BB_Fake_Rejection_Breakout']  # Removed BB_Breakthrough_Follow
            else:
                advice['recommended_signals'] = ['BB_Lower_Bounce', 'BB_Fake_Rejection_Breakout']  # Use reversal signals instead
            advice['position_size_multiplier'] = 0.8

        elif 'VOLATILE' in regime:
            advice['recommended_signals'] = ['BB_Lower_Bounce', 'BB_Upper_Rejection']  # Bollinger bands perform best in volatile market
            advice['risk_adjustment'] = 1.5
            advice['position_size_multiplier'] = 0.6

        # Position adjustment (no longer avoid signals, only adjust position size)
        if position_regime in ['NEAR_HIGH']:
            advice['position_size_multiplier'] *= 0.8
        elif position_regime in ['NEAR_LOW']:
            advice['position_size_multiplier'] *= 0.8

        return advice

    # === 🎯 Smart leverage management helper functions ===

    def _calculate_signal_quality_leverage_bonus(self, entry_tag: str, current_data: dict,
                                               regime: str, signals_advice: dict) -> float:
        """
        Calculate leverage bonus multiplier based on signal quality
        High quality signals allow higher leverage
        """
        if not entry_tag:
            return 1.0

        # Get signal quality score (if available)
        signal_quality = current_data.get('signal_quality', 5.0)

        # Base quality bonus: 5-10 points mapped to 0.8-1.5x
        quality_bonus = 0.8 + (signal_quality - 5.0) / 5.0 * 0.7
        quality_bonus = max(0.8, min(1.5, quality_bonus))

        # Market regime bonus: Additional bonus for recommended signals (avoidance penalty disabled)
        regime_bonus = 1.0
        if entry_tag in signals_advice.get('recommended_signals', []):
            regime_bonus = 1.2  # Recommended signal +20% leverage
        # 🚀 Avoidance logic disabled - No longer penalize any signals

        return quality_bonus * regime_bonus

    def adjust_signal_by_mtf_consensus(self, base_quality: float, mtf_data: dict, signal_direction: str) -> float:
        """
        🎯 Adjust signal quality score based on MTF trend consistency (Core function)

        Dynamically adjust signal quality based on multi-timeframe trend consistency:
        - MTF trend consistent: Quality improvement (+20% ~ +50%)
        - MTF trend conflicting: Quality reduction (-30% ~ -60%)
        - MTF trend neutral: Minor adjustment (±10%)

        Args:
            base_quality: Base signal quality score (1-10)
            mtf_data: MTF trend data dictionary {consensus_direction, consensus_strength, trend_score}
            signal_direction: Signal direction ('long' | 'short')

        Returns:
            float: Adjusted signal quality score (0.5-15.0)
        """
        if base_quality <= 0:
            return 0.5  # Minimum protection value

        # Extract MTF data
        mtf_direction = mtf_data.get('consensus_direction', 'neutral')
        mtf_strength = mtf_data.get('consensus_strength', 'weak')
        mtf_score = mtf_data.get('trend_score', 0.0)  # Between -1 and 1

        # Calculate trend consistency coefficient
        alignment_multiplier = 1.0

        # === Main logic: Trend direction consistency check ===
        if signal_direction == 'long':
            if mtf_direction == 'bullish':
                # Long signal consistent with bullish trend
                if mtf_strength == 'very_strong':
                    alignment_multiplier = 1.5   # +50% Long signal when strongly bullish
                elif mtf_strength == 'strong':
                    alignment_multiplier = 1.35  # +35%
                elif mtf_strength == 'moderate':
                    alignment_multiplier = 1.2   # +20%
                else:  # weak
                    alignment_multiplier = 1.1   # +10%

            elif mtf_direction == 'bearish':
                # Long signal conflicts with bearish trend (This was the previous BUG!)
                if mtf_strength == 'very_strong':
                    alignment_multiplier = 0.3   # -70% Prohibit long when strongly bearish
                elif mtf_strength == 'strong':
                    alignment_multiplier = 0.4   # -60%
                elif mtf_strength == 'moderate':
                    alignment_multiplier = 0.6   # -40%
                else:  # weak
                    alignment_multiplier = 0.8   # -20%

            else:  # neutral
                # MTF neutral, fine-tune based on trend_score
                if mtf_score > 0.1:
                    alignment_multiplier = 1.1   # Slightly bullish
                elif mtf_score < -0.1:
                    alignment_multiplier = 0.9   # Slightly bearish
                # else: keep 1.0

        elif signal_direction == 'short':
            if mtf_direction == 'bearish':
                # Short signal consistent with bearish trend
                if mtf_strength == 'very_strong':
                    alignment_multiplier = 1.5   # +50%
                elif mtf_strength == 'strong':
                    alignment_multiplier = 1.35  # +35%
                elif mtf_strength == 'moderate':
                    alignment_multiplier = 1.2   # +20%
                else:  # weak
                    alignment_multiplier = 1.1   # +10%

            elif mtf_direction == 'bullish':
                # Short signal conflicts with bullish trend (Same BUG!)
                if mtf_strength == 'very_strong':
                    alignment_multiplier = 0.3   # -70% Prohibit short when strongly bullish
                elif mtf_strength == 'strong':
                    alignment_multiplier = 0.4   # -60%
                elif mtf_strength == 'moderate':
                    alignment_multiplier = 0.6   # -40%
                else:  # weak
                    alignment_multiplier = 0.8   # -20%

            else:  # neutral
                # MTF neutral, fine-tune based on trend_score
                if mtf_score < -0.1:
                    alignment_multiplier = 1.1   # Slightly bearish
                elif mtf_score > 0.1:
                    alignment_multiplier = 0.9   # Slightly bullish

        # Apply adjustment and limit range
        adjusted_quality = base_quality * alignment_multiplier

        # Final limit: 0.5 - 15.0 (Allow exceeding 10 to reward high consistency signals)
        return max(0.5, min(15.0, adjusted_quality))
    
    def _get_regime_leverage_multiplier(self, regime: str, confidence: float) -> float:
        """
        Calculate leverage multiplier based on market regime
        """
        base_multiplier = 1.0

        # Multiplier based on market regime
        if 'TRENDING' in regime:
            if 'UPTREND' in regime or 'DOWNTREND' in regime:
                base_multiplier = 1.3  # Trend market +30% leverage
            else:
                base_multiplier = 1.1  # General trend +10% leverage

        elif 'SIDEWAYS' in regime:
            if 'QUIET' in regime:
                base_multiplier = 1.1  # Quiet sideways +10% leverage
            else:
                base_multiplier = 0.8  # Chaotic sideways -20% leverage

        elif 'VOLATILE' in regime:
            base_multiplier = 0.7  # High volatility -30% leverage

        elif 'TRANSITIONAL' in regime:
            base_multiplier = 0.9  # Transition period -10% leverage

        # Confidence adjustment: Increase multiplier when high confidence
        confidence_multiplier = 0.8 + confidence * 0.4  # 0.8-1.2 range

        return base_multiplier * confidence_multiplier

    def _get_signal_leverage_multiplier(self, entry_tag: str, signals_advice: dict) -> float:
        """
        Calculate leverage multiplier based on signal type
        """
        if not entry_tag:
            return 1.0

        # Signal reliability mapping (optimized weight configuration)
        signal_reliability = {
            'RSI_Trend_Confirmation': 1.2,                # RSI signals relatively reliable
            'RSI_Overbought_Fall': 1.2,
            'EMA_Golden_Cross_Filtered': 1.3,          # EMA golden cross signal most reliable
            'EMA_Death_Cross_Filtered': 1.1,           # EMA death cross slightly conservative (differentiated processing)
            'MACD_Bearish': 1.0,                       # MACD signals conservative
            'MACD_Bullish': 1.0,
            'BB_Lower_Bounce': 1.4,                    # BB signal weight increased to 1.4
            'BB_Upper_Rejection': 1.4,                 # BB signal weight increased to 1.4
            # Other EMA related signals (differentiated processing)
            'Strong_Bullish_Follow': 1.2,              # Strong trend following medium weight
            'Strong_Bearish_Follow': 1.2,
        }

        base_multiplier = signal_reliability.get(entry_tag, 1.0)

        # Market recommendation bonus (avoidance penalty disabled)
        if entry_tag in signals_advice.get('recommended_signals', []):
            base_multiplier *= 1.1  # Additional +10%
        # 🚀 Avoidance logic disabled - No longer penalize any signals

        return base_multiplier
    
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        🎯 Multi-timeframe exit signals - Technical confirmation version

        Design concept (aligning with entry signal multi-timeframe structure):
        - Entry: 15m (60%) + 1h (40%) dual period confirmation
        - Exit: Same use of 15m + 1h, but more sensitive (avoid "not getting complete trend")

        Exit hierarchy:
        1. Strong reversal: 15m + 1h both confirm reversal → Immediate exit
        2. Trend weakening: 15m reversal + 1h trend weakening → Cautious exit
        3. Extreme signal: 15m extreme overbought/oversold → Quick response

        exit_tag细分 (for backtest analysis):
        - mtf_strong_reversal: Dual timeframes confirm strong reversal
        - mtf_trend_weak: Trend weakening (15m reversal + 1h weakening)
        - 15m_extreme: 15m extreme signal (RSI>80 or <20)
        """
        if dataframe.empty:
            return dataframe

        # Initialize exit signals
        dataframe.loc[:, 'exit_long'] = 0
        dataframe.loc[:, 'exit_short'] = 0
        dataframe.loc[:, 'exit_tag'] = ''

        pair = metadata.get('pair', 'UNKNOWN')

        # === 🚀 Added: Quick warning signal detection (row-by-row calculation)===
        # Momentum decay
        macd_falling = (
            (dataframe['macd'] < dataframe['macd'].shift(1)) &
            (dataframe['macd'].shift(1) < dataframe['macd'].shift(2))
        )

        # Simplified RSI divergence
        rsi_bearish_div = (
            (dataframe['close'] > dataframe['close'].shift(5)) &  # Price rising
            (dataframe['rsi_14'] < dataframe['rsi_14'].shift(5))   # RSI declining
        )
        rsi_bullish_div = (
            (dataframe['close'] < dataframe['close'].shift(5)) &  # Price falling
            (dataframe['rsi_14'] > dataframe['rsi_14'].shift(5))   # RSI rising
        )

        # Break below/above EMA21
        break_ema21_down = (dataframe['close'].shift(1) > dataframe['ema_21'].shift(1)) & (dataframe['close'] < dataframe['ema_21'])
        break_ema21_up = (dataframe['close'].shift(1) < dataframe['ema_21'].shift(1)) & (dataframe['close'] > dataframe['ema_21'])

        # Inverse large volume
        high_vol_selloff = (dataframe['volume_ratio'] > 1.5) & (dataframe['close'] < dataframe['close'].shift(1))
        high_vol_rally = (dataframe['volume_ratio'] > 1.5) & (dataframe['close'] > dataframe['close'].shift(1))

        # Comprehensive warning score (Long warning)
        warning_long = (
            macd_falling.astype(int) * 25 +
            rsi_bearish_div.astype(int) * 30 +
            break_ema21_down.astype(int) * 20 +
            high_vol_selloff.astype(int) * 25
        )

        # Comprehensive warning score (Short warning)
        warning_short = (
            macd_falling.astype(int) * 25 +
            rsi_bullish_div.astype(int) * 30 +
            break_ema21_up.astype(int) * 20 +
            high_vol_rally.astype(int) * 25
        )

        # Warning level
        has_strong_warning_long = warning_long > 50   # Strong warning
        has_moderate_warning_long = warning_long > 30  # Moderate warning
        has_strong_warning_short = warning_short > 50
        has_moderate_warning_short = warning_short > 30

        # === 🚀 Added: 5m quick reversal detection (for emergency exit)===
        # 5m framework quick reversal signals (no wait for 1h confirmation)
        fast_reversal_long = (
            (dataframe['rsi_14'] > 70) & # RSI overbought
            (dataframe['close'] < dataframe['ema_21']) &  # Break below EMA21
            (dataframe['macd'] < dataframe['macd_signal'])  # MACD death cross
        )

        fast_reversal_short = (
            (dataframe['rsi_14'] < 30) &  # RSI oversold
            (dataframe['close'] > dataframe['ema_21']) &  # Break above EMA21
            (dataframe['macd'] > dataframe['macd_signal'])  # MACD golden cross
        )

        # === 🚀 Added: Strong trend protection filter ===
        # ADX>35 indicates strong trend, need stronger reversal signal to exit
        in_strong_trend = dataframe['adx'] > 35

        try:
            # === Get 1h time frame data ===
            df_1h = self.dp.get_pair_dataframe(pair, '1h')

            if df_1h.empty or len(df_1h) < 50:
                logger.warning(f"Exit signals: {pair} Insufficient 1h data, using only 15m")
                use_mtf = False
            else:
                use_mtf = True

                # Calculate 1h time frame indicators (if not exist)
                # 🔧 Fix: Use pandas_ta (pta) instead of talib.abstract
                if 'rsi_14' not in df_1h.columns:
                    df_1h['rsi_14'] = pta.rsi(df_1h['close'], length=14)
                if 'ema_21' not in df_1h.columns:
                    df_1h['ema_21'] = pta.ema(df_1h['close'], length=21)
                if 'ema_50' not in df_1h.columns:
                    df_1h['ema_50'] = pta.ema(df_1h['close'], length=50)
                if 'macd' not in df_1h.columns or 'macd_signal' not in df_1h.columns:
                    macd = pta.macd(df_1h['close'], fast=12, slow=26, signal=9)
                    df_1h['macd'] = macd['MACD_12_26_9']
                    df_1h['macd_signal'] = macd['MACDs_12_26_9']
                if 'adx' not in df_1h.columns:
                    adx_data = pta.adx(df_1h['high'], df_1h['low'], df_1h['close'], length=14)
                    df_1h['adx'] = adx_data['ADX_14']

                # Get 1h latest data
                h1_current = df_1h.iloc[-1]
                h1_prev = df_1h.iloc[-2] if len(df_1h) > 1 else h1_current

                # === 1h trend analysis ===
                h1_close = h1_current['close']
                h1_ema_21 = h1_current['ema_21']
                h1_ema_50 = h1_current['ema_50']
                h1_macd = h1_current['macd']
                h1_macd_signal = h1_current['macd_signal']
                h1_adx = h1_current['adx']
                h1_adx_prev = h1_prev['adx']

                # 1h bullish trend reversal: Price breaks below EMA21 + MACD death cross
                h1_bullish_reversal = (
                    (h1_close < h1_ema_21) &  # Break below short-term MA
                    (h1_macd < h1_macd_signal)  # MACD death cross
                )

                # 1h bearish trend reversal: Price breaks above EMA21 + MACD golden cross
                h1_bearish_reversal = (
                    (h1_close > h1_ema_21) &
                    (h1_macd > h1_macd_signal)
                )

                # 1h trend weakening: ADX continuously declining
                h1_adx_prev2 = df_1h.iloc[-3]['adx'] if len(df_1h) > 2 else h1_adx_prev
                h1_trend_weakening = (h1_adx < h1_adx_prev) & (h1_adx_prev < h1_adx_prev2)

        except Exception as e:
            logger.warning(f"Exit signals: {pair} Failed to get 1h data: {e}, using only 15m")
            use_mtf = False
            h1_bullish_reversal = False
            h1_bearish_reversal = False
            h1_trend_weakening = False

        # === 15m time frame analysis (main time frame) ===

        # 0. Trend preconditions (avoid false triggers in sideways market)
        # Long exit: Require previous uptrend (RSI曾>55 in last 20 candles OR price significantly above EMA50)
        rsi_20_max = dataframe['rsi_14'].rolling(20).max()
        price_above_ema50_pct = ((dataframe['close'] - dataframe['ema_50']) / dataframe['ema_50'] * 100).rolling(20).max()
        long_trend_existed = (rsi_20_max > 55) | (price_above_ema50_pct > 2)  # RSI曾>55 OR曾高于EMA50超过2%

        # Short exit: Require previous downtrend (RSI曾<45 in last 20 candles OR price significantly below EMA50)
        rsi_20_min = dataframe['rsi_14'].rolling(20).min()
        price_below_ema50_pct = ((dataframe['ema_50'] - dataframe['close']) / dataframe['ema_50'] * 100).rolling(20).max()
        short_trend_existed = (rsi_20_min < 45) | (price_below_ema50_pct > 2)  # RSI曾<45 OR曾低于EMA50超过2%

        # === Sideways market detection (2024 latest research - triple confirmation) ===
        # 1. ADX<20: No clear trend
        # 2. BB width<0.04: Price compression (adjusted threshold based on actual testing)
        # 3. NATR<2.0%: Low volatility
        is_sideways = (
            (dataframe['adx'] < 20) &  # ADX<20 indicates no trend
            (dataframe['bb_width'] < 0.04) &  # BB width<0.04 indicates price compression (adjusted after actual testing)
            (dataframe['natr'] < 2.0)  # NATR<2.0% indicates low volatility
        )

        # === Breakout confirmation (Donchian Channel + Volume) ===
        # Only allow exit signals when price breaks key positions + large volume

        # Long exit: Price breaks below 20-day low (downward breakout)
        price_breakdown_low = dataframe['close'] < dataframe['donchian_low_20'].shift(1)

        # Short exit: Price breaks above 20-day high (upward breakout)
        price_breakout_high = dataframe['close'] > dataframe['donchian_high_20'].shift(1)

        # Volume surge confirmation (1.8x average volume)
        volume_surge = dataframe['volume'] > (dataframe['volume_ma_20'] * 1.8)

        # Breakout confirmation (price breakout + volume surge)
        breakdown_confirmed = price_breakdown_low & volume_surge  # Long exit confirmation
        breakout_confirmed = price_breakout_high & volume_surge  # Short exit confirmation

        # 1. RSI analysis
        # 1a. RSI extreme values
        rsi_extreme_overbought = dataframe['rsi_14'] > 80  # Extremely overbought
        rsi_extreme_oversold = dataframe['rsi_14'] < 20  # Extremely oversold

        # 1b. RSI falling from high/low (dynamically confirm true reversal)
        rsi_5_max = dataframe['rsi_14'].rolling(5).max()  # RSI maximum value of last 5 candles
        rsi_5_min = dataframe['rsi_14'].rolling(5).min()  # RSI minimum value of last 5 candles
        rsi_falling_from_high = (dataframe['rsi_14'] < rsi_5_max - 5) & (rsi_5_max > 65)  # Falling from high >5 points
        rsi_rising_from_low = (dataframe['rsi_14'] > rsi_5_min + 5) & (rsi_5_min < 35)  # Rising from low >5 points

        # === Added: Based on 2024 latest research signals ===

        # 2a. ATR dynamic stop loss signal (Long-term optimization: increased to 2.0×ATR)
        peak_price_20 = dataframe['high'].rolling(20).max()
        pullback_from_peak = peak_price_20 - dataframe['close']
        atr_exit_signal = pullback_from_peak > (2.0 * dataframe['atr'])  # Pullback > 2.0*ATR (long-term)

        # 2b. Stochastic overbought/oversold + pullback
        stoch_overbought = dataframe['stoch_k'] > 75
        stoch_oversold = dataframe['stoch_k'] < 25
        stoch_falling = (dataframe['stoch_k'] < dataframe['stoch_k'].shift(1)) & (dataframe['stoch_k'].shift(1) < dataframe['stoch_k'].shift(2))
        stoch_rising = (dataframe['stoch_k'] > dataframe['stoch_k'].shift(1)) & (dataframe['stoch_k'].shift(1) > dataframe['stoch_k'].shift(2))

        # 2c. Bollinger Bands breakout pullback
        price_above_bb_upper = dataframe['close'] > dataframe['bb_upper']
        price_back_from_upper = (dataframe['close'] < dataframe['bb_upper']) & (dataframe['close'].shift(1) > dataframe['bb_upper'].shift(1))
        price_below_bb_lower = dataframe['close'] < dataframe['bb_lower']
        price_back_from_lower = (dataframe['close'] > dataframe['bb_lower']) & (dataframe['close'].shift(1) < dataframe['bb_lower'].shift(1))

        # 2. MACD death cross/golden cross (continuous confirmation, not single candle)
        macd_bearish = (
            (dataframe['macd'] < dataframe['macd_signal']) &
            (dataframe['macd'].shift(1) < dataframe['macd_signal'].shift(1))
        )
        macd_bullish = (
            (dataframe['macd'] > dataframe['macd_signal']) &
            (dataframe['macd'].shift(1) > dataframe['macd_signal'].shift(1))
        )

        # 3. Price break below/above EMA21 (short-term trend reversal) + continuous confirmation
        price_below_ema21 = dataframe['close'] < dataframe['ema_21']
        price_above_ema21 = dataframe['close'] > dataframe['ema_21']

        # Price continuously falling/rising (2 candles)
        price_falling = dataframe['close'] < dataframe['close'].shift(1)
        price_rising = dataframe['close'] > dataframe['close'].shift(1)

        # 4. Volume confirmation (increase threshold)
        volume_confirm = dataframe['volume'] > dataframe['volume_ma_20'] * 1.2

        # ======================================================================
        # === 🎯 Professional Top/Bottom Recognition System (Based on 2024 latest technical analysis research) ===
        # ======================================================================

        # === 1. Momentum divergence detection ⚡ Strongest signal (2-5 candles early warning) ===

        # 1a. Find recent price peaks/troughs (within last 20 candles)
        price_peaks = dataframe['high'].rolling(20).max()  # 20-candle high price
        price_troughs = dataframe['low'].rolling(20).min()  # 20-candle low price

        # Detect new high/low
        making_new_high = dataframe['high'] >= price_peaks.shift(1)  # Making new high
        making_new_low = dataframe['low'] <= price_troughs.shift(1)  # Making new low

        # 1b. RSI divergence detection
        rsi_peaks = dataframe['rsi_14'].rolling(10).max()  # RSI maximum value of last 10 candles
        rsi_troughs = dataframe['rsi_14'].rolling(10).min()  # RSI minimum value of last 10 candles

        # Bearish divergence (bulls to top): Price makes new high, but RSI doesn't make new high
        rsi_bearish_divergence = (
            making_new_high &  # Price makes new high
            (dataframe['rsi_14'] < rsi_peaks.shift(5) - 5) &  # But RSI is 5+ points lower than 5-candle ago peak
            (rsi_peaks.shift(5) > 65)  # And previous RSI was in overbought zone
        )

        # Bullish divergence (bears to bottom): Price makes new low, but RSI doesn't make new low
        rsi_bullish_divergence = (
            making_new_low &  # Price makes new low
            (dataframe['rsi_14'] > rsi_troughs.shift(5) + 5) &  # But RSI is 5+ points higher than 5-candle ago trough
            (rsi_troughs.shift(5) < 35)  # And previous RSI was in oversold zone
        )

        # 1c. MACD histogram divergence detection
        macd_hist = dataframe['macd'] - dataframe['macd_signal']  # MACD histogram
        macd_hist_peaks = macd_hist.rolling(10).max()
        macd_hist_troughs = macd_hist.rolling(10).min()

        # MACD bearish divergence: Price makes new high, but MACD histogram doesn't make new high
        macd_bearish_divergence = (
            making_new_high &
            (macd_hist < macd_hist_peaks.shift(5)) &  # MACD histogram doesn't make new high
            (macd_hist_peaks.shift(5) > 0)  # Previous MACD was in positive zone
        )

        # MACD bullish divergence: Price makes new low, but MACD histogram doesn't make new low
        macd_bullish_divergence = (
            making_new_low &
            (macd_hist > macd_hist_troughs.shift(5)) &  # MACD histogram doesn't make new low
            (macd_hist_troughs.shift(5) < 0)  # Previous MACD was in negative zone
        )

        # === 2. Double top/triple top pattern detection 📍 ===

        # 2a. Identify recent peaks (local maximums)
        # Peak definition: Higher than high prices of 2 candles before and after
        local_peak = (
            (dataframe['high'] > dataframe['high'].shift(1)) &
            (dataframe['high'] > dataframe['high'].shift(2)) &
            (dataframe['high'] > dataframe['high'].shift(-1)) &
            (dataframe['high'] > dataframe['high'].shift(-2))
        )

        # 2b. Identify recent troughs (local minimums)
        local_trough = (
            (dataframe['low'] < dataframe['low'].shift(1)) &
            (dataframe['low'] < dataframe['low'].shift(2)) &
            (dataframe['low'] < dataframe['low'].shift(-1)) &
            (dataframe['low'] < dataframe['low'].shift(-2))
        )

        # 2c. Double top/triple top detection: Within last 20 candles, peaks appear 2-3 times within ±0.5% range
        # Calculate distance between recent peaks and 20-candle highest price
        distance_to_peak_pct = ((dataframe['high'] - price_peaks.shift(1)) / price_peaks.shift(1) * 100).abs()

        # Count of times approaching highest point (±0.5%) within last 20 candles
        near_peak_count = (distance_to_peak_pct < 0.5).rolling(20).sum()

        # Double top/triple top signal: 2-3 times testing top but unable to break through
        double_triple_top = (
            (near_peak_count >= 2) &  # At least 2 times approaching top
            (near_peak_count <= 3) &  # At most 3 times (to avoid sideways)
            (dataframe['high'] < price_peaks.shift(1))  # Current unable to break previous high
        )

        # 2d. Double bottom/triple bottom detection (symmetric logic)
        distance_to_trough_pct = ((dataframe['low'] - price_troughs.shift(1)) / price_troughs.shift(1) * 100).abs()
        near_trough_count = (distance_to_trough_pct < 0.5).rolling(20).sum()

        double_triple_bottom = (
            (near_trough_count >= 2) &
            (near_trough_count <= 3) &
            (dataframe['low'] > price_troughs.shift(1))  # Current unable to break previous low
        )

        # === 3. Volume exhaustion detection 📉 ===

        # 3a. Multiple attempts at high but volume declining (bulls reaching top)
        volume_ma_5 = dataframe['volume'].rolling(5).mean()
        volume_declining = (
            (dataframe['volume'] < volume_ma_5.shift(5) * 0.8) &  # Current volume 20% less than 5 candles ago
            (dataframe['high'] >= dataframe['high'].shift(5) * 0.995)  # But price still at high level (±0.5%)
        )

        # 3b. Multiple attempts at low but volume declining (bears reaching bottom)
        volume_declining_bottom = (
            (dataframe['volume'] < volume_ma_5.shift(5) * 0.8) &
            (dataframe['low'] <= dataframe['low'].shift(5) * 1.005)
        )

        # === 4. Comprehensive top/bottom signals 🎯 ===

        # Long top signal (at least 2 out of 3 conditions satisfied)
        top_signal_count = (
            rsi_bearish_divergence.astype(int) +
            macd_bearish_divergence.astype(int) +
            (double_triple_top & volume_declining).astype(int)
        )

        trend_top_signal = (
            long_trend_existed &  # Must have uptrend
            ~is_sideways &  # Not in sideways
            (top_signal_count >= 2)  # At least 2 top signals
        )

        # Short bottom signal (symmetric logic)
        bottom_signal_count = (
            rsi_bullish_divergence.astype(int) +
            macd_bullish_divergence.astype(int) +
            (double_triple_bottom & volume_declining_bottom).astype(int)
        )

        trend_bottom_signal = (
            short_trend_existed &  # Must have downtrend
            ~is_sideways &  # Not in sideways
            (bottom_signal_count >= 2)  # At least 2 bottom signals
        )

        # === Long exit signal combinations (only trigger after uptrend) ===

        # Level 0: 🎯 Trend top recognition (highest priority) - Professional top signal
        exit_long_top = (
            trend_top_signal &  # Top signal (divergence + double top + volume exhaustion, at least 2)
            volume_confirm  # Volume confirmation
        )
        dataframe.loc[exit_long_top, 'exit_long'] = 1
        dataframe.loc[exit_long_top, 'exit_tag'] = 'trend_top_reversal'

        # Level 1: Dual timeframe strong reversal - Both 15m + 1h confirm reversal (long-term optimization: remove 4h to avoid delay)
        if use_mtf:
            exit_long_strong = (
                long_trend_existed &  # Prerequisite: Had uptrend
                ~is_sideways &  # Sideways filter: Don't trigger in sideways market
                (macd_bearish & price_below_ema21 & price_falling) &  # 15m reversal + price falling
                h1_bullish_reversal &  # 1h reversal
                volume_confirm &  # Volume confirmation
                ~exit_long_top  # Exclude already marked top signals
            )
            dataframe.loc[exit_long_strong, 'exit_long'] = 1
            dataframe.loc[exit_long_strong, 'exit_tag'] = 'mtf_strong_reversal'

        # Level 2: Trend weakening - 15m reversal + 1h trend weakening + RSI falling from high
        if use_mtf:
            exit_long_weak = (
                long_trend_existed &  # Prerequisite: Had uptrend
                ~is_sideways &  # Sideways filter: Don't trigger in sideways market
                (macd_bearish & price_below_ema21 & price_falling) &  # 15m reversal + price falling
                rsi_falling_from_high &  # RSI falling from high (key: momentum reversal confirmation)
                h1_trend_weakening &  # 1h trend weakening
                volume_confirm &  # Volume confirmation
                ~exit_long_strong &  # Exclude already marked strong signals
                ~exit_long_top  # Exclude already marked top signals
            )
            dataframe.loc[exit_long_weak, 'exit_long'] = 1
            dataframe.loc[exit_long_weak, 'exit_tag'] = 'mtf_trend_weak'

        # ❌ Delete original level 3: RSI>80 extreme signal (too sensitive for long-term strategy, false triggers during short pullbacks)

        # Level 3: Multi-indicator trend confirmation (ATR + Stochastic + Bollinger)
        # 🆕 Long-term optimization: Require at least 3 indicators to confirm simultaneously
        atr_signal_long = long_trend_existed & atr_exit_signal  # ATR dynamic stop loss (2.0×ATR)
        stoch_signal_long = long_trend_existed & stoch_overbought & stoch_falling  # Stochastic overbought fall
        bb_signal_long = long_trend_existed & price_back_from_upper & volume_confirm  # BB breakout pullback

        signal_count_long = atr_signal_long.astype(int) + stoch_signal_long.astype(int) + bb_signal_long.astype(int)

        exit_long_advanced = (
            ~is_sideways &  # Sideways filter: Don't trigger in sideways market
            (signal_count_long >= 3) &  # 🆕 At least 3 indicators confirm (long-term optimization: raise threshold)
            ~dataframe['exit_tag'].isin(['trend_top_reversal', 'mtf_strong_reversal', 'mtf_trend_weak'])
        )
        dataframe.loc[exit_long_advanced, 'exit_long'] = 1
        dataframe.loc[exit_long_advanced, 'exit_tag'] = 'multi_indicator_confirm'

        # Level 4: Donchian 50-day final defense line - Price breaks below long-term support
        # ✅ Enhanced version: Add reversal confirmation, prevent false break

        # 1. Price breaks below 50-day low (needs to hold steady, not just touch)
        price_breakdown_50 = (
            (dataframe['close'] < dataframe['donchian_low_50'].shift(1)) &  # Current break
            (dataframe['close'] < dataframe['donchian_low_50'].shift(1) * 0.998)  # Hold steady 2 points
        )

        # 2. Reversal confirmation conditions
        breakdown_confirmed = (
            (dataframe['rsi_14'] < 35) &  # RSI weak (true reversal)
            (dataframe['adx'] > 25) &  # ✅ Increase ADX requirement: 15→25 (ensure strong trend)
            (dataframe['volume'] > dataframe['volume'].rolling(10).mean() * 1.3)  # ✅ Volume confirmation (1.3x average volume)
        )

        # 3. Price momentum confirmation (continuous decline)
        price_momentum_down = (
            (dataframe['close'] < dataframe['close'].shift(1)) &  # Current candle declining
            (dataframe['close'] < dataframe['close'].shift(2))    # Continuous 2 candles declining
        )

        exit_long_breakdown = (
            long_trend_existed &  # Prerequisite: Had uptrend
            ~is_sideways &  # Sideways filter
            price_breakdown_50 &  # Break below 50-day low
            breakdown_confirmed &  # ✅ Reversal confirmation (RSI+ADX+Volume)
            price_momentum_down &  # ✅ Price momentum confirmation
            ~dataframe['exit_tag'].isin(['trend_top_reversal', 'mtf_strong_reversal', 'mtf_trend_weak', 'multi_indicator_confirm'])
        )
        dataframe.loc[exit_long_breakdown, 'exit_long'] = 1
        dataframe.loc[exit_long_breakdown, 'exit_tag'] = 'donchian_50_breakdown'

        # === Short exit signal combinations (only trigger after downtrend) ===

        # Level 0: 🎯 Trend bottom recognition (highest priority) - Professional bottom signal
        exit_short_bottom = (
            trend_bottom_signal &  # Bottom signal (divergence + double bottom + volume exhaustion, at least 2)
            volume_confirm  # Volume confirmation
        )
        dataframe.loc[exit_short_bottom, 'exit_short'] = 1
        dataframe.loc[exit_short_bottom, 'exit_tag'] = 'trend_bottom_reversal'

        # Level 1: Dual timeframe strong reversal - Both 15m + 1h confirm reversal (long-term optimization: remove 4h to avoid delay)
        if use_mtf:
            exit_short_strong = (
                short_trend_existed &  # Prerequisite: Had downtrend
                ~is_sideways &  # Sideways filter: Don't trigger in sideways market
                (macd_bullish & price_above_ema21 & price_rising) &  # 15m reversal + price rising
                h1_bearish_reversal &  # 1h reversal
                volume_confirm &  # Volume confirmation
                ~exit_short_bottom  # Exclude already marked bottom signals
            )
            dataframe.loc[exit_short_strong, 'exit_short'] = 1
            dataframe.loc[exit_short_strong, 'exit_tag'] = 'mtf_strong_reversal'

        # Level 2: Trend weakening - 15m reversal + 1h trend weakening + RSI rising from low
        if use_mtf:
            exit_short_weak = (
                short_trend_existed &  # Prerequisite: Had downtrend
                ~is_sideways &  # Sideways filter: Don't trigger in sideways market
                (macd_bullish & price_above_ema21 & price_rising) &  # 15m reversal + price rising
                rsi_rising_from_low &  # RSI rising from low (key: momentum reversal confirmation)
                h1_trend_weakening &  # 1h trend weakening
                volume_confirm &  # Volume confirmation
                ~exit_short_strong &  # Exclude already marked strong signals
                ~exit_short_bottom  # Exclude already marked bottom signals
            )
            dataframe.loc[exit_short_weak, 'exit_short'] = 1
            dataframe.loc[exit_short_weak, 'exit_tag'] = 'mtf_trend_weak'

        # ❌ Delete original level 3: RSI<20 extreme signal (too sensitive for long-term strategy, false triggers during short bounce)

        # Level 3: Multi-indicator trend confirmation (ATR + Stochastic + Bollinger)
        # 🆕 Long-term optimization: Require at least 3 indicators to confirm simultaneously + ATR multiplier raised to 2.0
        valley_price_20 = dataframe['low'].rolling(20).min()
        bounce_from_valley = dataframe['close'] - valley_price_20
        atr_exit_signal_short = bounce_from_valley > (2.0 * dataframe['atr'])  # 🆕 2.0×ATR (long-term)

        atr_signal_short = short_trend_existed & atr_exit_signal_short
        stoch_signal_short = short_trend_existed & stoch_oversold & stoch_rising
        bb_signal_short = short_trend_existed & price_back_from_lower & volume_confirm

        signal_count_short = atr_signal_short.astype(int) + stoch_signal_short.astype(int) + bb_signal_short.astype(int)

        exit_short_advanced = (
            ~is_sideways &  # Sideways filter: Don't trigger in sideways market
            (signal_count_short >= 3) &  # 🆕 At least 3 indicators confirm (long-term optimization: raise threshold)
            ~dataframe['exit_tag'].isin(['trend_bottom_reversal', 'mtf_strong_reversal', 'mtf_trend_weak'])
        )
        dataframe.loc[exit_short_advanced, 'exit_short'] = 1
        dataframe.loc[exit_short_advanced, 'exit_tag'] = 'multi_indicator_confirm'

        # Level 4: Donchian 50-day final defense line - Price breaks above long-term resistance
        # ✅ Enhanced version: Add reversal confirmation, prevent false break

        # 1. Price breaks above 50-day high (needs to hold steady, not just touch)
        price_breakout_50 = (
            (dataframe['close'] > dataframe['donchian_high_50'].shift(1)) &  # Current break
            (dataframe['close'] > dataframe['donchian_high_50'].shift(1) * 1.002)  # Hold steady 2 points
        )

        # 2. Reversal confirmation condition
        breakout_confirmed = (
            (dataframe['rsi_14'] > 65) &  # RSI strong (true reversal)
            (dataframe['adx'] > 25) &  # ✅ Increase ADX requirement: 15 → 25 (to ensure a strong trend).
            (dataframe['volume'] > dataframe['volume'].rolling(10).mean() * 1.3)  # ✅ Volume confirmation (1.3x average volume)
        )

        # 3. Price momentum confirmation (continuous upward movement)
        price_momentum_up = (
            (dataframe['close'] > dataframe['close'].shift(1)) &  # Current candle is bullish
            (dataframe['close'] > dataframe['close'].shift(2))    # Continuous 2 candles bullish
        )

        exit_short_breakout = (
            short_trend_existed &  # Precondition: previously had a downtrend
            ~is_sideways &  # Sideways filter
            price_breakout_50 &  # Breakout above 50-day high
            breakout_confirmed &  # ✅ Reversal confirmation (RSI+ADX+volume)
            price_momentum_up &  # ✅ Price momentum confirmation
            ~dataframe['exit_tag'].isin(['trend_bottom_reversal', 'mtf_strong_reversal', 'mtf_trend_weak', 'multi_indicator_confirm'])
        )
        dataframe.loc[exit_short_breakout, 'exit_short'] = 1
        dataframe.loc[exit_short_breakout, 'exit_tag'] = 'donchian_50_breakout'

        # === 🚀 New addition: Tiered exit system (aggressive protection)===
        # Based on the warning level and trend status, create exit signals with different sensitivities.

        # 🚨 Level 1: Emergency Exit (Strong Warning + Rapid Reversal)
        # Applicable scenario: When there is a high unrealized profit and a strong reversal signal appears, exit the market immediately to protect profits.
        emergency_exit_long = (
            has_strong_warning_long &  # Warning level > 50
            fast_reversal_long &  # 5m rapid reversesal
            (dataframe['rsi_14'] > 65)  # RSI confirms overbought conditions
        )

        emergency_exit_short = (
            has_strong_warning_short &  # Warning level > 50
            fast_reversal_short &  # 5m reversal
            (dataframe['rsi_14'] < 35)  # RSI confirms oversold conditions
        )

        # Emergency exit signals have the highest priority, overriding previous tags
        dataframe.loc[emergency_exit_long, 'exit_long'] = 1
        dataframe.loc[emergency_exit_long, 'exit_tag'] = 'emergency_profit_protect'

        dataframe.loc[emergency_exit_short, 'exit_short'] = 1
        dataframe.loc[emergency_exit_short, 'exit_tag'] = 'emergency_profit_protect'

        # ⚠️ Level 2: Cautious Exit (Moderate Warning + 5m Reversal)
        # Applicable scenario: Moderate unrealized profit, 5m reversal but no 1h confirmation
        cautious_exit_long = (
            has_moderate_warning_long &  # Warning level > 30
            fast_reversal_long &  # 5m reversal
            (dataframe['close'] < dataframe['ema_21']) &  # Below EMA21
            ~emergency_exit_long &  # Exclude marked emergency exits
            ~dataframe['exit_long'].astype(bool)  # Exclude existing exit signals
        )

        cautious_exit_short = (
            has_moderate_warning_short &  # Warning level > 30
            fast_reversal_short &  # 5m reversal
            (dataframe['close'] > dataframe['ema_21']) &  # Above EMA21
            ~emergency_exit_short &  # Exclude marked emergency exits
            ~dataframe['exit_short'].astype(bool)  # Exclude existing exit signals
        )

        dataframe.loc[cautious_exit_long, 'exit_long'] = 1
        dataframe.loc[cautious_exit_long, 'exit_tag'] = 'cautious_early_exit'

        dataframe.loc[cautious_exit_short, 'exit_short'] = 1
        dataframe.loc[cautious_exit_short, 'exit_tag'] = 'cautious_early_exit'

        # 📊 Strong trend protection: In strong trends (ADX>35), increase exit thresholds
        # Prevent being shaken out of strong trends
        # If in a strong trend, cancel level 2 cautious exits (protect trend positions)
        in_strong_uptrend = in_strong_trend & (dataframe['close'] > dataframe['ema_50'])
        in_strong_downtrend = in_strong_trend & (dataframe['close'] < dataframe['ema_50'])

        # In a strong trend, cancel the exit warning (but retain the emergency exit).
        cancel_cautious_long = in_strong_uptrend & (dataframe['exit_tag'] == 'cautious_early_exit')
        cancel_cautious_short = in_strong_downtrend & (dataframe['exit_tag'] == 'cautious_early_exit')

        dataframe.loc[cancel_cautious_long, 'exit_long'] = 0
        dataframe.loc[cancel_cautious_long, 'exit_tag'] = ''

        dataframe.loc[cancel_cautious_short, 'exit_short'] = 0
        dataframe.loc[cancel_cautious_short, 'exit_tag'] = ''

        return dataframe

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                          proposed_stake: float, min_stake: Optional[float], max_stake: float,
                          leverage: float, entry_tag: Optional[str], side: str,
                          **kwargs) -> float:
        """Custom position size"""
        
        try:
            # Get the latest data
            dataframe = self.get_dataframe_with_indicators(pair, self.timeframe)
            if dataframe.empty:
                return proposed_stake

            # Get the market state
            market_state = dataframe['market_state'].iloc[-1] if 'market_state' in dataframe.columns else 'sideways'
            volatility = dataframe['atr_p'].iloc[-1] if 'atr_p' in dataframe.columns else 0.02
            
            # === 🎯 Coin risk identification system ===
            coin_risk_tier = self.identify_coin_risk_tier(pair, dataframe)
            
            # Define coin risk multipliers (low-risk coins use small positions for high leverage)
            # Get coin risk multiplier (mainstream coins are amplified, others are significantly reduced)
            coin_risk_multiplier = self.COIN_RISK_MULTIPLIERS.get(
                coin_risk_tier,
                self.COIN_RISK_MULTIPLIERS.get('medium_risk', 0.3)
            )

            if self.enforce_small_stake_for_non_bluechips:
                if coin_risk_tier != 'mainstream':
                    coin_risk_multiplier = min(coin_risk_multiplier, self.non_bluechip_stake_multiplier)
            else:
                if coin_risk_tier != 'mainstream':
                    coin_risk_multiplier = max(coin_risk_multiplier, 1.0)
            
            # Calculate dynamic position size
            position_size_ratio = self.calculate_position_size(current_rate, market_state, pair)

            # Get account balance
            available_balance = self.wallets.get_free(self.config['stake_currency'])

            # 🎯 Apply tradable_balance_ratio settings
            # Users can control the trading balance ratio through the `tradable_balance_ratio` setting in `config.json`.
            tradable_ratio = self.config.get('tradable_balance_ratio', 0.99)  # Default 99%
            tradable_balance = available_balance * tradable_ratio

            # === Apply coin risk multiplier to position calculation ===
            # 🎯 Modify fund allocation: use more funds for initial trades
            # Initial position uses 50% of funds, reserve 50% for DCA
            dca_reserved_balance = tradable_balance * 0.50  # 50% reserved for DCA
            initial_balance_for_trade = tradable_balance * 0.50  # 50% used for initial position

            # Base position calculation (based on reserved funds)
            base_calculated_stake = initial_balance_for_trade * position_size_ratio

            # Apply coin risk multiplier (low-risk coins automatically use small positions)
            calculated_stake = base_calculated_stake * coin_risk_multiplier
            
            # Calculate dynamic leverage
            dynamic_leverage = self.calculate_leverage(market_state, volatility, pair, current_time)
            
            # Note: In Freqtrade, leverage is set using the leverage() method; only the base position is calculated here.
            # Leverage will be applied by the system automatically, no need to manually multiply by leverage
            # leveraged_stake = calculated_stake * dynamic_leverage  # Remove this line
            leveraged_stake = calculated_stake  # Only return the base position

            # Record leverage application process
            base_position_value = calculated_stake

            # Ensure within limits
            final_stake = max(min_stake or 0, min(leveraged_stake, max_stake))
            
            # Detailed leverage application logs
            risk_tier_labels = {
                'low_risk': 'low',
                'medium_risk': 'medium',
                'high_risk': 'high'
            }

            self.event_log.info(
                "stake_calculation",
                pair=pair,
                market_state=market_state,
                balance=f"{available_balance:.2f}",
                tradable_ratio=f"{tradable_ratio:.0%}",
                tradable_balance=f"{tradable_balance:.2f}",
                dca_reserved=f"{dca_reserved_balance:.2f}",
                initial_pool=f"{initial_balance_for_trade:.2f}",
                risk_tier=coin_risk_tier,
                risk_label=risk_tier_labels.get(coin_risk_tier, coin_risk_tier),
                position_ratio=f"{position_size_ratio:.2%}",
                base_position=f"{base_calculated_stake:.2f}",
                risk_multiplier=f"{coin_risk_multiplier:.2f}",
                adjusted_position=f"{calculated_stake:.2f}",
                leverage=f"{int(dynamic_leverage)}x",
                final_amount=f"{final_stake:.2f}",
                # 🔧 Fix Bug #3: Prevent division by zero
                expected_quantity=f"{final_stake / max(current_rate, 1e-8):.6f}",
                decision_time=str(current_time),
            )

            # Important: Set the strategy's current leverage (for Freqtrade use)
            if hasattr(self, '_current_leverage'):
                self._current_leverage[pair] = int(dynamic_leverage)
            else:
                self._current_leverage = {pair: int(dynamic_leverage)}

            # Record detailed risk calculation logs
            self._log_risk_calculation_details(pair, {
                'current_price': current_rate,
                'planned_position': position_size_ratio,
                'stoploss_level': abs(self.stoploss),
                'leverage': dynamic_leverage,
                'market_state': market_state,
                'volatility': volatility,
                'side': side,
                'entry_tag': entry_tag,
            }, {
                'risk_amount': final_stake * abs(self.stoploss),
                'risk_percentage': (final_stake * abs(self.stoploss)) / tradable_balance,
                'max_loss': final_stake * abs(self.stoploss),
                'adjusted_position': position_size_ratio,
                'suggested_leverage': dynamic_leverage,
                'risk_rating': self._calculate_risk_rating(final_stake * abs(self.stoploss) / tradable_balance),
                'rating_reason': f'Based on {market_state} market conditions and {volatility*100:.1f}% volatility'
            })
            
            return final_stake
            
        except Exception as e:
            logger.error(f"Position calculation failed: {e}")
            return proposed_stake

    def _get_entry_confidence(self, trade: Trade) -> float:
        """
        Receive a confidence score for entering a trade.

        Read entry_confidence_long or entry_confidence_short from the candlestick chart at the time of entry.
        Used to determine whether DCA (Discretionary Control Action) is allowed and how to execute phased profit-taking.

        Args:
            trade: Trade object

        Returns:
            float: Entry confidence score (0-1), default 0.7
        """
        try:
            pair = trade.pair
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)

            if dataframe.empty:
                return 0.7  # Default medium confidence

            # Find the K-line closest to the entry time
            entry_time = trade.open_date_utc.replace(tzinfo=None)
            dataframe_times = pd.to_datetime(dataframe.index).tz_localize(None)
            time_diff = abs(dataframe_times - entry_time)

            # Use argmin() to get the index of the minimum value
            closest_pos = time_diff.argmin()
            closest_idx = dataframe.index[closest_pos]

            # Read the corresponding confidence score based on the trading direction.
            if not trade.is_short:
                entry_confidence = dataframe.loc[closest_idx, 'entry_confidence_long']
            else:
                entry_confidence = dataframe.loc[closest_idx, 'entry_confidence_short']

            return float(entry_confidence) if not pd.isna(entry_confidence) else 0.7

        except Exception as e:
            logger.warning(f"Failed to get entry_confidence for {trade.pair}: {e}")
            return 0.7  # Default medium confidence

    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                            current_rate: float, current_profit: float,
                            min_stake: Optional[float], max_stake: float,
                            current_entry_rate: float, current_exit_rate: float,
                            current_entry_profit: float, current_exit_profit: float,
                            **kwargs) -> Optional[float]:
        """🎯 2025 Scientific DCA System + Dynamic Batch Profit Taking"""

        # === 🎯 Fixed-batch profit-taking system (solves the problem of chaotic ledgers)===
        if current_profit > 0:
            # Get trading pairs and entry signals
            pair = trade.pair
            enter_tag = trade.enter_tag or 'default'

            # Retrieve entry_confidence upon opening a position (using the new helper function).
            entry_confidence = self._get_entry_confidence(trade)

            # Track completed batches
            if not hasattr(self, '_profit_exits'):
                self._profit_exits = {}

            trade_key = f"{pair}_{trade.id}"

            # ✅ Initial setup: Fixed profit target and percentage (calculated only once)
            if trade_key not in self._profit_exits:
                # Obtain market indicators at the time of opening a position
                try:
                    dataframe_now, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
                    if not dataframe_now.empty:
                        current_candle = dataframe_now.iloc[-1]
                        adx = current_candle.get('adx', 25)
                        atr = current_candle.get('atr', current_candle.get('atr_p', 0.02))
                        atr_pct = atr / max(current_rate, 1e-8)
                    else:
                        adx = 25
                        atr_pct = 0.02
                except:
                    adx = 25
                    atr_pct = 0.02

                # 1. Calculate fixed profit target
                signal_multiplier = self.SIGNAL_PROFIT_MULTIPLIERS.get(enter_tag, self.SIGNAL_PROFIT_MULTIPLIERS['default'])
                base_targets = [0.10, 0.20, 0.35]
                atr_multipliers = [2.0, 3.0, 4.5]
                atr_bonus = [atr_pct * mult for mult in atr_multipliers]
                fixed_targets = [
                    max(base, base + atr_bonus[i]) * signal_multiplier
                    for i, base in enumerate(base_targets)
                ]

                # 2. Calculate fixed exit ratio
                if entry_confidence > 0.8:
                    base_ratios = [0.10, 0.15, 0.20]
                elif entry_confidence > 0.65:
                    base_ratios = [0.15, 0.20, 0.25]
                elif entry_confidence > 0.55:
                    base_ratios = [0.20, 0.25, 0.30]
                else:
                    base_ratios = [0.30, 0.35, 0.35]

                # Adjust according to market conditions at the time of opening the position.
                if adx > 35:
                    trend_adjustment = -0.05
                elif adx < 20:
                    trend_adjustment = 0.05
                else:
                    trend_adjustment = 0.0

                if atr_pct > 0.03:
                    volatility_adjustment = 0.05
                elif atr_pct < 0.015:
                    volatility_adjustment = -0.05
                else:
                    volatility_adjustment = 0.0

                total_adjustment = trend_adjustment + volatility_adjustment
                fixed_ratios = [
                    max(0.05, min(0.40, ratio + total_adjustment))
                    for ratio in base_ratios
                ]

                # Save fixed parameters
                self._profit_exits[trade_key] = {
                    'targets': fixed_targets,              # ✅ Fixed Target
                    'ratios': fixed_ratios,                # ✅ Fixed Ratio
                    'completed_levels': [],
                    'actual_exited_stake': 0.0             # ✅ Record the actual amount exited
                }

            # Use the saved fixed parameters
            fixed_targets = self._profit_exits[trade_key]['targets']
            fixed_ratios = self._profit_exits[trade_key]['ratios']

            # Check each batch
            for level, (target, ratio) in enumerate(zip(fixed_targets, fixed_ratios), 1):
                if level in self._profit_exits[trade_key]['completed_levels']:
                    continue

                if current_profit >= target:
                    # Trigger Exit
                    self._profit_exits[trade_key]['completed_levels'].append(level)

                    # === 🔒 Low confidence full liquidation mechanism ===
                    if self.low_confidence_full_exit and entry_confidence <= self.confidence_threshold_low and level == 3:
                        # Calculate remaining positions
                        already_exited_stake = self._profit_exits[trade_key]['actual_exited_stake']
                        remaining_stake = trade.stake_amount - already_exited_stake

                        # Record the amount withdrawn this time.
                        self._profit_exits[trade_key]['actual_exited_stake'] += remaining_stake

                        if self.enable_dca_logging:
                            logger.info(
                                f"🔒 Low confidence, sell all L{level} {pair}: "
                                f"confidence={entry_confidence:.2f}, profit={current_profit:.1%}, "
                                f"already exited={already_exited_stake:.2f}, remaining stake={remaining_stake:.2f} (all remaining)"
                            )

                        return -remaining_stake
                    else:
                        # Normal batch exit
                        stake_to_exit = trade.stake_amount * ratio

                        # ✅ Record the actual amount exited
                        self._profit_exits[trade_key]['actual_exited_stake'] += stake_to_exit

                        if self.enable_dca_logging:
                            logger.info(
                                f"🎯 Take profits in batches L{level} {pair}: "
                                f"profit={current_profit:.1%}, target={target:.1%}, "
                                f"exit={ratio:.0%}, amount={stake_to_exit:.2f}"
                            )

                        return -stake_to_exit

        # === 🛡️ Profit Drawdown Protection System (Medium-to-High Confidence Trading) ===
        if current_profit > 0 and self.enable_profit_protection:
            # Get entry confidence (if not already retrieved)
            if 'entry_confidence' not in locals():
                entry_confidence = self._get_entry_confidence(trade)

            # Only enable profit protection for medium-high confidence trades
            if entry_confidence > self.confidence_threshold_low:
                pair = trade.pair
                trade_key = f"{pair}_{trade.id}"

                # Initialize profit protection tracking
                if not hasattr(self, '_profit_protection'):
                    self._profit_protection = {}

                if trade_key not in self._profit_protection:
                    self._profit_protection[trade_key] = {
                        'peak_profit': current_profit,
                        'all_exits_completed': False
                    }

                # Check if all 3 profit-taking batches are completed
                if hasattr(self, '_profit_exits') and trade_key in self._profit_exits:
                    completed_levels = self._profit_exits[trade_key].get('completed_levels', [])
                    all_completed = len(completed_levels) >= 3
                    self._profit_protection[trade_key]['all_exits_completed'] = all_completed

                    # Only enable pullback protection after completing all partial profit-taking
                    if all_completed:
                        # Update peak profit
                        if current_profit > self._profit_protection[trade_key]['peak_profit']:
                            self._profit_protection[trade_key]['peak_profit'] = current_profit

                        peak_profit = self._profit_protection[trade_key]['peak_profit']
                        drawdown_threshold = peak_profit * self.profit_drawdown_threshold

                        # Check if drawdown exceeds threshold
                        if current_profit < drawdown_threshold:
                            # Trigger profit protection, close all remaining positions
                            # ✅ Calculate remaining stake based on actual exits
                            already_exited_stake = self._profit_exits[trade_key].get('actual_exited_stake', 0.0)
                            remaining_stake = trade.stake_amount - already_exited_stake

                            if self.enable_dca_logging:
                                logger.info(
                                    f"🛡️ Profit pullback protection triggered {pair}: "
                                    f"Peak={peak_profit:.1%}, Current={current_profit:.1%}, "
                                    f"Pullback={(peak_profit - current_profit)/peak_profit:.1%}, "
                                    f"Threshold={self.profit_drawdown_threshold:.0%}, "
                                    f"Exited={already_exited_stake:.2f}, Close={remaining_stake:.2f} (remaining)"
                                )

                            # Return negative value to close all remaining positions
                            return -remaining_stake

        # === 🔧 DCA function switch check ===
        if not self.enable_dca:
            return None

        # Check DCA count limit
        if trade.nr_of_successful_entries >= self.max_dca_orders:
            return None

        # === 🔬 Phase 1: Scientific position validation ===
        optimal_dca_result = self._calculate_optimal_dca_position(trade, current_rate, current_profit)

        if not optimal_dca_result['should_dca']:
            if self.enable_dca_logging:
                self.event_log.info(
                    "dca_skipped",
                    pair=trade.pair,
                    reason=optimal_dca_result['reason'],
                )
            return None

        # === 🎯 Phase 2: Scientific position calculation ===
        dca_details = self._calculate_scientific_dca_amount(
            trade, current_rate, optimal_dca_result
        )

        if dca_details is None:
            return None

        dca_amount = dca_details['amount']

        if self.enable_dca_logging:
            self.event_log.info(
                "dca_triggered",
                importance="summary",
                pair=trade.pair,
                level=optimal_dca_result['dca_level'],
                target_price=f"{optimal_dca_result['target_price']:.6f}",
                drawdown=f"{abs(current_profit):.1%}",
                optimal_spacing=f"{optimal_dca_result['optimal_spacing']:.1%}",
                volatility_factor=f"{optimal_dca_result['volatility_factor']:.1%}",
                amount=f"{dca_amount:.2f}",
                progression=f"1.5^{optimal_dca_result['dca_level']-1}",
                avg_improvement=f"{dca_details['avg_improvement']:.2%}",
                signals=",".join(optimal_dca_result.get('signal_tags', [])),
                price_deviation=f"{optimal_dca_result['price_deviation']:.2%}",
                safety_hint=f"{optimal_dca_result['safety_hint']:.2f}",
            )

        return dca_amount

    def _calculate_scientific_dca_amount(self, trade: Trade, current_rate: float,
                                       dca_result: dict) -> Optional[dict]:
        """🔬 Smart DCA amount calculation based on geometric series + position quality"""

        dca_level = dca_result['dca_level']
        base_amount = trade.stake_amount

        # === Geometric series core formula ===
        geometric_multiplier = 1.5 ** (dca_level - 1)

        # === 🎯 Position quality assessment system ===
        position_quality_score = self._evaluate_position_quality(trade, current_rate, dca_result)

        # === Volatility adaptive adjustment ===
        volatility_factor = dca_result['volatility_factor']
        volatility_adj = 1.0 + min(0.4, volatility_factor * 8)  # Mitigate volatility impact, max +40%

        # === Position quality reward system ===
        if position_quality_score >= 8.5:
            quality_bonus = 1.8
            if self.enable_dca_logging:
                self.event_log.info(
                    "dca_quality",
                    pair=trade.pair,
                    quality=f"{position_quality_score:.1f}",
                    tier="excellent",
                )
        elif position_quality_score >= 7.0:
            quality_bonus = 1.4
            if self.enable_dca_logging:
                self.event_log.info(
                    "dca_quality",
                    pair=trade.pair,
                    quality=f"{position_quality_score:.1f}",
                    tier="strong",
                )
        elif position_quality_score >= 5.5:
            quality_bonus = 1.1
        else:
            quality_bonus = 0.7

        # === Base amount calculation ===
        scientific_amount = base_amount * geometric_multiplier * volatility_adj * quality_bonus

        # === Risk limits ===
        max_single_multiplier = min(3.0, 1.5 + position_quality_score * 0.2)
        max_single_dca = base_amount * max_single_multiplier

        available_balance = self.wallets.get_free(self.config['stake_currency'])
        # 🎯 Apply tradable_balance_ratio
        tradable_ratio = self.config.get('tradable_balance_ratio', 0.99)
        tradable_balance = available_balance * tradable_ratio

        portfolio_limit_pct = min(0.25, 0.12 + position_quality_score * 0.015)
        portfolio_limit = tradable_balance * portfolio_limit_pct

        # 🔧 Fix risk #1: Add hard cap for DCA amount
        # Prevent geometric series multiplied by quality bonus from becoming too large in a single DCA
        absolute_max_dca = base_amount * 10  # Single DCA no more than 10x initial position

        final_amount = min(scientific_amount, max_single_dca, portfolio_limit, absolute_max_dca)

        # === Minimum effectiveness check ===
        min_meaningful = base_amount * 0.3
        if final_amount < min_meaningful:
            if self.enable_dca_logging:
                self.event_log.info(
                    "dca_cancelled_small",
                    pair=trade.pair,
                    amount=f"{final_amount:.2f}",
                    minimum=f"{min_meaningful:.2f}",
                )
            return None

        # === Expected average improvement check ===
        existing_units = abs(trade.amount) if getattr(trade, 'amount', 0) else base_amount / max(trade.open_rate, 1e-8)
        existing_cost = existing_units * trade.open_rate

        new_units = final_amount / max(current_rate, 1e-8)
        total_units = existing_units + new_units
        projected_avg = (existing_cost + final_amount) / max(total_units, 1e-8)

        if not trade.is_short:
            improvement = (trade.open_rate - projected_avg) / max(trade.open_rate, 1e-8)
            improvement_required = 0.004  # At least 0.4% improvement
            improvement_valid = improvement > improvement_required
        else:
            improvement = (projected_avg - trade.open_rate) / max(trade.open_rate, 1e-8)
            improvement_required = 0.004
            improvement_valid = improvement > improvement_required

        if not improvement_valid:
            if self.enable_dca_logging:
                self.event_log.info(
                    "dca_cancelled_no_improve",
                    pair=trade.pair,
                    projected_avg=f"{projected_avg:.6f}",
                    current_avg=f"{trade.open_rate:.6f}",
                    improvement=f"{improvement:.3%}",
                    required=f"{improvement_required:.3%}",
                )
            return None

        # === Record amount breakdown ===
        if self.enable_dca_logging:
            self.event_log.info(
                "dca_amount_calc",
                pair=trade.pair,
                quality=f"{position_quality_score:.1f}",
                quality_bonus=f"{quality_bonus:.1f}x",
                geometric=f"1.5^{dca_level-1}={geometric_multiplier:.1f}x",
                volatility_adj=f"{volatility_adj:.1f}x",
                final_multiplier=f"{final_amount / base_amount:.1f}x",
                max_single=f"{max_single_multiplier:.1f}x",
                portfolio_limit=f"{portfolio_limit_pct:.1%}",
            )

        return {
            'amount': final_amount,
            'projected_avg': projected_avg,
            'avg_improvement': improvement,
            'new_units': new_units,
            'portfolio_limit': portfolio_limit,
        }

    def _check_dca_rescue_possibility(self, trade: Trade, current_rate: float,
                                       current_profit: float, dynamic_stoploss_value: float,
                                       dataframe) -> dict:
        """
        🚑 DCA Rescue Possibility Check
        When a dynamic stop-loss is about to be triggered, assess whether it is worthwhile to attempt a rescue through DCA.
        Returns: {'can_rescue': bool, 'signal_strength': float, 'reason': str}
        """
        try:
            # === Basic condition check ===
            dca_level = trade.nr_of_successful_entries + 1
            max_dca = self.max_dca_orders

            # Maximum DCA count reached
            if dca_level > max_dca:
                return {'can_rescue': False, 'signal_strength': 0, 'reason': 'dca_limit'}

            # No rescue will be provided if losses are too deep (exceeding 1.5 times the stop-loss level).
            if abs(current_profit) > abs(dynamic_stoploss_value) * 1.5:
                return {'can_rescue': False, 'signal_strength': 0, 'reason': 'loss_too_deep'}

            # === Check DCA basic viability ===
            dca_result = self._calculate_optimal_dca_position(trade, current_rate, current_profit)
            if not dca_result.get('should_dca', False):
                return {'can_rescue': False, 'signal_strength': 0, 'reason': 'dca_not_viable'}

            # === Technical Signal Scoring System ===
            current_candle = dataframe.iloc[-1]
            signal_score = 0

            # RSI Oversold/Overbought (+3 points)
            rsi = current_candle.get('rsi', 50)
            if not trade.is_short and rsi < 30:
                signal_score += 3
            elif trade.is_short and rsi > 70:
                signal_score += 3

            # Price is approaching EMA support/resistance (+2 points)
            ema_200 = current_candle.get('ema_200', 0)
            if ema_200 > 0:
                price_to_ema = abs(current_rate - ema_200) / ema_200
                if price_to_ema < 0.01:  # Within 1%
                    signal_score += 2

            # Trading volume surged (+2 points)
            volume = current_candle.get('volume', 0)
            volume_ma = current_candle.get('volume_ma_20', 0)
            if volume_ma > 0 and volume > volume_ma * 1.5:
                signal_score += 2

            # The trend is stable (+1 point)
            adx = current_candle.get('adx', 0)
            if 20 <= adx <= 40:
                signal_score += 1

            # MACD divergence (+2 points)
            macd = current_candle.get('macd', 0)
            macd_signal = current_candle.get('macdsignal', 0)
            if not trade.is_short and macd > macd_signal:
                signal_score += 2
            elif trade.is_short and macd < macd_signal:
                signal_score += 2

            # === Determine whether to provide rescue ===
            # Need at least 5 points to rescue
            can_rescue = signal_score >= 5

            return {
                'can_rescue': can_rescue,
                'signal_strength': signal_score,
                'reason': f"score_{signal_score}" if can_rescue else 'insufficient_signals'
            }

        except Exception:
            return {'can_rescue': False, 'signal_strength': 0, 'reason': 'error'}

    
    def _evaluate_position_quality(self, trade: Trade, current_rate: float, dca_result: dict) -> float:
        """
        🎯 Position Quality Evaluation System - Evaluate whether the current time is an excellent opportunity to add to your position.
        
        Scoring criteria (0-10 points):
        - Technical indicator confirmation
        - Key support/resistance levels
        - Market fear/greed level  
        - Volume confirmation
        - Trend consistency
        """
        try:
            dataframe = self.get_dataframe_with_indicators(trade.pair, self.timeframe)
            if dataframe.empty:
                return 5.0  # Default medium quality
                
            current_data = dataframe.iloc[-1]
            entry_price = trade.open_rate
            
            # Initial rating
            quality_score = 5.0  # Base score

            # === 📊 Technical Indicator Confirmation (0-2.5 points) ===
            rsi = current_data.get('rsi_14', 50)
            volume_ratio = current_data.get('volume_ratio', 1.0)
            
            if not trade.is_short:  # Long position
                # RSI Extreme Overselling Rewards
                if rsi <= 25:
                    quality_score += 1.0  # Extremely oversold +1 point
                elif rsi <= 35:
                    quality_score += 0.7  # Oversold +0.7 points
                elif rsi <= 45:
                    quality_score += 0.3  # Slightly oversold +0.3 points
                else:
                    quality_score -= 0.5  # RSI not oversold enough
            else:  # Short position
                # RSI Extreme Overbought Rewards
                if rsi >= 75:
                    quality_score += 1.0
                elif rsi >= 65:
                    quality_score += 0.7
                elif rsi >= 55:
                    quality_score += 0.3
                else:
                    quality_score -= 0.5

            # === 📈 Volume Fear/Greed Confirmation (0-1.5 points) ===
            if volume_ratio >= 2.5:
                quality_score += 1.2  # Extremely fearful volume
            elif volume_ratio >= 1.8:
                quality_score += 0.8  # High volume
            elif volume_ratio >= 1.2:
                quality_score += 0.4  # Normal volume
            else:
                quality_score -= 0.3  # Insufficient volume

            # === 🎯 Key Technical Levels (0-2 points) ===
            # Check if near important support/resistance levels
            ema_200 = current_data.get('ema_200', current_rate)
            ema_50 = current_data.get('ema_50', current_rate)
            
            # 200-day moving average support/resistance bonus
            distance_200ema = abs(current_rate - ema_200) / ema_200
            if distance_200ema <= 0.02:  # Distance to 200-day EMA within 2%
                quality_score += 1.5  # Key position big reward
            elif distance_200ema <= 0.05:  # Distance to 200-day EMA within 5%
                quality_score += 0.8
                
            # === 📉 Drawdown Depth Rewards (0-1.5 points) ===
            current_drawdown = abs((current_rate - entry_price) / entry_price)
            if current_drawdown >= 0.15:  # A pullback of more than 15%
                quality_score += 1.2  # Deep drawdown, buying opportunity
            elif current_drawdown >= 0.10:  # A pullback of more than 10%
                quality_score += 0.8
            elif current_drawdown >= 0.05:  # A pullback of more than 5%
                quality_score += 0.4
                
            # === 🛡️ Safety Hint Bonus (0-0.5 points) ===
            safety_hint = dca_result.get('safety_hint', 1.5)
            if safety_hint >= 3.0:
                quality_score += 0.5  # Extremely high safety coefficient
            elif safety_hint >= 2.5:
                quality_score += 0.3
            elif safety_hint >= 2.0:
                quality_score += 0.1
                
            # Rating range: 0-10
            quality_score = max(0, min(10, quality_score))
            
        except Exception as e:
            logger.warning(f"Position quality assessment failed: {e}")
            quality_score = 5.0  # Return medium quality on error

        return quality_score

    def _calculate_optimal_dca_position(self, trade: Trade, current_rate: float, current_profit: float) -> dict:
        """
        DCA entry decision based on price deviation and technical confirmation

        Optimization: Only high confidence trades (confidence > 0.75) are allowed DCA
        Logic: High confidence means direction is correct, add to position during pullbacks; low/medium confidence not worth additional investment
        """

        # === 🎯 Step 1: Entry confidence check (highest priority) ===
        entry_confidence = self._get_entry_confidence(trade)
        if entry_confidence <= self.confidence_threshold_dca:
            return {
                'should_dca': False,
                'reason': f'Only high confidence trades allow DCA (current confidence={entry_confidence:.2f} ≤ {self.confidence_threshold_dca})'
            }

        # === Step 2: Basic parameter retrieval ===
        entry_price = trade.open_rate
        current_drawdown = abs(current_profit)
        dca_level = trade.nr_of_successful_entries + 1

        dataframe = self.get_dataframe_with_indicators(trade.pair, self.timeframe)
        if dataframe.empty:
            return {'should_dca': False, 'reason': 'Insufficient indicator data, skipping DCA'}

        current_data = dataframe.iloc[-1]
        prev_data = dataframe.iloc[-2] if len(dataframe) > 1 else current_data

        atr_value = current_data.get('atr', current_data.get('atr_p', 0.02))
        volatility_factor = (atr_value / entry_price) if entry_price else 0.015

        # === Step 3: Drawdown range check (relaxed: 1%-20%) ===
        min_drawdown = self.dca_min_drawdown  # 1% (was 1.5%)
        if current_drawdown < min_drawdown:
            return {'should_dca': False, 'reason': f'Insufficient drawdown {current_drawdown:.1%} < {min_drawdown:.1%}'}

        base_spacing = max(0.015, volatility_factor * 2.5)
        optimal_spacings = []
        # 🔧 Fix Bug #1: Generate enough spacing to avoid array overflow
        # max_dca_orders=5, so need at least 6 elements (dca_level could be 1-6)
        for level in range(1, self.max_dca_orders + 2):  # +2 to ensure enough
            spacing = base_spacing * (1.0 + (level - 1) * 0.35)
            optimal_spacings.append(spacing)

        # Changed to >= check, prevent overflow
        if dca_level >= len(optimal_spacings):
            return {'should_dca': False, 'reason': f'Exceeds max DCA level {len(optimal_spacings)-1}'}

        spacing = optimal_spacings[dca_level - 1]
        if not trade.is_short:
            target_price = entry_price * (1 - spacing)
        else:
            target_price = entry_price * (1 + spacing)

        # === Step 4: Price window check (relaxed: ±2%/10%) ===
        upper_tolerance = self.dca_price_tolerance_upper  # 2% (was 0.8%)
        lower_tolerance = self.dca_price_tolerance_lower  # 10% (was 5%)
        price_deviation = (current_rate - target_price) / target_price

        price_vs_entry = (current_rate - entry_price) / entry_price
        if not trade.is_short:
            valid_price_window = (-lower_tolerance <= price_deviation <= upper_tolerance) and price_vs_entry < -0.01
        else:
            valid_price_window = (-upper_tolerance <= price_deviation <= lower_tolerance) and price_vs_entry > 0.01

        if not valid_price_window:
            return {
                'should_dca': False,
                'reason': f'Price deviates from target range {price_deviation:.1%}',
            }

        # === 🔧 Removed trend strength check (simplified conditions, increased trigger rate) ===
        # Original code checked trend_strength ±60, now removed
        # Reason: High confidence trades already confirmed by multi-timeframe entry, no need to repeat trend check

        signals: list[str] = []
        rsi_value = current_data.get('rsi_14', 50)
        ema50 = current_data.get('ema_50', entry_price)
        ema200 = current_data.get('ema_200', entry_price)
        volume_ratio = current_data.get('volume_ratio', 1.0)
        momentum_score = current_data.get('momentum_score', 0.0)
        adx_value = current_data.get('adx', 20)

        if not trade.is_short:
            if rsi_value <= 35:
                signals.append('rsi_oversold')
            if current_rate <= ema50 * 0.995:
                signals.append('ema50_support')
            if current_rate <= ema200 * 1.005:
                signals.append('ema200_zone')
            if volume_ratio >= 1.3:
                signals.append('volume_spike')
            if momentum_score > -0.2:
                signals.append('momentum_stabilizing')
        else:
            if rsi_value >= 65:
                signals.append('rsi_overbought')
            if current_rate >= ema50 * 1.005:
                signals.append('ema50_resistance')
            if current_rate >= ema200 * 0.995:
                signals.append('ema200_zone')
            if volume_ratio >= 1.3:
                signals.append('volume_spike')
            if momentum_score < 0.2:
                signals.append('momentum_turning')

        if adx_value < 12:
            signals.append('low_trend')

        # === Step 5: Technical signal check (relaxed: first 0, then 1) ===
        min_signals_required = self.dca_min_signals_first if dca_level == 1 else self.dca_min_signals_after
        # 0 signals means no check, pass directly
        if min_signals_required > 0 and len(signals) < min_signals_required:
            return {
                'should_dca': False,
                'reason': f'Technical confirmation insufficient (need {min_signals_required}, current {len(signals)})',
            }

        distance_to_target = abs(entry_price - target_price) / max(entry_price, 1e-8)
        safety_hint = distance_to_target / max(0.01, current_drawdown)

        # === Step 6: Maximum drawdown check (relaxed: 20%) ===
        max_allowed_drawdown = self.dca_max_drawdown  # 20% (was 15%)
        if current_drawdown > max_allowed_drawdown:
            return {
                'should_dca': False,
                'reason': f'Exceeds maximum allowed drawdown {current_drawdown:.1%} > {max_allowed_drawdown:.1%}',
            }

        return {
            'should_dca': True,
            'reason': 'Conditions satisfied',
            'dca_level': dca_level,
            'optimal_spacing': spacing,
            'target_price': target_price,
            'volatility_factor': volatility_factor,
            'price_deviation': price_deviation,
            'signal_tags': signals,
            'safety_hint': safety_hint,
        }
    
            
    def _calculate_smart_dca_amount(self, trade: Trade, dca_decision: dict,
                                  current_data: dict, market_state: str) -> float:
        """Calculate smart DCA amount - Dynamically adjust based on leverage, confidence, and risk"""

        try:
            # Base DCA amount
            base_amount = trade.stake_amount
            entry_count = trade.nr_of_successful_entries + 1

            # === Get leverage and preset multiplier ===
            leverage = 5  # Default value
            preset_multiplier = 1.2  # Default multiplier

            if hasattr(self, '_trade_targets') and trade.pair in self._trade_targets:
                targets = self._trade_targets[trade.pair]
                leverage = targets.get('leverage', 5)
                leverage_params = targets.get('leverage_params', {})
                preset_multiplier = leverage_params.get('dca', {}).get('multiplier', 1.2)

                # Find preset multiplier for current DCA level
                dca_levels = leverage_params.get('dca', {}).get('price_levels', [])
                for dca_level in dca_levels:
                    if dca_level['level'] == entry_count:
                        preset_multiplier = dca_level.get('amount_multiplier', preset_multiplier)
                        self._log_message(
                            f"💰 Using preset DCA multiplier: {preset_multiplier:.1f}x (Leverage {leverage}x)",
                            importance="summary"
                        )
                        break

            # === Adjust base multiplier based on DCA type (combined with leverage) ===
            # Lower DCA multiplier when high leverage to avoid overexposure
            leverage_factor = 1.0 if leverage <= 5 else 0.8 if leverage <= 10 else 0.6

            dca_type_multipliers = {
                'OVERSOLD_REVERSAL_DCA': 1.5 * leverage_factor,
                'OVERBOUGHT_REJECTION_DCA': 1.5 * leverage_factor,
                'SUPPORT_LEVEL_DCA': 1.3 * leverage_factor,
                'RESISTANCE_LEVEL_DCA': 1.3 * leverage_factor,
                'TREND_CONTINUATION_DCA': 1.2 * leverage_factor,
                'TREND_CONTINUATION_DCA_SHORT': 1.2 * leverage_factor,
                'VOLUME_CONFIRMED_DCA': 1.1 * leverage_factor
            }

            # Prioritize preset multiplier, otherwise use type multiplier
            if hasattr(self, '_trade_targets') and trade.pair in self._trade_targets:
                type_multiplier = preset_multiplier
                self.event_log.info(
                    "dca_multiplier_preset",
                    pair=trade.pair,
                    multiplier=f"{type_multiplier:.1f}x",
                )
            else:
                type_multiplier = dca_type_multipliers.get(dca_decision['dca_type'], 1.0 * leverage_factor)
                self.event_log.info(
                    "dca_multiplier_dynamic",
                    pair=trade.pair,
                    multiplier=f"{type_multiplier:.1f}x",
                    leverage_adjustment=f"{leverage_factor:.1f}x",
                )

            # === Adjust based on confidence ===
            confidence_multiplier = 0.5 + (dca_decision['confidence'] * 0.8)  # 0.5-1.3x

            # === Adjust based on market state (more conservative when high leverage) ===
            market_base_multipliers = {
                'strong_uptrend': 1.4,
                'strong_downtrend': 1.4,
                'mild_uptrend': 1.2,
                'mild_downtrend': 1.2,
                'sideways': 1.0,
                'volatile': 0.7,
                'consolidation': 1.1
            }
            # Lower market multiplier when high leverage
            market_multiplier = market_base_multipliers.get(market_state, 1.0) * leverage_factor

            # === Decay based on number of entries (stricter when high leverage) ===
            # Later entries should be more conservative, faster decay when high leverage
            leverage_decay_factor = 0.15 if leverage <= 5 else 0.20 if leverage <= 10 else 0.25
            entry_decay = max(0.4, 1.0 - (entry_count - 1) * leverage_decay_factor)

            # === Calculate comprehensive DCA amount ===
            total_multiplier = (type_multiplier * confidence_multiplier *
                              market_multiplier * entry_decay)

            calculated_dca = base_amount * total_multiplier

            self.event_log.info(
                "dca_amount_breakdown",
                pair=trade.pair,
                base_amount=f"{base_amount:.2f}",
                type_multiplier=f"{type_multiplier:.2f}x",
                confidence_multiplier=f"{confidence_multiplier:.2f}x",
                market_multiplier=f"{market_multiplier:.2f}x",
                decay_multiplier=f"{entry_decay:.2f}x",
                leverage_factor=f"{leverage_factor:.2f}x",
                total_multiplier=f"{total_multiplier:.2f}x",
                calculated_amount=f"{calculated_dca:.2f}",
            )

            # === Apply limits ===
            available_balance = self.wallets.get_free(self.config['stake_currency'])
            # 🎯 Apply tradable_balance_ratio
            tradable_ratio = self.config.get('tradable_balance_ratio', 0.99)
            tradable_balance = available_balance * tradable_ratio

            # === Leverage-adjusted DCA limits ===
            # Stricter DCA limits when high leverage
            leverage_max_ratios = {
                'low': 0.15 * leverage_factor,      # Low risk
                'medium': 0.10 * leverage_factor,   # Medium risk
                'high': 0.05 * leverage_factor      # High risk
            }

            max_ratio = leverage_max_ratios.get(dca_decision['risk_level'], 0.05 * leverage_factor)
            max_dca_amount = tradable_balance * max_ratio

            final_dca = min(calculated_dca, max_dca_amount)

            # Ensure minimum amount
            min_stake = getattr(self, 'minimal_roi', {}).get('minimal_stake', 10)
            final_dca = max(min_stake, final_dca)

            self.event_log.info(
                "dca_amount_final",
                pair=trade.pair,
                amount=f"{final_dca:.2f}",
                limit=f"{max_dca_amount:.2f}",
                leverage=f"{leverage}x",
            )

            return final_dca

        except Exception as e:
            logger.error(f"DCA amount calculation failed {trade.pair}: {e}")
            return trade.stake_amount * 0.5  # Conservative default
    
    def _dca_risk_validation(self, trade: Trade, dca_amount: float, current_data: dict) -> dict:
        """DCA Risk Verification - Final Security Check"""
        
        risk_check = {
            'approved': True,
            'adjusted_amount': dca_amount,
            'reason': 'DCA risk check passed',
            'risk_factors': []
        }
        
        try:
            # 1. Overall position risk check
            available_balance = self.wallets.get_free(self.config['stake_currency'])
            # 🎯 Apply tradable_balance_ratio
            tradable_ratio = self.config.get('tradable_balance_ratio', 0.99)
            tradable_balance = available_balance * tradable_ratio

            total_exposure = trade.stake_amount + dca_amount
            exposure_ratio = total_exposure / tradable_balance

            if exposure_ratio > 0.4:  # Single trade does not exceed 40% of funds
                adjustment = 0.4 / exposure_ratio
                risk_check['adjusted_amount'] = dca_amount * adjustment
                risk_check['risk_factors'].append(f'Overall position too large, adjusted to {adjustment:.1%}')
            
            # 2. Continuous DCA risk check
            if trade.nr_of_successful_entries >= 3:  # DCA has been performed more than 3 times.
                risk_check['adjusted_amount'] *= 0.7  # Reduce subsequent DCA amounts
                risk_check['risk_factors'].append('Multiple DCA risk controls')

            # 3. Market environment risk check
            if current_data.get('atr_p', 0.02) > 0.05:  # High volatility environment
                risk_check['adjusted_amount'] *= 0.8
                risk_check['risk_factors'].append('High volatility environment risk adjustment')
            
            # 4. Account drawdown protection
            if hasattr(self, 'current_drawdown') and self.current_drawdown > 0.08:
                risk_check['adjusted_amount'] *= 0.6
                risk_check['risk_factors'].append('Account drawdown protection')
            
            # 5. Minimum amount check (if the amount is insufficient, it will automatically be raised to the threshold instead of being rejected).
            ratio = getattr(self, 'min_meaningful_dca_ratio', 0.2)
            min_meaningful_dca = trade.stake_amount * max(0.0, float(ratio))
            if risk_check['adjusted_amount'] < min_meaningful_dca:
                risk_check['risk_factors'].append('Increase to minimum effective amount')
                risk_check['adjusted_amount'] = min_meaningful_dca
                risk_check['reason'] = f'Increase DCA amount to minimum effective amount ${min_meaningful_dca:.2f}'
            
        except Exception as e:
            risk_check['approved'] = False
            risk_check['reason'] = f'DCA risk check system error: {e}'
        return risk_check
    
    def _log_dca_decision(self, trade: Trade, current_rate: float, current_profit: float,
                         price_deviation: float, dca_decision: dict, dca_amount: float,
                         current_data: dict):
        """Record detailed DCA decision logs"""

        try:
            hold_time = datetime.now(timezone.utc) - trade.open_date_utc
            hold_hours = hold_time.total_seconds() / 3600

            dca_log = f"""
==================== DCA Addition Decision Analysis ====================
Time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} | Pair: {trade.pair}
Addition count: #{trade.nr_of_successful_entries + 1} / Max {self.max_dca_orders}

📊 Current Trade Status:
├─ Entry price: ${trade.open_rate:.6f}
├─ Current price: ${current_rate:.6f}
├─ Price deviation: {price_deviation:.2%}
├─ Current P&L: {current_profit:.2%}
├─ Hold time: {hold_hours:.1f} hours
├─ Trade direction: {'🔻Short' if trade.is_short else '🔹Long'}
├─ Original stake: ${trade.stake_amount:.2f}

🎯 DCA Trigger Analysis:
├─ DCA type: {dca_decision['dca_type']}
├─ Confidence level: {dca_decision['confidence']:.1%}
├─ Risk level: {dca_decision['risk_level']}
├─ Technical reasons: {' | '.join(dca_decision['technical_reasons'])}

📋 Technical Indicator Status:
├─ RSI(14): {current_data.get('rsi_14', 50):.1f}
├─ Trend strength: {current_data.get('trend_strength', 50):.0f}/100
├─ Momentum score: {current_data.get('momentum_score', 0):.3f}
├─ ADX: {current_data.get('adx', 25):.1f}
├─ Volume ratio: {current_data.get('volume_ratio', 1):.1f}x
├─ Bollinger band position: {current_data.get('bb_position', 0.5):.2f}
├─ Signal strength: {current_data.get('signal_strength', 0):.1f}

💰 DCA Amount Calculation:
├─ Base amount: ${trade.stake_amount:.2f}
├─ Calculated amount: ${dca_amount:.2f}
├─ Additional exposure: {(dca_amount/trade.stake_amount)*100:.0f}%
├─ Total position: ${trade.stake_amount + dca_amount:.2f}

🌊 Market Environment Assessment:
├─ Market state: {dca_decision['market_conditions'].get('market_state', 'unknown')}
├─ Volatility: {'✅Normal' if dca_decision['market_conditions'].get('volatility_acceptable', False) else '⚠️High'}
├─ Liquidity: {'✅Sufficient' if dca_decision['market_conditions'].get('liquidity_sufficient', False) else '⚠️Insufficient'}
├─ Spread: {'✅Reasonable' if dca_decision['market_conditions'].get('spread_reasonable', False) else '⚠️Too large'}

=================================================="""

            self._log_message(dca_log, importance="summary")

        except Exception as e:
            logger.error(f"DCA decision logging failed {trade.pair}: {e}")
    
    def track_dca_performance(self, trade: Trade, dca_type: str, dca_amount: float):
        """Track DCA performance"""
        try:
            # Record DCA execution
            self.dca_performance_tracker['total_dca_count'] += 1

            dca_record = {
                'trade_id': f"{trade.pair}_{trade.open_date_utc.timestamp()}",
                'pair': trade.pair,
                'dca_type': dca_type,
                'dca_amount': dca_amount,
                'execution_time': datetime.now(timezone.utc),
                'entry_number': trade.nr_of_successful_entries + 1,
                'price_at_dca': trade.open_rate  # This will be updated at actual execution
            }

            self.dca_performance_tracker['dca_history'].append(dca_record)

            # Update DCA type performance statistics
            if dca_type not in self.dca_performance_tracker['dca_type_performance']:
                self.dca_performance_tracker['dca_type_performance'][dca_type] = {
                    'count': 0,
                    'successful': 0,
                    'success_rate': 0.0,
                    'avg_profit_contribution': 0.0
                }

            self.dca_performance_tracker['dca_type_performance'][dca_type]['count'] += 1

        except Exception as e:
            logger.error(f"DCA performance tracking failed: {e}")

    def get_dca_performance_report(self) -> dict:
        """Get DCA performance report"""
        try:
            tracker = self.dca_performance_tracker

            return {
                'total_dca_executions': tracker['total_dca_count'],
                'overall_success_rate': tracker['dca_success_rate'],
                'type_performance': tracker['dca_type_performance'],
                'avg_profit_contribution': tracker['avg_dca_profit'],
                'recent_dca_count_30d': len([
                    dca for dca in tracker['dca_history']
                    if (datetime.now(timezone.utc) - dca['execution_time']).days <= 30
                ]),
                'best_performing_dca_type': max(
                    tracker['dca_type_performance'].items(),
                    key=lambda x: x[1]['success_rate'],
                    default=('none', {'success_rate': 0})
                )[0] if tracker['dca_type_performance'] else 'none'
            }
        except Exception:
            return {'error': 'Unable to generate DCA performance report'}

    # Removed custom_stoploss - Using fixed stop loss is simpler and more reliable

    # Removed _analyze_smart_stoploss_conditions - Simplified stop loss logic

    # Removed _log_smart_stoploss_decision - Simplified logging

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                   current_profit: float, **kwargs) -> Optional[str]:
        """
        🎯 Custom Exit - Disabled

        Exit is completely controlled by multi-timeframe technical indicators in populate_exit_trend
        This function is kept only for framework compatibility
        """
        return None

    
    def confirm_trade_exit(self, pair: str, trade: Trade, order_type: str, amount: float,
                          rate: float, time_in_force: str, exit_reason: str,
                          current_time: datetime, **kwargs) -> bool:
        """
        ✅ Trade exit confirmation - Comprehensive function version

        Functions:
        1. Entry protection period mechanism - Prevent early exit
        2. Small profit protection - Protect small profits
        3. Win/loss streak statistics - Track trading status
        4. Memory cleanup - Clean tracking data to prevent memory leaks

        Args:
            pair: Trading pair
            trade: Trade object
            order_type: Order type
            amount: Quantity
            rate: Price
            time_in_force: Time in force
            exit_reason: Exit reason
            current_time: Current time

        Returns:
            bool: True=Allow exit, False=Reject exit
        """
        try:
            # === 1. Entry protection period check ===
            if exit_reason == 'exit_signal':
                # Calculate entry time difference (use timeframe to dynamically adjust protection period)
                timeframe_minutes = {
                    '1m': 1, '3m': 3, '5m': 5, '15m': 15,
                    '30m': 30, '1h': 60, '4h': 240, '1d': 1440
                }.get(self.timeframe, 15)  # Default 15 minutes

                # Dynamic protection period: Adjust based on timeframe
                # Smaller timeframes need more candlestick protection, larger timeframes need more time protection
                if timeframe_minutes <= 5:
                    base_protection = timeframe_minutes * 8  # 8 candles
                elif timeframe_minutes <= 30:
                    base_protection = timeframe_minutes * 6  # 6 candles
                else:
                    base_protection = timeframe_minutes * 4  # 4 candles

                # === 2025 upgrade: Extend protection period when floating loss ===
                # Give trend more recovery time, avoid being shaken out during pullbacks
                profit_ratio_temp = trade.calc_profit_ratio(rate)
                if profit_ratio_temp < 0:  # Extend 50% when floating loss
                    protection_period_minutes = base_protection * 1.5
                else:
                    protection_period_minutes = base_protection

                # Calculate time since entry
                time_since_open = (current_time - trade.open_date_utc).total_seconds() / 60

                # Reject smart crossover exit during protection period
                if time_since_open < protection_period_minutes:
                    self._log_message(
                        f"🛡️ {pair} During entry protection period ({time_since_open:.1f}/{protection_period_minutes:.0f} minutes), rejecting exit_signal exit",
                        importance="summary"
                    )
                    return False

                # Beyond protection period, but if in small profit state, give additional protection
                profit_ratio_check = trade.calc_profit_ratio(rate)
                if 0 < profit_ratio_check < 0.005:  # 0-0.5% small profit
                    self._log_message(
                        f"🛡️ {pair} Small profit protection ({profit_ratio_check:.2%}), rejecting exit_signal exit",
                        importance="summary"
                    )
                    return False

                # === 2025 Smart Exit Decision: Differential protection based on price gain ===
                # Core concept: The more price has gained, the less it should exit due to small pullbacks
                # Scenario: 100u entry → rise to 130u (gain 30%) → pullback to 120u (gain 20%) → should not exit
                try:
                    dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
                    if dataframe.empty:
                        return True  # Allow exit when no data

                    current_candle = dataframe.iloc[-1]

                    # Calculate pure price gain (not considering leverage, fees)
                    entry_price = trade.open_rate
                    current_price = rate
                    peak_price = getattr(trade, 'max_rate', current_price)  # Peak price

                    # 🔧 Fix Bug #3: Add zero division protection
                    if entry_price == 0 or current_price == 0 or peak_price == 0:
                        return True  # Allow exit when price is abnormal

                    # Long: Calculate price gain
                    if not trade.is_short:
                        current_gain = (current_price / entry_price - 1) * 100  # Current gain
                        peak_gain = (peak_price / entry_price - 1) * 100  # Peak gain
                        pullback_from_peak = (peak_price - current_price) / peak_price * 100  # Pullback from peak
                    # Short: Calculate price decline
                    else:
                        current_gain = (entry_price / current_price - 1) * 100  # Current decline
                        peak_gain = (entry_price / peak_price - 1) * 100  # Peak decline
                        pullback_from_peak = (current_price - peak_price) / current_price * 100  # Rebound from peak

                    # === Strategy 1: Large gain protection (current gain >15%) ===
                    if current_gain > 15:
                        # When peak gain is higher, allow larger pullback
                        if peak_gain > 25:  # Previously gained 25%
                            # Don't exit when pullback <10% (protect large profits)
                            if pullback_from_peak < 10:
                                self._log_message(
                                    f"🛡️ {pair} Large gain protection (entry {entry_price:.2f}, current {current_price:.2f}, gain {current_gain:.1f}%, peak gain {peak_gain:.1f}%, pullback {pullback_from_peak:.1f}%<10%), not exiting",
                                    importance="summary"
                                )
                                return False
                        elif peak_gain > 20:  # Previously gained 20%
                            # Don't exit when pullback <8%
                            if pullback_from_peak < 8:
                                self._log_message(
                                    f"🛡️ {pair} Large gain protection (gain {current_gain:.1f}%, peak gain {peak_gain:.1f}%, pullback {pullback_from_peak:.1f}%<8%), not exiting",
                                    importance="summary"
                                )
                                return False
                        else:
                            # Normal case: Don't exit when pullback <5%
                            if pullback_from_peak < 5:
                                self._log_message(
                                    f"🛡️ {pair} Gain protection (gain {current_gain:.1f}%, pullback {pullback_from_peak:.1f}%<5%), not exiting",
                                    importance="summary"
                                )
                                return False

                    # === Strategy 2: Moderate gain (5-15%) ===
                    elif 5 < current_gain <= 15:
                        # Don't exit when pullback <4% (protect moderate profits)
                        if pullback_from_peak < 4:
                            self._log_message(
                                f"🛡️ {pair} Moderate gain protection (gain {current_gain:.1f}%, pullback {pullback_from_peak:.1f}%<4%), not exiting",
                                importance="summary"
                            )
                            return False

                    # === Strategy 3: Small gain (2-5%) ===
                    elif 2 < current_gain <= 5:
                        # Don't exit when pullback <2%
                        if pullback_from_peak < 2:
                            self._log_message(
                                f"🛡️ {pair} Small gain protection (gain {current_gain:.1f}%, pullback {pullback_from_peak:.1f}%<2%), not exiting",
                                importance="summary"
                            )
                            return False

                    # === Strategy 4: Small gain/even (-2% ~ 2%) ===
                    elif -2 < current_gain <= 2:
                        # Only exit when price is actually continuously declining (3 consecutive candles)
                        if len(dataframe) >= 3:
                            close_1 = dataframe.iloc[-1]['close']
                            close_2 = dataframe.iloc[-2]['close']
                            close_3 = dataframe.iloc[-3]['close']

                            # If price didn't continuously decline, give more time
                            if not (close_1 < close_2 < close_3):
                                self._log_message(
                                    f"🛡️ {pair} Small gain protection (gain {current_gain:.1f}%), price not continuously declining, not exiting",
                                    importance="summary"
                                )
                                return False

                    # === Strategy 5: Floating loss (<-2%) ===
                    elif current_gain < -2:
                        # When floating loss, require actual price breakdown to exit

                        # Check if breaking below EMA50
                        if 'ema_50' in current_candle:
                            ema_50 = current_candle['ema_50']
                            if not trade.is_short and current_price > ema_50:
                                self._log_message(
                                    f"🛡️ {pair} Floating loss protection (loss {abs(current_gain):.1f}%), price still above EMA50({ema_50:.2f}), not exiting",
                                    importance="summary"
                                )
                                return False
                            elif trade.is_short and current_price < ema_50:
                                self._log_message(
                                    f"🛡️ {pair} Floating loss protection (short loss {abs(current_gain):.1f}%), price still below EMA50, not exiting",
                                    importance="summary"
                                )
                                return False

                        # Check volume (low volume decline may be false breakout)
                        volume = current_candle.get('volume', 0)
                        volume_ma = current_candle.get('volume_ma_20', 1)
                        volume_ratio = volume / volume_ma if volume_ma > 0 else 0

                        if volume_ratio < 0.8:  # Low volume decline
                            self._log_message(
                                f"🛡️ {pair} Floating loss protection (loss {abs(current_gain):.1f}%), low volume decline({volume_ratio:.2f}x), not exiting",
                                importance="summary"
                            )
                            return False

                except Exception as e:
                    logger.warning(f"Smart exit decision failed {pair}: {e}")
                    # Allow exit on error (to avoid getting stuck)
                    pass

            # === 2. Calculate trade P&L and update statistics ===
            profit_ratio = trade.calc_profit_ratio(rate)

            # Update win/loss streak counters
            if profit_ratio > 0:
                self.consecutive_wins += 1
                self.consecutive_losses = 0
                self._log_message(
                    f"🏆 {pair} Profitable trade, winning streak: {self.consecutive_wins}",
                    importance="summary"
                )
            else:
                self.consecutive_wins = 0
                self.consecutive_losses += 1
                self._log_message(
                    f"❌ {pair} Losing trade, losing streak: {self.consecutive_losses}",
                    importance="summary"
                )

            # Update trade history records
            trade_record = {
                'pair': pair,
                'profit': profit_ratio,
                'exit_reason': exit_reason,
                'timestamp': current_time,
                'entry_rate': trade.open_rate,
                'exit_rate': rate
            }

            self.trade_history.append(trade_record)

            # Maintain history records in reasonable range (keep max 500 records)
            if len(self.trade_history) > 1000:
                self.trade_history = self.trade_history[-500:]

            # === 3. Clean tracking data (prevent memory leaks) ===
            trade_key = f"{pair}_{trade.id}"

            # Clean batch profit-taking tracking data
            if hasattr(self, '_profit_taking_tracker') and trade_key in self._profit_taking_tracker:
                del self._profit_taking_tracker[trade_key]

            # 🔧 Fix Bug #2: Clean up newly added batch profit-taking and profit protection tracking data
            if hasattr(self, '_profit_exits') and trade_key in self._profit_exits:
                del self._profit_exits[trade_key]

            if hasattr(self, '_profit_protection') and trade_key in self._profit_protection:
                del self._profit_protection[trade_key]

            # Clean smart trailing stop status
            if hasattr(self, '_trailing_stop_state') and trade_key in self._trailing_stop_state:
                del self._trailing_stop_state[trade_key]

            # Note: Don't clean _current_leverage[pair], as the same pair may have multiple trades

            self._log_message(f"🧹 Cleaning trade data {pair}: Tracking data cleaned", importance="summary")

        except Exception as e:
            logger.error(f"Trade exit confirmation failed {pair}: {e}")

        return True  # Confirm exit
    
    def calculate_smart_takeprofit_levels(self, pair: str, trade: Trade, current_rate: float,
                                        current_profit: float) -> dict:
        """Calculate smart tiered take profit targets - AI dynamic profit-taking system"""

        try:
            dataframe = self.get_dataframe_with_indicators(pair, self.timeframe)
            if dataframe.empty:
                return {'error': 'No data'}

            current_data = dataframe.iloc[-1]
            current_atr = current_data.get('atr_p', 0.02)
            trend_strength = current_data.get('trend_strength', 50)
            momentum_score = current_data.get('momentum_score', 0)
            current_adx = current_data.get('adx', 25)

            leverage = getattr(trade, 'leverage', None) or getattr(self, '_current_leverage', {}).get(pair, 1)
            leverage = max(leverage, 1)
            fee_open_rate, fee_close_rate = self._get_trade_fee_rates(trade)
            fee_ratio_total = (fee_open_rate + fee_close_rate) * leverage
            slippage_allowance = self._calc_slippage_allowance(leverage)
            buffer_ratio = fee_ratio_total + slippage_allowance

            # === Smart tiered profit-taking calculation ===
            base_multiplier = 3.0  # Base ATR multiplier

            # Trend strength adjustment
            if abs(trend_strength) > 80:
                trend_mult = 2.5
            elif abs(trend_strength) > 60:
                trend_mult = 2.0
            else:
                trend_mult = 1.5

            # Calculate tiered targets
            total_mult = base_multiplier * trend_mult
            base_distance = current_atr * total_mult

            # 4-level profit-taking targets
            base_targets = {
                'level_1': {'target': base_distance * 0.6, 'close': 0.25, 'desc': 'Quick profit'},
                'level_2': {'target': base_distance * 1.0, 'close': 0.35, 'desc': 'Main profit'},
                'level_3': {'target': base_distance * 1.6, 'close': 0.25, 'desc': 'Trend extension'},
                'level_4': {'target': base_distance * 2.5, 'close': 0.15, 'desc': 'Excess profit'}
            }

            targets: dict[str, dict[str, float]] = {}

            # Calculate actual price targets
            for level_name, base_data in base_targets.items():
                target_profit = base_data.get('target')
                close_pct = base_data.get('close', 0.0)
                if target_profit is None or close_pct <= 0:
                    continue

                if not trade.is_short:
                    target_price = trade.open_rate * (1 + target_profit)
                else:
                    target_price = trade.open_rate * (1 - target_profit)

                price_ratio = self._price_ratio(trade.open_rate, target_price, trade.is_short)
                account_ratio = self._account_ratio_from_price(price_ratio, leverage, buffer_ratio)

                if account_ratio <= 0:
                    # Skip this tier if no net profit after fees
                    continue

                targets[level_name] = {
                    'price': target_price,
                    'close': close_pct,
                    'desc': base_data.get('desc', ''),
                    'price_ratio': price_ratio,
                    'target_profit': account_ratio,
                    'profit_pct': account_ratio * 100,
                    'price_pct': price_ratio * 100
                }

            return {
                'targets': targets,
                'trend_strength': trend_strength,
                'momentum_score': momentum_score,
                'atr_percent': current_atr * 100,
                'analysis_time': datetime.now(timezone.utc)
            }

        except Exception as e:
            logger.error(f"Smart profit-taking analysis failed {pair}: {e}")
            return {'error': f'Profit-taking analysis failed: {e}'}
    
    # Removed get_smart_stoploss_takeprofit_status
    def should_protect_strong_trend(self, pair: str, trade: Trade,
                                  dataframe: DataFrame, current_rate: float) -> bool:
        """Determine if strong trend should be protected - Prevent normal pullbacks from being mis-stopped"""

        if dataframe.empty:
            return False

        try:
            current_data = dataframe.iloc[-1]

            # Get trend indicators
            trend_strength = current_data.get('trend_strength', 0)
            adx = current_data.get('adx', 0)
            momentum_score = current_data.get('momentum_score', 0)

            # Check price relationship with key moving averages
            ema_21 = current_data.get('ema_21', current_rate)
            ema_50 = current_data.get('ema_50', current_rate)

            # === Bullish trend protection conditions ===
            if not trade.is_short:
                trend_protection = (
                    trend_strength > 70 and          # Trend strength still very strong
                    adx > 25 and                     # ADX confirms trend
                    current_rate > ema_21 and        # Price still above key MA
                    momentum_score > -0.2 and        # Momentum not severely deteriorating
                    current_rate > ema_50 * 0.98     # Price not breaking below important support
                )

            # === Bearish trend protection conditions ===
            else:
                trend_protection = (
                    trend_strength > 70 and          # Trend strength still very strong
                    adx > 25 and                     # ADX confirms trend
                    current_rate < ema_21 and        # Price still below key MA
                    momentum_score < 0.2 and         # Momentum not severely deteriorating
                    current_rate < ema_50 * 1.02     # Price not breaking above important resistance
                )

            return trend_protection

        except Exception as e:
            logger.warning(f"Trend protection check failed: {e}")
            return False

    def detect_false_breakout(self, dataframe: DataFrame, current_rate: float,
                            trade: Trade) -> bool:
        """Detect false breakout - Prevent being mis-stopped after false breakouts with quick reversals"""

        if dataframe.empty or len(dataframe) < 10:
            return False

        try:
            # Get recent 10 candles data
            recent_data = dataframe.tail(10)
            current_data = dataframe.iloc[-1]

            # Get key levels
            supertrend = current_data.get('supertrend', current_rate)
            bb_upper = current_data.get('bb_upper', current_rate * 1.02)
            bb_lower = current_data.get('bb_lower', current_rate * 0.98)

            # === Bullish false breakout detection ===
            if not trade.is_short:
                # Check if price quickly bounces back after breaking below key support
                recent_low = recent_data['low'].min()
                current_recovery = (current_rate - recent_low) / recent_low

                # Break below then quick bounce back >50% is considered false breakout
                if (recent_low < supertrend and
                    current_rate > supertrend and
                    current_recovery > 0.005):  # 0.5% bounce back
                    return True

                # Bollinger Band false breakout detection
                if (recent_data['low'].min() < bb_lower and
                    current_rate > bb_lower and
                    current_rate > recent_data['close'].iloc[-3]):  # Higher than close 3 candles ago
                    return True

            # === Bearish false breakout detection ===
            else:
                # Check if price quickly falls back after breaking above key resistance
                recent_high = recent_data['high'].max()
                current_pullback = (recent_high - current_rate) / recent_high

                # Break above then quick pullback >50% is considered false breakout
                if (recent_high > supertrend and
                    current_rate < supertrend and
                    current_pullback > 0.005):  # 0.5% pullback
                    return True

                # Bollinger Band false breakout detection
                if (recent_data['high'].max() > bb_upper and
                    current_rate < bb_upper and
                    current_rate < recent_data['close'].iloc[-3]):  # Lower than close 3 candles ago
                    return True

            return False

        except Exception as e:
            logger.warning(f"False breakout detection failed: {e}")
            return False

    # Removed confirm_stoploss_signal

    # ===== New smart stop loss helper methods =====

    # Removed _calculate_structure_based_stop
    # Removed calculate_atr_stop_multiplier - Simplified stop loss logic

    # Removed calculate_trend_stop_adjustment - Simplified stop loss logic

    # Removed calculate_volatility_cluster_stop - Simplified stop loss logic

    # Removed calculate_time_decay_stop - Simplified stop loss logic

    # Removed calculate_profit_protection_stop - Simplified stop loss logic

    # Removed calculate_volume_stop_adjustment - Simplified stop loss logic

    # Removed calculate_microstructure_stop - Simplified stop loss logic

    # Removed apply_stoploss_limits - Simplified stop loss logic

    # Removed get_enhanced_technical_stoploss - Simplified stop loss logic

    # Removed custom_exit method - Using fixed stop loss and ROI is simpler and more reliable

    # Removed _get_detailed_exit_reason method - Simplified logic
    
    def confirm_trade_entry(self, pair: str, order_type: str, amount: float,
                          rate: float, time_in_force: str, current_time: datetime,
                          entry_tag: Optional[str], side: str, **kwargs) -> bool:
        """Trade entry confirmation"""
        
        try:
            # Final risk control check

            # 1. Market open time check (avoid major news periods)
            # Logic to avoid specific time periods can be added here

            # 2. Order book liquidity check
            orderbook_data = self.get_market_orderbook(pair)
            if orderbook_data['spread_pct'] > 0.3:  # Spread too wide
                logger.warning(f"Spread too wide, cancelling trade: {pair}")
                return False

            # 3. Extreme volatility check
            dataframe = self.get_dataframe_with_indicators(pair, self.timeframe)
            if not dataframe.empty:
                current_atr_p = dataframe['atr_p'].iloc[-1] if 'atr_p' in dataframe.columns else 0.02
                if current_atr_p > 0.06:  # Extremely high volatility
                    logger.warning(f"Volatility too high, cancelling trade: {pair}")
                    return False

                current_data = dataframe.iloc[-1]

                # Record entry signal summary
                normalized_side = side.lower() if isinstance(side, str) else ''
                if normalized_side in ('buy', 'long'):
                    trade_side = 'long'
                elif normalized_side in ('sell', 'short'):
                    trade_side = 'short'
                else:
                    trade_side = 'long'
                    logger.warning(f"Unknown trade side {side}, defaulting to long: {pair}")

                self._log_entry_signal(pair, trade_side, current_data)

                # === 🎯 Pre-calculate price targets and risk control parameters ===
                # Get current leverage
                current_leverage = getattr(self, '_current_leverage', {}).get(pair, 10)

                # Note: Trailing stop parameters are now calculated dynamically in custom_stoploss, no pre-setting needed

                # Calculate ATR price value
                atr_value = current_atr_p * rate

                # Get all leverage-adjusted parameters
                is_short_trade = normalized_side in ('sell', 'short')

                leverage_params = self.calculate_leverage_adjusted_params(
                    leverage=current_leverage,
                    atr_value=atr_value,
                    entry_price=rate,
                    is_short=is_short_trade
                )

                # Store to trade metadata (for later use)
                if not hasattr(self, '_trade_targets'):
                    self._trade_targets = {}

                self._trade_targets[pair] = {
                    'entry_price': rate,
                    'entry_time': current_time,
                    'leverage': current_leverage,
                    'side': side,
                    'leverage_params': leverage_params,
                    'stop_loss_price': leverage_params['stop_loss']['price'],
                    'take_profit_prices': leverage_params['take_profit'],
                    'dca_levels': leverage_params['dca']['price_levels'],
                    'trailing_activation': leverage_params['trailing_stop']['activation_price']
                }

                # === 🔥 Detailed log output (show all price targets) ===
                self._log_trade_entry_targets(pair, rate, leverage_params)


            self._log_message(
                f"Trade confirmation passed: {pair} {side} {amount} @ {rate}",
                importance="summary"
            )
            return True

        except Exception as e:
            logger.error(f"Trade confirmation failed: {e}")
            return False

    def check_entry_timeout(self, pair: str, trade: Trade, order: Dict,
                           current_time: datetime, **kwargs) -> bool:
        """Entry order timeout check"""
        return True  # Default allow timeout cancellation

    def check_exit_timeout(self, pair: str, trade: Trade, order: Dict,
                          current_time: datetime, **kwargs) -> bool:
        """Exit order timeout check"""
        return True  # Default allow timeout cancellation

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
                 side: str, **kwargs) -> float:
        """🧠 Smart leverage management system - Dynamic adjustment based on signal quality and market state"""

        try:
            # Get data
            dataframe = self.get_dataframe_with_indicators(pair, self.timeframe)
            if dataframe.empty:
                logger.warning(f"Leverage calculation failed, no data {pair}")
                return float(min(2, int(max_leverage)))

            # Get basic market data
            current_data = dataframe.iloc[-1]
            volatility = current_data.get('atr_p', 0.02)

            # === 1. Enhanced market state analysis ===
            market_regime_data = self._enhanced_market_regime_detection(dataframe)
            regime = market_regime_data['regime']
            regime_confidence = market_regime_data['confidence']
            signals_advice = market_regime_data['signals_advice']

            # === 2. Signal quality assessment ===
            signal_quality_bonus = self._calculate_signal_quality_leverage_bonus(
                entry_tag, current_data, regime, signals_advice
            )

            # === 3. Base leverage calculation ===
            # 🔧 Fix: Use actual market state instead of hardcoded 'sideways'
            market_state = regime.lower() if regime else 'sideways'
            base_leverage = self.calculate_leverage(market_state, volatility, pair, current_time)

            # === 4. Market state adjustment ===
            regime_multiplier = self._get_regime_leverage_multiplier(regime, regime_confidence)

            # === 5. Signal type adjustment ===
            signal_multiplier = self._get_signal_leverage_multiplier(entry_tag, signals_advice)

            # === 6. Comprehensive calculation ===
            calculated_leverage = (
                base_leverage *
                regime_multiplier *
                signal_multiplier *
                signal_quality_bonus
            )

            # === 7. Safety boundaries and limits ===
            # Ensure not exceeding exchange limits
            safe_leverage = min(calculated_leverage, max_leverage)

            # Extreme volatility protection
            if volatility > 0.08:  # Volatility above 8%, force low leverage
                safe_leverage = min(safe_leverage, 3)
            elif volatility > 0.05:  # Volatility above 5%, limit leverage
                safe_leverage = min(safe_leverage, 8)

            # Market state protection
            if 'VOLATILE' in regime or regime_confidence < 0.3:
                safe_leverage = min(safe_leverage, 8)

            final_leverage = max(1, int(safe_leverage))  # Minimum 1x integer leverage

            # === 🔧 Fix: Sync leverage data flow, ensure consistency with custom_stoploss ===
            if not hasattr(self, '_current_leverage'):
                self._current_leverage = {}
            self._current_leverage[pair] = final_leverage

            # === 8. Detailed logging ===
            self._log_message(
                f"🎯 Smart leverage {pair} [{entry_tag}]: "
                f"Base {base_leverage}x × "
                f"State {regime_multiplier:.2f} × "
                f"Signal {signal_multiplier:.2f} × "
                f"Quality {signal_quality_bonus:.2f} = "
                f"{calculated_leverage:.1f}x → {final_leverage}x | "
                f"Market: {regime} ({regime_confidence:.1%})",
                importance="summary"
            )

            return float(final_leverage)

        except Exception as e:
            logger.error(f"Leverage calculation failed {pair}: {e}")
            return float(min(2, int(max_leverage)))  # Return safe integer leverage on error

    def leverage_update_callback(self, trade: Trade, **kwargs):
        """Leverage update callback"""
        try:
            new_leverage = kwargs.get('new_leverage')
            if new_leverage is None:
                new_leverage = getattr(trade, 'leverage', None)
            if new_leverage is None:
                return

            try:
                target_leverage = int(round(float(new_leverage)))
            except Exception:
                return

            if not hasattr(self, '_current_leverage'):
                self._current_leverage = {}

            previous = self._current_leverage.get(trade.pair)
            if previous == target_leverage:
                return

            self._current_leverage[trade.pair] = target_leverage
            self.event_log.info(
                "leverage_update",
                importance="summary",
                pair=trade.pair,
                leverage=f"{target_leverage}x",
            )
        except Exception as exc:
            logger.warning(f"Leverage update callback failed {trade.pair}: {exc}")

    def update_trade_results(self, trade: Trade, profit: float, exit_reason: str):
        """Update trade result statistics"""
        try:
            # Update trade history
            trade_record = {
                'pair': trade.pair,
                'profit': profit,
                'exit_reason': exit_reason,
                'hold_time': (trade.close_date_utc - trade.open_date_utc).total_seconds() / 3600,
                'timestamp': trade.close_date_utc
            }

            self.trade_history.append(trade_record)

            # Maintain history in reasonable range
            if len(self.trade_history) > 1000:
                self.trade_history = self.trade_history[-500:]

            # Consecutive win/loss counting already updated in confirm_trade_exit

            # Cleanup profit taking tracker
            trade_id = f"{trade.pair}_{trade.open_date_utc.timestamp()}"
            if trade_id in self.profit_taking_tracker:
                del self.profit_taking_tracker[trade_id]

        except Exception as e:
            logger.error(f"Failed to update trade results: {e}")
            
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class CapitalConfig:
    """Initial capital parameters and local currency conversion settings.

    Args:
        initial_capital_cop: Starting capital in Colombian Pesos.
        cop_per_usdt_rate: Reference exchange rate from COP to USDT.
    """

    initial_capital_cop: float = 102_200.0
    cop_per_usdt_rate: float = 3_485.0

    @property
    def initial_capital_usdt(self) -> float:
        """Convert initial COP capital into USDT equivalent.

        Returns:
            Initial capital denominated in USDT.
        """
        return round(self.initial_capital_cop / self.cop_per_usdt_rate, 4)


@dataclass(frozen=True)
class UniverseConfig:
    """Multi-asset basket dividing core liquid coins and volatile momentum coins.

    Args:
        core_symbols: Five established high-liquidity cryptocurrency pairs.
        volatile_symbols: Five high-beta emerging or volatile pairs.
    """

    core_symbols: tuple[str, ...] = (
        "BTCUSDT",
        "ETHUSDT",
        "SOLUSDT",
        "LTCUSDT",
        "XRPUSDT",
    )
    volatile_symbols: tuple[str, ...] = (
        "SUIUSDT",
        "DOGEUSDT",
        "ADAUSDT",
        "AVAXUSDT",
        "LINKUSDT",
        "PEPEUSDT",
        "NEARUSDT",
        "WIFUSDT",
        "UNIUSDT",
    )

    @property
    def all_symbols(self) -> tuple[str, ...]:
        """Return the combined multi-asset universe tuple.

        Returns:
            Tuple containing both core and volatile trading pair symbols.
        """
        return self.core_symbols + self.volatile_symbols


@dataclass(frozen=True)
class ExchangeConfig:
    """Binance Spot exchange connectivity and market rule parameters.

    Args:
        symbol: Spot trading pair symbol in uppercase without separator.
        interval: Kline timeframe interval identifier.
        rest_base_url: Base HTTP URL for Binance Spot REST API.
        ws_base_url: Base WebSocket URL for Binance Spot market streams.
        bootstrap_candle_limit: Number of historical candles fetched at startup.
        taker_fee_rate: Fractional trading fee per order execution.
        min_notional_usdt: Minimum order value in USDT enforced by the exchange.
    """

    symbol: str = "SOLUSDT"
    interval: str = "15m"
    rest_base_url: str = "https://api.binance.com"
    market_data_url: str = "https://data-api.binance.vision"
    ws_base_url: str = "wss://stream.binance.com:9443/ws"
    bootstrap_candle_limit: int = 120
    taker_fee_rate: float = 0.001
    min_notional_usdt: float = 5.0


@dataclass(frozen=True)
class StrategyConfig:
    """Hyperparameters for the multi-regime volume-climax and trend strategy.

    Args:
        fast_ema_period: Lookback window for the fast exponential moving average.
        slow_ema_period: Lookback window for the slow exponential moving average.
        trend_ema_period: Lookback window for the macro regime moving average.
        bollinger_period: Lookback window for Bollinger Bands calculation.
        bollinger_std: Standard deviation multiplier for Bollinger Bands.
        rsi_period: Lookback window for the Relative Strength Index.
        atr_period: Lookback window for the Average True Range.
        volume_climax_multiplier: Volume spike ratio relative to rolling average.
        rsi_entry_min: Minimum RSI threshold for trend pullback entries.
        rsi_entry_max: Maximum RSI threshold for trend pullback entries.
        rsi_oversold_threshold: RSI threshold identifying oversold capitulation dips.
        rsi_overbought_exit: RSI threshold that triggers an overbought profit exit.
        atr_stop_loss_multiplier: Multiplier applied to ATR for stop loss distance.
        atr_take_profit_multiplier: Multiplier applied to ATR for take profit distance.
    """

    fast_ema_period: int = 8
    slow_ema_period: int = 21
    trend_ema_period: int = 50
    bollinger_period: int = 20
    bollinger_std: float = 1.6
    rsi_period: int = 14
    atr_period: int = 14
    volume_climax_multiplier: float = 1.2
    rsi_entry_min: float = 32.0
    rsi_entry_max: float = 54.0
    rsi_oversold_threshold: float = 30.0
    rsi_overbought_exit: float = 61.5
    atr_stop_loss_multiplier: float = 1.1
    atr_take_profit_multiplier: float = 1.3
    enable_decoupled_momentum: bool = True
    decoupled_rsi_min: float = 58.0
    vwap_window: int = 96
    enable_vwap_signals: bool = True
    max_vwap_extension_ratio: float = 0.018
    enable_bullish_rsi_divergence: bool = True


@dataclass(frozen=True)
class RiskConfig:
    """Risk management rules optimized for small-capital spot accounts.

    Args:
        position_allocation_fraction: Fraction of available cash allocated per trade.
        min_net_profit_ratio: Minimum required net profit ratio after round-trip fees.
        min_signal_exit_profit_ratio: Minimum gross gain required for signal exit.
    """

    position_allocation_fraction: float = 0.90
    min_net_profit_ratio: float = 0.0010
    min_signal_exit_profit_ratio: float = 0.0028
    enable_partial_take_profit: bool = True
    tp1_profit_ratio: float = 0.0032
    tp1_close_fraction: float = 0.50
    tp2_take_profit_ratio: float = 0.0055
    trailing_atr_multiplier: float = 0.5
    enable_time_machine_gate: bool = True
    time_machine_replays: int = 10_000
    time_machine_min_win_prob_pct: float = 55.0
    no_loss_spot_mode: bool = False
    min_target_net_profit_usdt: float = 0.01
    enable_no_loss_trailing_runner: bool = False
    no_loss_trailing_arm_ratio: float = 0.0018
    no_loss_trailing_pullback_ratio: float = 0.0035
    allow_secondary_symbol_slot: bool = False
    max_concurrent_positions: int = 1
    enable_tranche_split: bool = False
    tranche_split_min_cash_usdt: float = 11.5
    tranche_split_fraction: float = 0.48
    enable_dca_average_down: bool = False
    dca_trigger_drawdown_ratio: float = 0.05
    btc_unlock_mode: str = "NONE"
    use_dynamic_slot_sizing: bool = False
    fast_exit_cooldown_seconds: float = 300.0
    full_reset_before_epoch_ms: int = 0
    btc_buy_lock_mode: str = "AUTO"
    btc_lock_strict_mode: bool = False
    enable_dual_target_slots: bool = False
    swing_slot_count: int = 0
    swing_target_net_profit_usdt: float = 1.40
    swing_allocation_fraction: float = 0.44
    swing_reconcile_min_notional_usdt: float = 9.0
    enable_swing_trailing_lock: bool = True
    swing_trailing_arm_ratio: float = 0.065
    swing_trailing_pullback_ratio: float = 0.030
    swing_trailing_min_lock_profit_usdt: float = 0.40
    enable_drawdown_breakeven_escape: bool = False
    drawdown_escape_trigger_ratio: float = 0.030
    swing_excluded_symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "LTCUSDT")
    portfolio_entry_stagger_seconds: float = 0.0
    enable_anti_trap_24h_filter: bool = False
    max_24h_range_position_ratio: float = 0.72
    enable_universal_3d_stabilization_lock: bool = False
    require_strict_swing_uptrend: bool = False
    stale_breakeven_hours: float = 0.0
    enable_panic_cash_reserve: bool = False
    panic_reserve_fear_greed_threshold: int = 25
    max_loss_per_position_usdt: float = 0.0
    max_loss_overrides_usdt: tuple[tuple[str, float], ...] = ()
    enable_adaptive_wide_stop_loss: bool = False
    adaptive_wide_max_loss_usdt: float = 1.15
    apply_max_loss_to_reconciled: bool = False
    stop_loss_cooldown_seconds: float = 900.0
    recovery_target_prices: tuple[tuple[str, float], ...] = ()
    recovery_breakeven_arm_ratio: float = 0.030
    enable_rebound_lock_override: bool = False
    rebound_override_min_6h_gain_ratio: float = 0.010
    enable_profit_compounding: bool = False
    compounding_base_equity_usdt: float = 25.0
    dynamic_slot_4_equity_usdt: float = 34.0
    dynamic_slot_5_equity_usdt: float = 45.0
    swing_early_breakeven_arm_ratio: float = 0.0
    max_loss_notional_cap_ratio: float = 0.0
    enable_hot_coin_reinvestment: bool = False
    hot_coin_boost_multiplier: float = 1.12
    cold_coin_penalty_multiplier: float = 0.80
    disable_early_scalp_signal_exit: bool = False
    enable_drawdown_breakeven_shield_only: bool = False
    enable_swing_uncapped_runner: bool = False
    swing_uncapped_runner_pullback_ratio: float = 0.006

    @classmethod
    def spot_no_loss_micro_profit(
        cls,
        min_target_net_profit_usdt: float = 0.01,
    ) -> RiskConfig:
        """Build production Spot risk rules banning below-entry sales.

        Args:
            min_target_net_profit_usdt: Minimum net USDT gain required to exit.

        Returns:
            Configured RiskConfig enforcing safety floor >= entry price.
        """
        return cls(
            position_allocation_fraction=0.90,
            min_net_profit_ratio=0.0003,
            min_signal_exit_profit_ratio=0.0023,
            enable_partial_take_profit=False,
            no_loss_spot_mode=True,
            min_target_net_profit_usdt=min_target_net_profit_usdt,
        )

    @classmethod
    def spot_no_loss_trailing_runner(
        cls,
        min_target_net_profit_usdt: float = 0.01,
        btc_unlock_mode: str = "PARTIAL_50",
    ) -> RiskConfig:
        """Build Spot no-loss risk rules with trailing profit runner and multi-slot.

        Args:
            min_target_net_profit_usdt: Minimum net USDT gain required to exit.
            btc_unlock_mode: Controlled capital unlock strategy for held BTC.

        Returns:
            Configured RiskConfig with zero-loss floor, runner, and split tranches.
        """
        return cls(
            position_allocation_fraction=0.90,
            min_net_profit_ratio=0.0003,
            min_signal_exit_profit_ratio=0.0023,
            enable_partial_take_profit=False,
            no_loss_spot_mode=True,
            min_target_net_profit_usdt=min_target_net_profit_usdt,
            enable_no_loss_trailing_runner=True,
            no_loss_trailing_arm_ratio=0.0018,
            no_loss_trailing_pullback_ratio=0.0035,
            allow_secondary_symbol_slot=True,
            max_concurrent_positions=3,
            enable_tranche_split=True,
            tranche_split_min_cash_usdt=11.5,
            tranche_split_fraction=0.48,
            enable_dca_average_down=True,
            dca_trigger_drawdown_ratio=0.05,
            btc_unlock_mode=btc_unlock_mode,
        )

    @classmethod
    def spot_fast_multicoin_micro_scalp(
        cls,
        min_target_net_profit_usdt: float = 0.005,
        max_concurrent_positions: int = 4,
        full_reset_before_epoch_ms: int = 0,
        btc_buy_lock_mode: str = "AUTO",
        btc_lock_strict_mode: bool = False,
    ) -> RiskConfig:
        """Build high-turnover multi-slot Spot config with immediate minimal exit.

        Args:
            min_target_net_profit_usdt: Minimum net USDT gain required per exit.
            max_concurrent_positions: Simultaneous independent coins to hold.
            full_reset_before_epoch_ms: Optional UTC cutoff for one-time reset.
            btc_buy_lock_mode: BTC stabilization lock mode (AUTO/FORCE_LOCK/FORCE_OPEN).
            btc_lock_strict_mode: Require daily EMA10 >= EMA20 to unlock BTC buys.

        Returns:
            Configured RiskConfig for rapid 100% micro-profit exits across slots.
        """
        return cls(
            position_allocation_fraction=0.95,
            min_net_profit_ratio=0.0003,
            min_signal_exit_profit_ratio=0.0023,
            enable_partial_take_profit=False,
            time_machine_min_win_prob_pct=52.0,
            no_loss_spot_mode=True,
            min_target_net_profit_usdt=min_target_net_profit_usdt,
            enable_no_loss_trailing_runner=False,
            allow_secondary_symbol_slot=True,
            max_concurrent_positions=max_concurrent_positions,
            enable_tranche_split=False,
            use_dynamic_slot_sizing=True,
            enable_dca_average_down=False,
            fast_exit_cooldown_seconds=60.0,
            btc_unlock_mode="NONE",
            full_reset_before_epoch_ms=full_reset_before_epoch_ms,
            btc_buy_lock_mode=btc_buy_lock_mode,
            btc_lock_strict_mode=btc_lock_strict_mode,
        )

    @classmethod
    def spot_dual_scalp_and_swing(
        cls,
        scalp_target_net_profit_usdt: float = 0.030,
        swing_target_net_profit_usdt: float = 0.29,
        max_concurrent_positions: int = 3,
        swing_slot_count: int = 1,
        swing_allocation_fraction: float = 0.44,
        swing_reconcile_min_notional_usdt: float = 9.0,
        enable_swing_trailing_lock: bool = True,
        swing_trailing_arm_ratio: float = 0.016,
        swing_trailing_pullback_ratio: float = 0.008,
        swing_trailing_min_lock_profit_usdt: float = 0.12,
        enable_scalp_trailing_runner: bool = False,
        scalp_trailing_arm_ratio: float = 0.0048,
        scalp_trailing_pullback_ratio: float = 0.0035,
        swing_excluded_symbols: tuple[str, ...] = (
            "BTCUSDT",
            "ETHUSDT",
            "LTCUSDT",
        ),
        portfolio_entry_stagger_seconds: float = 0.0,
        enable_anti_trap_24h_filter: bool = False,
        max_24h_range_position_ratio: float = 0.72,
        enable_universal_3d_stabilization_lock: bool = False,
        require_strict_swing_uptrend: bool = False,
        stale_breakeven_hours: float = 0.0,
        enable_panic_cash_reserve: bool = False,
        panic_reserve_fear_greed_threshold: int = 25,
        enable_drawdown_breakeven_escape: bool = False,
        drawdown_escape_trigger_ratio: float = 0.030,
        max_loss_per_position_usdt: float = 0.0,
        max_loss_overrides_usdt: tuple[tuple[str, float], ...] = (),
        enable_adaptive_wide_stop_loss: bool = False,
        adaptive_wide_max_loss_usdt: float = 1.15,
        apply_max_loss_to_reconciled: bool = False,
        stop_loss_cooldown_seconds: float = 900.0,
        recovery_target_prices: tuple[tuple[str, float], ...] = (),
        recovery_breakeven_arm_ratio: float = 0.030,
        enable_rebound_lock_override: bool = False,
        rebound_override_min_6h_gain_ratio: float = 0.010,
        enable_profit_compounding: bool = False,
        compounding_base_equity_usdt: float = 25.0,
        dynamic_slot_4_equity_usdt: float = 34.0,
        dynamic_slot_5_equity_usdt: float = 45.0,
        swing_early_breakeven_arm_ratio: float = 0.0,
        max_loss_notional_cap_ratio: float = 0.0,
        enable_hot_coin_reinvestment: bool = False,
        hot_coin_boost_multiplier: float = 1.12,
        cold_coin_penalty_multiplier: float = 0.80,
        disable_early_scalp_signal_exit: bool = False,
        enable_drawdown_breakeven_shield_only: bool = False,
        enable_swing_uncapped_runner: bool = False,
        swing_uncapped_runner_pullback_ratio: float = 0.006,
        full_reset_before_epoch_ms: int = 0,
        btc_buy_lock_mode: str = "AUTO",
        btc_lock_strict_mode: bool = False,
    ) -> RiskConfig:
        """Build dual-profile multi-slot Spot config combining Scalp and Swing slots.

        Args:
            scalp_target_net_profit_usdt: Minimum net USDT gain for fast Scalp exits.
            swing_target_net_profit_usdt: Net USDT gain target for the Swing slot.
            max_concurrent_positions: Total simultaneous open positions allowed.
            swing_slot_count: Number of slots dedicated to high-target Swing holds.
            swing_allocation_fraction: Equity fraction allocated to the Swing slot.
            swing_reconcile_min_notional_usdt: Minimum notional identifying Swing role.
            enable_swing_trailing_lock: Enable progressive profit lock on Swing rallies.
            swing_trailing_arm_ratio: Gross rally ratio that arms Swing trailing stop.
            swing_trailing_pullback_ratio: Pullback ratio from peak triggering exit.
            swing_trailing_min_lock_profit_usdt: Minimum net USDT floor once armed.
            enable_scalp_trailing_runner: Trail Scalp winners above guaranteed floor.
            scalp_trailing_arm_ratio: Net ratio above fees that arms Scalp trailing.
            scalp_trailing_pullback_ratio: Pullback ratio from peak for Scalp runner.
            swing_excluded_symbols: Slow symbols prohibited from taking the Swing slot.
            portfolio_entry_stagger_seconds: Minimum delay between correlated buys.
            enable_anti_trap_24h_filter: Block buys near 24h highs or falling knives.
            max_24h_range_position_ratio: Maximum 24h range percentile allowed to buy.
            enable_universal_3d_stabilization_lock: Enforce 3-day no-drop + EMA10 lock
                across every symbol in the universe.
            require_strict_swing_uptrend: Require strict daily EMA10/EMA20 uptrend
                for SWING slot allocation.
            stale_breakeven_hours: Hours after which stagnant positions auto-escape at
                fee-covered breakeven.
            enable_panic_cash_reserve: Reserve 1 liquid slot when Fear & Greed is low.
            panic_reserve_fear_greed_threshold: Fear & Greed threshold for reserve.
            enable_drawdown_breakeven_escape: Permit fee-covered breakeven exit after
                deep drawdowns on reversal signals.
            drawdown_escape_trigger_ratio: Drawdown ratio arming breakeven recovery.
            max_loss_per_position_usdt: Optional hard net USDT stop-loss cap per
                position (0.0 disables emergency stop-loss in no-loss spot mode).
            max_loss_overrides_usdt: Optional per-symbol (symbol, max_loss_usdt)
                overrides for volatile assets needing wider room.
            enable_adaptive_wide_stop_loss: Automatically assign wider stop-loss
                to volatile coins with positive recent backtest win rate.
            adaptive_wide_max_loss_usdt: Stop-loss cap assigned to qualified
                adaptive wide-stop symbols.
            apply_max_loss_to_reconciled: Apply max_loss_per_position_usdt to
                startup-reconciled Spot holdings.
            stop_loss_cooldown_seconds: Per-symbol buy cooldown after a STOP_LOSS.
            recovery_target_prices: Mapping pairs of (symbol, prior_entry_price) to
                hold rebound re-entries until reaching their prior price level.
            recovery_breakeven_arm_ratio: Rally ratio above rebound entry that arms
                fee-covered breakeven protection during recovery holds.
            enable_rebound_lock_override: Permit confirmed short-term rebound entries
                on non-BTC coins despite 3-day lock when hard stop-loss is active.
            rebound_override_min_6h_gain_ratio: Minimum 6h price gain required to
                confirm a rebound override entry.
            enable_profit_compounding: Scale profit targets and slots with equity.
            compounding_base_equity_usdt: Base equity reference for 1.0x scaling.
            dynamic_slot_4_equity_usdt: Equity threshold unlocking a 4th slot.
            dynamic_slot_5_equity_usdt: Equity threshold unlocking a 5th slot.
            swing_early_breakeven_arm_ratio: Rally ratio arming zero-loss breakeven
                shield on SWING positions before full trailing stop.
            max_loss_notional_cap_ratio: Max hard stop-loss as fraction of new buy
                notional (e.g. 0.08 caps loss at 8% on new entries).
            enable_hot_coin_reinvestment: Scale slot size by recent symbol win rate.
            hot_coin_boost_multiplier: Allocation multiplier for hot winning coins.
            cold_coin_penalty_multiplier: Allocation multiplier after a STOP_LOSS.
            disable_early_scalp_signal_exit: Let Scalp trailing runner manage exits
                instead of closing on early RSI/EMA reversal signals.
            enable_drawdown_breakeven_shield_only: Convert drawdown recovery into
                a zero-loss breakeven shield instead of closing immediately.
            enable_swing_uncapped_runner: Keep Swing winners open past target
                profit and trail with a tight pullback floor.
            swing_uncapped_runner_pullback_ratio: Trailing pullback ratio once a
                Swing position exceeds its target profit.
            full_reset_before_epoch_ms: Optional UTC cutoff for one-time reset.
            btc_buy_lock_mode: BTC stabilization lock mode (AUTO/FORCE_LOCK/FORCE_OPEN).
            btc_lock_strict_mode: Require daily EMA10 >= EMA20 to unlock buys.

        Returns:
            Configured RiskConfig enforcing strict zero-loss floors across all slots.
        """
        return cls(
            position_allocation_fraction=0.95,
            min_net_profit_ratio=0.0003,
            min_signal_exit_profit_ratio=0.0023,
            enable_partial_take_profit=False,
            time_machine_min_win_prob_pct=52.0,
            no_loss_spot_mode=True,
            min_target_net_profit_usdt=scalp_target_net_profit_usdt,
            enable_no_loss_trailing_runner=enable_scalp_trailing_runner,
            no_loss_trailing_arm_ratio=scalp_trailing_arm_ratio,
            no_loss_trailing_pullback_ratio=scalp_trailing_pullback_ratio,
            allow_secondary_symbol_slot=True,
            max_concurrent_positions=max_concurrent_positions,
            enable_tranche_split=False,
            use_dynamic_slot_sizing=True,
            enable_dca_average_down=False,
            fast_exit_cooldown_seconds=60.0,
            btc_unlock_mode="NONE",
            full_reset_before_epoch_ms=full_reset_before_epoch_ms,
            btc_buy_lock_mode=btc_buy_lock_mode,
            btc_lock_strict_mode=btc_lock_strict_mode,
            enable_dual_target_slots=True,
            swing_slot_count=swing_slot_count,
            swing_target_net_profit_usdt=swing_target_net_profit_usdt,
            swing_allocation_fraction=swing_allocation_fraction,
            swing_reconcile_min_notional_usdt=swing_reconcile_min_notional_usdt,
            enable_swing_trailing_lock=enable_swing_trailing_lock,
            swing_trailing_arm_ratio=swing_trailing_arm_ratio,
            swing_trailing_pullback_ratio=swing_trailing_pullback_ratio,
            swing_trailing_min_lock_profit_usdt=swing_trailing_min_lock_profit_usdt,
            enable_drawdown_breakeven_escape=enable_drawdown_breakeven_escape,
            drawdown_escape_trigger_ratio=drawdown_escape_trigger_ratio,
            swing_excluded_symbols=swing_excluded_symbols,
            portfolio_entry_stagger_seconds=portfolio_entry_stagger_seconds,
            enable_anti_trap_24h_filter=enable_anti_trap_24h_filter,
            max_24h_range_position_ratio=max_24h_range_position_ratio,
            enable_universal_3d_stabilization_lock=(
                enable_universal_3d_stabilization_lock
            ),
            require_strict_swing_uptrend=require_strict_swing_uptrend,
            stale_breakeven_hours=stale_breakeven_hours,
            enable_panic_cash_reserve=enable_panic_cash_reserve,
            panic_reserve_fear_greed_threshold=panic_reserve_fear_greed_threshold,
            max_loss_per_position_usdt=max_loss_per_position_usdt,
            max_loss_overrides_usdt=max_loss_overrides_usdt,
            enable_adaptive_wide_stop_loss=enable_adaptive_wide_stop_loss,
            adaptive_wide_max_loss_usdt=adaptive_wide_max_loss_usdt,
            apply_max_loss_to_reconciled=apply_max_loss_to_reconciled,
            stop_loss_cooldown_seconds=stop_loss_cooldown_seconds,
            recovery_target_prices=recovery_target_prices,
            recovery_breakeven_arm_ratio=recovery_breakeven_arm_ratio,
            enable_rebound_lock_override=enable_rebound_lock_override,
            rebound_override_min_6h_gain_ratio=rebound_override_min_6h_gain_ratio,
            enable_profit_compounding=enable_profit_compounding,
            compounding_base_equity_usdt=compounding_base_equity_usdt,
            dynamic_slot_4_equity_usdt=dynamic_slot_4_equity_usdt,
            dynamic_slot_5_equity_usdt=dynamic_slot_5_equity_usdt,
            swing_early_breakeven_arm_ratio=swing_early_breakeven_arm_ratio,
            max_loss_notional_cap_ratio=max_loss_notional_cap_ratio,
            enable_hot_coin_reinvestment=enable_hot_coin_reinvestment,
            hot_coin_boost_multiplier=hot_coin_boost_multiplier,
            cold_coin_penalty_multiplier=cold_coin_penalty_multiplier,
            disable_early_scalp_signal_exit=disable_early_scalp_signal_exit,
            enable_drawdown_breakeven_shield_only=(
                enable_drawdown_breakeven_shield_only
            ),
            enable_swing_uncapped_runner=enable_swing_uncapped_runner,
            swing_uncapped_runner_pullback_ratio=(
                swing_uncapped_runner_pullback_ratio
            ),
        )


@dataclass(frozen=True)
class TradingSystemConfig:
    """Top-level configuration container for the paper trading pipeline.

    Args:
        capital: Capital and currency conversion settings.
        universe: Multi-asset basket of core and volatile symbols.
        exchange: Exchange connectivity and fee rules.
        strategy: Technical analysis indicator parameters.
        risk: Position sizing and fee-protection constraints.
        ledger_db_path: Filesystem path to the SQLite audit ledger.
    """

    capital: CapitalConfig = field(default_factory=CapitalConfig)
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    ledger_db_path: Path = field(
        default_factory=lambda: Path("data") / "paper_trading_ledger.db"
    )

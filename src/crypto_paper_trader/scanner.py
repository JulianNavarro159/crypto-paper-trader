from __future__ import annotations

import asyncio
import logging
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Sequence

from crypto_paper_trader.backtest import (
    BacktestPerformanceReport,
    compute_max_drawdown_pct,
    generate_vectorized_signals,
    run_historical_backtest,
)
from crypto_paper_trader.config import TradingSystemConfig
from crypto_paper_trader.domain import (
    Candle,
    MarketSignal,
    OrderSide,
    SignalType,
)
from crypto_paper_trader.execution import LedgerRepository, PaperTradingEngine
from crypto_paper_trader.ingestion import BinanceMarketDataClient
from crypto_paper_trader.simulation import run_time_machine_simulation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AssetProjectionScore:
    """Quantitative ranking metrics for a single cryptocurrency in the universe.

    Args:
        symbol: Trading pair identifier.
        category: Basket classification (STABLE_CORE or HIGH_VOLATILITY).
        current_price: Latest closing price in USDT.
        atr_volatility_pct: Average True Range expressed as percentage of price.
        historical_return_pct: Net percentage return in backtest evaluation.
        win_rate_pct: Percentage of profitable closed trades.
        profit_factor: Ratio of gross profit to gross loss.
        closed_trades: Count of completed round-trip trades.
        composite_score: Combined ranking score for future trading selection.
        relative_strength_vs_btc_pct: Blended 6h/24h return spread vs BTCUSDT.
    """

    symbol: str
    category: str
    current_price: float
    atr_volatility_pct: float
    historical_return_pct: float
    win_rate_pct: float
    profit_factor: float
    closed_trades: int
    composite_score: float
    relative_strength_vs_btc_pct: float = 0.0


def _compute_blended_return_pct(candles: Sequence[Candle]) -> float:
    """Compute blended 60% 6h + 40% 24h percentage return over 15m candles."""
    if len(candles) < 2:
        return 0.0
    last_close = candles[-1].close_price
    idx_6h = max(0, len(candles) - 25)
    idx_24h = max(0, len(candles) - 96)
    base_6h = candles[idx_6h].close_price
    base_24h = candles[idx_24h].close_price
    ret_6h = ((last_close - base_6h) / max(base_6h, 1e-12)) * 100.0
    ret_24h = ((last_close - base_24h) / max(base_24h, 1e-12)) * 100.0
    return (0.60 * ret_6h) + (0.40 * ret_24h)


async def fetch_universe_candles(
    config: TradingSystemConfig,
    candle_count: int = 80,
) -> dict[str, list[Candle]]:
    """Fetch historical candles for universe symbols with early abort on IP ban.

    Args:
        config: Trading system configuration containing universe symbols.
        candle_count: Number of historical candles to retrieve per symbol.

    Returns:
        Dictionary mapping each symbol to its chronological list of Candles.
    """
    if BinanceMarketDataClient.is_cooldown_active():
        logger.warning(
            "Binance market data IP 418 cooldown active; skipping universe scan "
            "to allow firewall ban to expire."
        )
        return {}

    results: dict[str, list[Candle]] = {}
    for sym in config.universe.all_symbols:
        symbol_exchange_cfg = replace(config.exchange, symbol=sym)
        client = BinanceMarketDataClient(config=symbol_exchange_cfg)
        try:
            candles = await client.fetch_paginated_historical_candles(
                total_candles=candle_count
            )
            if candles:
                results[sym] = candles
        except Exception as exc:
            logger.warning("Failed to fetch klines for %s: %s", sym, exc)
            if "418" in str(exc):
                logger.warning(
                    "Binance IP limit 418 encountered on %s; aborting universe scan "
                    "to prevent resetting firewall penalty timer.",
                    sym,
                )
                break
        await asyncio.sleep(0.4)
    return results


def evaluate_universe_projection(
    candles_by_symbol: dict[str, Sequence[Candle]],
    config: TradingSystemConfig,
) -> list[AssetProjectionScore]:
    """Evaluate and rank all symbols in the universe by quantitative projection.

    Args:
        candles_by_symbol: Mapping of symbol names to historical candle sequences.
        config: Full trading system configuration.

    Returns:
        List of AssetProjectionScore sorted descending by composite_score.
    """
    core_set = set(config.universe.core_symbols)
    scores: list[AssetProjectionScore] = []

    eval_risk = replace(
        config.risk,
        enable_dual_target_slots=False,
        swing_slot_count=0,
    )
    btc_candles = next(
        (c for sym, c in candles_by_symbol.items() if sym.upper() == "BTCUSDT"),
        None,
    )
    btc_blended_ret = (
        _compute_blended_return_pct(btc_candles)
        if btc_candles is not None
        else None
    )
    for symbol, candles in candles_by_symbol.items():
        symbol_config = replace(
            config,
            exchange=replace(config.exchange, symbol=symbol),
            risk=eval_risk,
        )
        report = run_historical_backtest(candles=candles, config=symbol_config)
        paired_signals = generate_vectorized_signals(
            candles=candles,
            symbol=symbol,
            config=config.strategy,
        )
        latest_candle, latest_signal = paired_signals[-1]
        atr_pct = round(
            (latest_signal.atr_value / latest_candle.close_price) * 100.0, 4
        )
        sample_confidence = min(1.0, max(0.25, report.total_closed_trades / 4.0))
        capped_pf = min(report.profit_factor, 4.0) * sample_confidence
        downtrend_penalty = (
            15.0
            if (
                latest_signal.fast_ema < latest_signal.slow_ema
                and latest_signal.rsi_value < 42.0
            )
            else 0.0
        )
        overbought_penalty = 12.0 if latest_signal.rsi_value > 55.0 else 0.0
        lookback_idx = max(0, len(candles) - 12)
        recent_return_pct = (
            (latest_candle.close_price - candles[lookback_idx].close_price)
            / max(candles[lookback_idx].close_price, 1e-12)
        ) * 100.0
        momentum_bonus = round(max(-8.0, min(10.0, recent_return_pct * 3.5)), 3)
        trend_alignment_bonus = (
            4.0
            if (
                latest_signal.fast_ema >= latest_signal.slow_ema
                and 34.0 <= latest_signal.rsi_value <= 53.5
            )
            else 0.0
        )

        tm_report = run_time_machine_simulation(
            candles=candles,
            signal=latest_signal,
            risk_config=config.risk,
            exchange_config=config.exchange,
            replays_count=2_500,
            min_win_probability_pct=config.risk.time_machine_min_win_prob_pct,
        )
        tm_bonus = round((tm_report.win_probability_pct - 50.0) * 0.15, 3)
        rs_vs_btc = (
            round(_compute_blended_return_pct(candles) - btc_blended_ret, 3)
            if btc_blended_ret is not None and symbol.upper() != "BTCUSDT"
            else 0.0
        )
        rs_bonus = round(max(-10.0, min(14.0, rs_vs_btc * 3.0)), 3)
        composite = round(
            (report.net_return_pct * 2.5)
            + (capped_pf * 12.0)
            + (report.win_rate_pct * 0.20)
            + (atr_pct * 6.0)
            + tm_bonus
            + momentum_bonus
            + trend_alignment_bonus
            + rs_bonus
            - downtrend_penalty
            - overbought_penalty,
            3,
        )
        category = "STABLE_CORE" if symbol in core_set else "HIGH_VOLATILITY"
        scores.append(
            AssetProjectionScore(
                symbol=symbol,
                category=category,
                current_price=latest_candle.close_price,
                atr_volatility_pct=atr_pct,
                historical_return_pct=report.net_return_pct,
                win_rate_pct=report.win_rate_pct,
                profit_factor=report.profit_factor,
                closed_trades=report.total_closed_trades,
                composite_score=composite,
                relative_strength_vs_btc_pct=rs_vs_btc,
            )
        )

    return sorted(scores, key=lambda item: item.composite_score, reverse=True)


def select_qualified_universe_symbols(
    rankings: Sequence[AssetProjectionScore],
    max_symbols: int = 5,
) -> set[str]:
    """Select the top-ranked universe symbols with positive composite scores.

    Args:
        rankings: Sorted sequence of AssetProjectionScore objects.
        max_symbols: Maximum number of top-ranked symbols to permit for entry.

    Returns:
        Set of uppercase symbol strings qualified for multi-symbol BUY entries.
    """
    if not rankings:
        return set()
    positive_top = {
        item.symbol.upper()
        for item in rankings[:max_symbols]
        if item.composite_score > 0.0
    }
    if positive_top:
        return positive_top
    return {rankings[0].symbol.upper()}


def select_swing_candidate_symbols(
    rankings: Sequence[AssetProjectionScore],
    blocked_symbols: set[str] | None = None,
    max_symbols: int = 4,
    excluded_symbols: Sequence[str] = (),
) -> set[str]:
    """Select volatile, high-projection universe symbols suitable for Swing holds.

    Args:
        rankings: Sorted sequence of AssetProjectionScore objects.
        blocked_symbols: Optional uppercase symbols banned from new entries.
        max_symbols: Maximum number of Swing-eligible symbols to approve.
        excluded_symbols: Optional slow core symbols excluded from Swing role.

    Returns:
        Set of uppercase symbol strings qualified for the high-target Swing slot.
    """
    if not rankings:
        return set()
    blocked_upper = {sym.upper() for sym in (blocked_symbols or set())} | {
        sym.upper() for sym in excluded_symbols
    }
    eligible = [
        item for item in rankings if item.symbol.upper() not in blocked_upper
    ]
    if not eligible:
        return set()
    non_laggards = [
        item for item in eligible if item.relative_strength_vs_btc_pct >= -2.0
    ]
    candidate_pool = non_laggards or eligible
    ordered = sorted(
        candidate_pool,
        key=lambda item: (
            item.composite_score
            + (item.atr_volatility_pct * 20.0)
            + max(0.0, item.relative_strength_vs_btc_pct * 4.0)
        ),
        reverse=True,
    )
    positive_top = {
        item.symbol.upper()
        for item in ordered[:max_symbols]
        if item.composite_score > 0.0
    }
    if positive_top:
        return positive_top
    return {ordered[0].symbol.upper()}


def select_adaptive_wide_stop_symbols(
    rankings: Sequence[AssetProjectionScore],
    candles_by_symbol: dict[str, Sequence[Candle]],
    blocked_symbols: set[str] | None = None,
    min_atr_volatility_pct: float = 0.55,
    min_range_24h_pct: float = 4.5,
    min_win_rate_pct: float = 60.0,
    min_closed_trades: int = 2,
) -> set[str]:
    """Identify volatile coins with winning recent backtests for wider stop-loss.

    Args:
        rankings: Sorted sequence of AssetProjectionScore objects.
        candles_by_symbol: Historical 15m candles keyed by uppercase symbol.
        blocked_symbols: Optional uppercase symbols currently blocked from buys.
        min_atr_volatility_pct: Minimum 15m ATR percentage qualifying as volatile.
        min_range_24h_pct: Minimum 24h high-low range percentage qualifying.
        min_win_rate_pct: Minimum historical win rate required.
        min_closed_trades: Minimum sample size of closed backtest trades.

    Returns:
        Set of uppercase symbol strings qualified for adaptive wide stop-loss.
    """
    if not rankings:
        return set()
    blocked_upper = {sym.upper() for sym in (blocked_symbols or set())}
    selected: set[str] = set()
    for item in rankings:
        sym = item.symbol.upper()
        if sym in blocked_upper or item.composite_score <= 0.0:
            continue
        if (
            item.closed_trades < min_closed_trades
            or item.win_rate_pct < min_win_rate_pct
            or item.historical_return_pct <= 0.0
        ):
            continue
        is_volatile = item.atr_volatility_pct >= min_atr_volatility_pct
        if not is_volatile:
            candles = candles_by_symbol.get(sym, ())
            if len(candles) >= 20:
                window = candles[-96:]
                low_24h = min(c.low_price for c in window)
                high_24h = max(c.high_price for c in window)
                if low_24h > 0.0:
                    range_24h_pct = ((high_24h - low_24h) / low_24h) * 100.0
                    is_volatile = range_24h_pct >= min_range_24h_pct
        if is_volatile:
            selected.add(sym)
    return selected


def run_multi_asset_rotation_backtest(
    candles_by_symbol: dict[str, Sequence[Candle]],
    config: TradingSystemConfig,
) -> BacktestPerformanceReport:
    """Simulate dynamic capital rotation across all 10 universe coins.

    Args:
        candles_by_symbol: Mapping of symbol names to historical candle sequences.
        config: Full trading system configuration.

    Returns:
        BacktestPerformanceReport summarizing combined multi-asset performance.
    """
    signals_by_symbol: dict[str, dict[datetime, tuple[Candle, MarketSignal]]] = {}
    all_timestamps: set[datetime] = set()

    rankings = evaluate_universe_projection(
        candles_by_symbol=candles_by_symbol,
        config=config,
    )
    qualified_scores = {
        item.symbol: item.composite_score
        for item in rankings[:3]
        if item.profit_factor >= 1.25
    }
    if not qualified_scores and rankings:
        qualified_scores = {rankings[0].symbol: rankings[0].composite_score}

    for symbol in qualified_scores:
        candles = candles_by_symbol[symbol]
        paired = generate_vectorized_signals(
            candles=candles,
            symbol=symbol,
            config=config.strategy,
        )
        timestamp_map: dict[datetime, tuple[Candle, MarketSignal]] = {}
        for candle, signal in paired:
            timestamp_map[candle.open_time] = (candle, signal)
            all_timestamps.add(candle.open_time)
        signals_by_symbol[symbol] = timestamp_map

    sorted_timestamps = sorted(all_timestamps)
    equity_curve: list[float] = []

    with tempfile.TemporaryDirectory() as temp_dir:
        ledger = LedgerRepository(db_path=Path(temp_dir) / "rotation_ledger.db")
        engine = PaperTradingEngine(
            capital_config=config.capital,
            exchange_config=config.exchange,
            risk_config=config.risk,
            ledger=ledger,
        )

        for current_ts in sorted_timestamps:
            active_pos = engine.active_position
            if active_pos is not None:
                held_entry = signals_by_symbol.get(active_pos.symbol, {}).get(
                    current_ts
                )
                if held_entry is not None:
                    held_candle, held_signal = held_entry
                    if engine.no_loss_spot_mode:
                        if held_candle.high_price >= active_pos.take_profit_price:
                            engine.evaluate_protective_exits(
                                current_price=active_pos.take_profit_price,
                                timestamp=held_candle.close_time,
                            )
                        else:
                            closed = engine.evaluate_protective_exits(
                                current_price=held_candle.close_price,
                                timestamp=held_candle.close_time,
                            )
                            if closed is None:
                                engine.process_signal(held_signal)
                    elif held_candle.low_price <= active_pos.stop_loss_price:
                        engine.evaluate_protective_exits(
                            current_price=active_pos.stop_loss_price,
                            timestamp=held_candle.close_time,
                        )
                    elif held_candle.high_price >= active_pos.take_profit_price:
                        engine.evaluate_protective_exits(
                            current_price=active_pos.take_profit_price,
                            timestamp=held_candle.close_time,
                        )
                    else:
                        engine.process_signal(held_signal)

                    mark_price = held_candle.close_price
                    mark_time = held_candle.close_time
                else:
                    mark_price = active_pos.entry_price
                    mark_time = current_ts
            else:
                buy_candidates: list[tuple[float, MarketSignal, Candle]] = []
                for symbol, proj_score in qualified_scores.items():
                    entry = signals_by_symbol.get(symbol, {}).get(current_ts)
                    if entry is None:
                        continue
                    candle, signal = entry
                    if signal.signal_type == SignalType.BUY:
                        buy_candidates.append((proj_score, signal, candle))

                mark_price = 0.0
                mark_time = current_ts
                if buy_candidates:
                    buy_candidates.sort(key=lambda item: item[0], reverse=True)
                    _, best_signal, best_candle = buy_candidates[0]
                    engine.process_signal(best_signal)
                    mark_price = best_candle.close_price
                    mark_time = best_candle.close_time

            snapshot = engine.capture_portfolio_snapshot(
                current_price=mark_price,
                timestamp=mark_time,
            )
            equity_curve.append(snapshot.total_equity_usdt)

        executions = ledger.fetch_all_executions()
        final_snapshot = snapshot
        ledger.close()

    sell_executions = [item for item in executions if item.side == OrderSide.SELL]
    winning_pnls = [
        item.realized_pnl_usdt
        for item in sell_executions
        if item.realized_pnl_usdt > 0.0
    ]
    losing_pnls = [
        item.realized_pnl_usdt
        for item in sell_executions
        if item.realized_pnl_usdt <= 0.0
    ]

    total_closed = len(sell_executions)
    winning_count = len(winning_pnls)
    losing_count = len(losing_pnls)
    win_rate_pct = (
        round((winning_count / total_closed) * 100.0, 2) if total_closed > 0 else 0.0
    )

    gross_profit = sum(winning_pnls)
    gross_loss = abs(sum(losing_pnls))
    if gross_loss > 0.0:
        profit_factor = round(gross_profit / gross_loss, 3)
    elif gross_profit > 0.0:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    initial_usdt = config.capital.initial_capital_usdt
    final_usdt = final_snapshot.total_equity_usdt
    net_pnl_usdt = round(final_usdt - initial_usdt, 4)
    net_pnl_cop = round(net_pnl_usdt * config.capital.cop_per_usdt_rate, 2)
    net_return_pct = round((net_pnl_usdt / initial_usdt) * 100.0, 3)
    total_fees_cop = round(
        final_snapshot.total_fees_paid_usdt * config.capital.cop_per_usdt_rate,
        2,
    )

    return BacktestPerformanceReport(
        symbol="UNIVERSE-10",
        interval=config.exchange.interval,
        candles_evaluated=len(sorted_timestamps),
        period_start=sorted_timestamps[0],
        period_end=sorted_timestamps[-1],
        initial_capital_cop=config.capital.initial_capital_cop,
        final_equity_cop=final_snapshot.total_equity_cop,
        initial_capital_usdt=initial_usdt,
        final_equity_usdt=final_usdt,
        net_pnl_usdt=net_pnl_usdt,
        net_pnl_cop=net_pnl_cop,
        net_return_pct=net_return_pct,
        total_closed_trades=total_closed,
        winning_trades=winning_count,
        losing_trades=losing_count,
        win_rate_pct=win_rate_pct,
        profit_factor=profit_factor,
        max_drawdown_pct=compute_max_drawdown_pct(equity_curve),
        total_fees_paid_usdt=final_snapshot.total_fees_paid_usdt,
        total_fees_paid_cop=total_fees_cop,
        executions=tuple(executions),
    )

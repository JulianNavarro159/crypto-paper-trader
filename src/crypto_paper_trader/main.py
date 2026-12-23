from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import httpx
from dotenv import load_dotenv

from crypto_paper_trader.backtest import (
    BacktestPerformanceReport,
    run_historical_backtest,
)
from crypto_paper_trader.config import (
    CapitalConfig,
    ExchangeConfig,
    RiskConfig,
    TradingSystemConfig,
)
from crypto_paper_trader.domain import (
    Candle,
    MacroMarketRegime,
    OrderSide,
    Position,
    SlotRole,
)
from crypto_paper_trader.execution import LedgerRepository, compute_no_loss_exit_levels
from crypto_paper_trader.formatting import format_price, format_quantity
from crypto_paper_trader.ingestion import BinanceMarketDataClient
from crypto_paper_trader.live_exchange import BinanceSpotAuthenticatedClient
from crypto_paper_trader.market_intelligence import (
    BtcLockState,
    MarketIntelligenceReport,
    MarketIntelligenceService,
    format_market_intelligence_log,
)
from crypto_paper_trader.notifications import (
    NotificationService,
    build_notifier_from_env,
    format_balance_summary_alert,
    format_full_reset_alert,
    format_heartbeat_alert,
    format_recovery_alert,
    format_startup_alert,
)
from crypto_paper_trader.orchestration import build_default_orchestrator
from crypto_paper_trader.scanner import (
    AssetProjectionScore,
    evaluate_universe_projection,
    fetch_universe_candles,
    run_multi_asset_rotation_backtest,
    select_adaptive_wide_stop_symbols,
    select_qualified_universe_symbols,
    select_swing_candidate_symbols,
)
from crypto_paper_trader.strategy import evaluate_macro_regime

logger = logging.getLogger(__name__)
DEFAULT_FULL_RESET_BEFORE_EPOCH_MS = 0


def configure_structured_logging(level: int = logging.INFO) -> None:
    """Configure application-wide structured logging format.

    Args:
        level: Standard Python logging level constant.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )


def parse_cli_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the trading, scanning, and backtest runner.

    Args:
        argv: Optional list of CLI argument strings.

    Returns:
        Parsed Namespace containing runtime flags.
    """
    parser = argparse.ArgumentParser(
        description="Binance Spot Multi-Asset Scanner, Backtester, and Live Trader"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["realtime", "live", "verify-live", "backtest", "scan", "rotation"],
        default="realtime",
        help="Execution mode: realtime, live, verify-live, backtest, scan, or rotation",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default="SOLUSDT",
        help="Binance Spot trading pair symbol (default: SOLUSDT)",
    )
    parser.add_argument(
        "--auto-select",
        action="store_true",
        help="Automatically scan the 10-coin universe and trade the #1 ranked coin",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default="15m",
        help="Kline interval timeframe (default: 15m)",
    )
    parser.add_argument(
        "--capital-cop",
        type=float,
        default=102_200.0,
        help="Initial capital in Colombian Pesos (default: 102200.0)",
    )
    parser.add_argument(
        "--cop-rate",
        type=float,
        default=3_485.0,
        help="Reference COP per USDT exchange rate (default: 3485.0)",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Maximum WebSocket ticks to process before exiting (default: unlimited)",
    )
    parser.add_argument(
        "--backtest-candles",
        type=int,
        default=80,
        help="Historical candles to evaluate in backtest/scan mode (default: 80)",
    )
    parser.add_argument(
        "--rescan-hours",
        type=float,
        default=0.167,
        help="Hours between universe rescans in auto-select mode (default: 0.167)",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("data") / "paper_trading_ledger.db",
        help="Path to the SQLite audit database",
    )
    return parser.parse_args(argv)


def log_backtest_summary(report: BacktestPerformanceReport) -> None:
    """Emit structured log summary of historical backtest metrics.

    Args:
        report: Completed BacktestPerformanceReport instance.
    """
    logger.info(
        "BACKTEST SUMMARY | symbol=%s interval=%s candles=%d period=%s..%s",
        report.symbol,
        report.interval,
        report.candles_evaluated,
        report.period_start.isoformat(),
        report.period_end.isoformat(),
    )
    logger.info(
        "BACKTEST EQUITY | initial=%.0f COP (%.4f USDT) final=%.0f COP (%.4f USDT) "
        "net_pnl=%.0f COP (%.4f USDT) return=%.3f%%",
        report.initial_capital_cop,
        report.initial_capital_usdt,
        report.final_equity_cop,
        report.final_equity_usdt,
        report.net_pnl_cop,
        report.net_pnl_usdt,
        report.net_return_pct,
    )
    logger.info(
        "BACKTEST STATS | closed_trades=%d wins=%d losses=%d win_rate=%.2f%% "
        "profit_factor=%.3f max_drawdown=%.2f%% total_fees=%.0f COP (%.4f USDT)",
        report.total_closed_trades,
        report.winning_trades,
        report.losing_trades,
        report.win_rate_pct,
        report.profit_factor,
        report.max_drawdown_pct,
        report.total_fees_paid_cop,
        report.total_fees_paid_usdt,
    )


def log_universe_ranking(rankings: Sequence[AssetProjectionScore]) -> None:
    """Emit structured log table ranking the 10-coin universe by projection.

    Args:
        rankings: Sorted sequence of AssetProjectionScore records.
    """
    for rank_idx, item in enumerate(rankings, start=1):
        logger.info(
            "UNIVERSE RANK #%d | symbol=%s category=%s score=%.2f "
            "return=%+.2f%% win_rate=%.1f%% pf=%.2f atr_pct=%.2f%% trades=%d",
            rank_idx,
            item.symbol,
            item.category,
            item.composite_score,
            item.historical_return_pct,
            item.win_rate_pct,
            item.profit_factor,
            item.atr_volatility_pct,
            item.closed_trades,
        )
    if rankings:
        top = rankings[0]
        logger.info(
            "TOP PROJECTION SELECTED | symbol=%s (%s) composite_score=%.2f "
            "return=%+.2f%% profit_factor=%.2f",
            top.symbol,
            top.category,
            top.composite_score,
            top.historical_return_pct,
            top.profit_factor,
        )


async def start_cloud_health_server() -> None:
    """Start a lightweight HTTP health server if PORT is set in environment."""
    port_str = os.getenv("PORT", "").strip()
    if not port_str:
        return

    async def handle_client(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            await reader.read(1024)
            body = b"OK - CRYPTO PAPER TRADER ACTIVE\n"
            header = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain; charset=utf-8\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
            )
            writer.write(header + body)
            await writer.drain()
        finally:
            writer.close()

    port = int(port_str)
    await asyncio.start_server(handle_client, host="0.0.0.0", port=port)
    logger.info("Cloud HTTP health server listening on 0.0.0.0:%d", port)

    external_url = (
        os.getenv("RENDER_EXTERNAL_URL", "").strip()
        or (
            f"https://{os.getenv('RENDER_EXTERNAL_HOSTNAME').strip()}"
            if os.getenv("RENDER_EXTERNAL_HOSTNAME")
            else ""
        )
        or "https://crypto-paper-trader-vdxv.onrender.com"
    )
    if external_url:

        async def keep_alive_ping() -> None:
            ping_target = f"{external_url.rstrip('/')}/health"
            while True:
                await asyncio.sleep(120.0)
                try:
                    async with httpx.AsyncClient(timeout=15.0) as client:
                        response = await client.get(ping_target)
                        logger.debug(
                            "Keep-alive self-ping dispatched (status=%d)",
                            response.status_code,
                        )
                except Exception as ping_exc:
                    logger.debug("Keep-alive self-ping warning: %s", ping_exc)

        asyncio.create_task(keep_alive_ping())


def infer_reconciled_slot_roles(
    holdings: Sequence[tuple[str, float, float, bool]],
    free_usdt: float,
    risk_config: RiskConfig,
) -> dict[str, SlotRole]:
    """Deterministically infer SWING vs SCALP roles for reconciled Spot holdings.

    Args:
        holdings: Sequence of (symbol, qty, entry_price, has_partial_sell) tuples.
        free_usdt: Known uninvested USDT balance in the Spot wallet.
        risk_config: Active risk configuration specifying dual-slot thresholds.

    Returns:
        Mapping from uppercase symbol to inferred SlotRole.
    """
    roles = {sym.upper(): SlotRole.SCALP for sym, _, _, _ in holdings}
    if (
        not holdings
        or not risk_config.enable_dual_target_slots
        or risk_config.swing_slot_count <= 0
    ):
        return roles

    notional_by_sym = [
        (sym.upper(), round(qty * entry, 6)) for sym, qty, entry, _ in holdings
    ]
    total_held_usdt = sum(val for _, val in notional_by_sym)
    estimated_equity = max(0.0, free_usdt) + total_held_usdt
    swing_threshold = max(
        risk_config.swing_reconcile_min_notional_usdt,
        estimated_equity * 0.36,
    )

    excluded_swing = {sym.upper() for sym in risk_config.swing_excluded_symbols}
    assigned_swings = 0
    for upper_sym, notional_val in sorted(
        notional_by_sym, key=lambda item: item[1], reverse=True
    ):
        if assigned_swings >= risk_config.swing_slot_count:
            break
        if upper_sym in excluded_swing:
            continue
        if notional_val >= swing_threshold:
            roles[upper_sym] = SlotRole.SWING
            assigned_swings += 1
    return roles


def _build_heartbeat_intel_summary(
    report: MarketIntelligenceReport | None,
) -> str | None:
    """Format a compact Spanish market intelligence summary for 2h heartbeats."""
    if report is None:
        return None
    lock_label = (
        "BLOQUEADO hasta estabilizacion (3d + EMA10)"
        if report.btc_lock_state == BtcLockState.LOCKED
        else "HABILITADO"
    )
    fg_label = (
        f"{report.fear_greed_value}/100"
        if report.fear_greed_value is not None
        else "NA"
    )
    total_tracked = len(report.locked_symbols) + len(report.unlocked_symbols)
    universe_line = ""
    if total_tracked > 1:
        open_names = ", ".join(
            sym[:-4] if sym.endswith("USDT") else sym
            for sym in report.unlocked_symbols
        )
        open_display = open_names if open_names else "Ninguna aun"
        swing_names = ", ".join(
            sym[:-4] if sym.endswith("USDT") else sym
            for sym in report.swing_approved_symbols
        )
        swing_display = swing_names if swing_names else "Ninguna"
        universe_line = (
            f"\nCandado 3 dias (universo): {len(report.unlocked_symbols)}/"
            f"{total_tracked} habilitadas ({open_display})"
            f"\nSWING alcista (EMA10+EMA20): {len(report.swing_approved_symbols)}/"
            f"{total_tracked} ({swing_display})"
        )
    return (
        f"Investigacion de mercado: Clima {report.risk_level.value} "
        f"(Fear & Greed: {fg_label} | Al alza: {report.universe_breadth_pct:.0f}%)\n"
        f"Compras en BTC: {lock_label}"
        f"{universe_line}"
    )


async def start_periodic_health_heartbeat(
    notifier: NotificationService,
    config: TradingSystemConfig,
    live_client: BinanceSpotAuthenticatedClient | None,
    get_active_symbol: Callable[[], str] | None = None,
    get_intelligence_report: (
        Callable[[], MarketIntelligenceReport | None] | None
    ) = None,
) -> None:
    """Send periodic health confirmation alerts to ntfy every six hours.

    Args:
        notifier: Notification service configured for mobile push.
        config: System trading and ledger configuration.
        live_client: Optional authenticated Binance Spot client.
        get_active_symbol: Optional callback returning the active symbol.
    """
    await asyncio.sleep(45.0)
    while True:
        try:
            open_positions = LedgerRepository(
                db_path=config.ledger_db_path
            ).fetch_all_open_positions()
            open_pos = open_positions[0] if open_positions else None
            executions = LedgerRepository(
                db_path=config.ledger_db_path
            ).fetch_all_executions()
            total_realized_pnl = sum(
                e.realized_pnl_usdt for e in executions if e.side == OrderSide.SELL
            )
            closed_trades = sum(1 for e in executions if e.side == OrderSide.SELL)
            winning_trades = sum(
                1
                for e in executions
                if e.side == OrderSide.SELL and e.realized_pnl_usdt > 0.0
            )
            win_rate = (
                (winning_trades / closed_trades * 100.0) if closed_trades > 0 else 0.0
            )
            known_usdt = (
                live_client.get_known_usdt_balance()
                if live_client is not None
                else None
            )
            if known_usdt is not None:
                usdt_balance = round(known_usdt, 4)
            elif open_pos is None:
                usdt_balance = round(
                    config.capital.initial_capital_usdt + total_realized_pnl, 4
                )
            else:
                usdt_balance = None

            held_label = (
                " + ".join(p.symbol for p in open_positions)
                if len(open_positions) > 1
                else (open_pos.symbol if open_pos is not None else None)
            )
            monitored_symbol = (
                get_active_symbol()
                if get_active_symbol is not None
                else (
                    open_pos.symbol
                    if open_pos is not None
                    else config.exchange.symbol
                )
            )
            intel_summary = (
                _build_heartbeat_intel_summary(get_intelligence_report())
                if get_intelligence_report is not None
                else None
            )
            heartbeat_msg = format_heartbeat_alert(
                symbol=monitored_symbol,
                interval=config.exchange.interval,
                open_position_symbol=held_label,
                open_position_entry_price=open_pos.entry_price if open_pos else None,
                available_cash_usdt=usdt_balance,
                cop_per_usdt_rate=config.capital.cop_per_usdt_rate,
                total_realized_pnl_usdt=total_realized_pnl,
                closed_trades_count=closed_trades,
                win_rate_pct=win_rate,
                open_positions_detail=[
                    (pos.symbol, pos.entry_price) for pos in open_positions
                ],
                market_intelligence_summary=intel_summary,
                open_positions_roles=[
                    (pos.symbol, pos.entry_price, pos.slot_role.value)
                    for pos in open_positions
                ]
                if open_positions
                else None,
            )
            notifier.send_alert(heartbeat_msg, is_critical=False)
            interval_seconds = 21600.0
        except Exception as heartbeat_exc:
            logger.warning("Heartbeat health alert failed: %s", heartbeat_exc)
            interval_seconds = 3600.0
        await asyncio.sleep(interval_seconds)


async def start_pending_alert_flusher(
    notifier: NotificationService,
    poll_interval_seconds: float = 60.0,
) -> None:
    """Periodically flush deferred critical trade alerts once ntfy cooldown ends.

    Args:
        notifier: Notification service supporting deferred critical alert flushing.
        poll_interval_seconds: Seconds between queue flush attempts.
    """
    while True:
        await asyncio.sleep(poll_interval_seconds)
        try:
            flushed = notifier.flush_pending_alerts()
            if flushed > 0:
                logger.info(
                    "Delivered %d deferred critical trade alert(s) to ntfy.",
                    flushed,
                )
        except Exception as exc:
            logger.warning("Pending alert flusher failed: %s", exc)


async def run_application(args: argparse.Namespace) -> None:
    """Build and run the selected trading pipeline mode from CLI arguments.

    Args:
        args: Parsed command-line arguments.
    """
    load_dotenv()
    await start_cloud_health_server()
    notifier = build_notifier_from_env()

    reset_cutoff_raw = os.getenv(
        "FULL_RESET_BEFORE_EPOCH_MS",
        str(DEFAULT_FULL_RESET_BEFORE_EPOCH_MS),
    ).strip()
    reset_cutoff_ms = int(reset_cutoff_raw) if reset_cutoff_raw.isdigit() else 0
    btc_lock_mode = os.getenv("BTC_BUY_LOCK_MODE", "AUTO").strip().upper() or "AUTO"
    btc_lock_strict = (
        os.getenv("BTC_LOCK_STRICT_MODE", "false").strip().lower()
        in ("1", "true", "yes")
    )
    config = TradingSystemConfig(
        capital=CapitalConfig(
            initial_capital_cop=args.capital_cop,
            cop_per_usdt_rate=args.cop_rate,
        ),
        exchange=ExchangeConfig(
            symbol=args.symbol.upper(),
            interval=args.interval,
        ),
        risk=RiskConfig.spot_dual_scalp_and_swing(
            scalp_target_net_profit_usdt=0.030,
            swing_target_net_profit_usdt=0.29,
            max_concurrent_positions=3,
            swing_slot_count=1,
            swing_allocation_fraction=0.44,
            swing_reconcile_min_notional_usdt=9.0,
            enable_swing_trailing_lock=True,
            swing_trailing_arm_ratio=0.018,
            swing_trailing_pullback_ratio=0.011,
            swing_trailing_min_lock_profit_usdt=0.12,
            swing_early_breakeven_arm_ratio=0.012,
            enable_scalp_trailing_runner=True,
            scalp_trailing_arm_ratio=0.0048,
            scalp_trailing_pullback_ratio=0.0035,
            swing_excluded_symbols=("BTCUSDT", "ETHUSDT", "LTCUSDT"),
            portfolio_entry_stagger_seconds=900.0,
            enable_anti_trap_24h_filter=True,
            max_24h_range_position_ratio=0.72,
            enable_universal_3d_stabilization_lock=True,
            require_strict_swing_uptrend=True,
            stale_breakeven_hours=24.0,
            enable_panic_cash_reserve=False,
            panic_reserve_fear_greed_threshold=25,
            enable_drawdown_breakeven_escape=True,
            drawdown_escape_trigger_ratio=0.020,
            max_loss_per_position_usdt=0.57,
            max_loss_overrides_usdt=(("PEPEUSDT", 1.15),),
            enable_adaptive_wide_stop_loss=True,
            adaptive_wide_max_loss_usdt=1.15,
            apply_max_loss_to_reconciled=True,
            stop_loss_cooldown_seconds=7200.0,
            recovery_target_prices=(
                ("ETHUSDT", 1691.49),
                ("DOGEUSDT", 0.059300),
            ),
            recovery_breakeven_arm_ratio=0.030,
            enable_rebound_lock_override=True,
            rebound_override_min_6h_gain_ratio=0.006,
            enable_profit_compounding=True,
            compounding_base_equity_usdt=25.0,
            dynamic_slot_4_equity_usdt=34.0,
            dynamic_slot_5_equity_usdt=45.0,
            max_loss_notional_cap_ratio=0.08,
            enable_hot_coin_reinvestment=True,
            hot_coin_boost_multiplier=1.12,
            cold_coin_penalty_multiplier=0.80,
            full_reset_before_epoch_ms=reset_cutoff_ms,
            btc_buy_lock_mode=btc_lock_mode,
            btc_lock_strict_mode=btc_lock_strict,
        ),
        ledger_db_path=args.db_path,
    )

    if args.mode == "verify-live":
        live_client = BinanceSpotAuthenticatedClient.from_env(config.exchange)
        usdt_balance = live_client.fetch_available_usdt_balance()
        cop_rate = config.capital.cop_per_usdt_rate
        open_pos = LedgerRepository(db_path=config.ledger_db_path).fetch_open_position()
        coin_qty = 0.0
        coin_usdt = 0.0
        base_coin = None
        open_entry = 0.0
        open_tp = 0.0
        if open_pos is not None:
            base_coin = (
                open_pos.symbol[:-4]
                if open_pos.symbol.endswith("USDT")
                else open_pos.symbol
            )
            coin_qty = live_client.fetch_available_asset_balance(base_coin)
            if coin_qty <= 0.0:
                coin_qty = open_pos.quantity
            coin_usdt = coin_qty * open_pos.entry_price
            open_entry = open_pos.entry_price
            open_tp = open_pos.take_profit_price
        total_usdt = usdt_balance + coin_usdt
        logger.info(
            "LIVE BINANCE VERIFIED | cash=%.4f USDT total=%.4f USDT (~%.0f COP)",
            usdt_balance,
            total_usdt,
            total_usdt * cop_rate,
        )
        notifier.send_alert(
            format_balance_summary_alert(
                available_usdt=usdt_balance,
                cop_per_usdt_rate=cop_rate,
                open_position_coin=base_coin,
                open_position_qty=coin_qty,
                open_position_usdt=coin_usdt,
                open_entry_price=open_entry,
                open_take_profit=open_tp,
            )
        )
        return

    if args.mode == "scan":
        universe_candles = await fetch_universe_candles(
            config=config,
            candle_count=args.backtest_candles,
        )
        rankings = evaluate_universe_projection(
            candles_by_symbol=universe_candles,
            config=config,
        )
        log_universe_ranking(rankings)
        return

    if args.mode == "rotation":
        universe_candles = await fetch_universe_candles(
            config=config,
            candle_count=args.backtest_candles,
        )
        rotation_report = run_multi_asset_rotation_backtest(
            candles_by_symbol=universe_candles,
            config=config,
        )
        log_backtest_summary(rotation_report)
        return

    live_client = (
        BinanceSpotAuthenticatedClient.from_env(config.exchange)
        if args.mode == "live"
        else None
    )

    repo = LedgerRepository(db_path=config.ledger_db_path)

    if (
        args.mode == "live"
        and live_client is not None
        and config.risk.full_reset_before_epoch_ms > 0
    ):
        liquidated_records = live_client.liquidate_pre_cutoff_spot_holdings(
            universe_symbols=config.universe.all_symbols,
            cutoff_epoch_ms=config.risk.full_reset_before_epoch_ms,
        )
        if live_client.is_cooldown_active():
            wait_secs = min(live_client.remaining_cooldown_seconds() + 5.0, 320.0)
            logger.warning(
                "Binance 418 cooldown active on startup; waiting %.0fs before "
                "retrying 100%% reset and Spot reconciliation...",
                wait_secs,
            )
            await asyncio.sleep(wait_secs)
            liquidated_records = live_client.liquidate_pre_cutoff_spot_holdings(
                universe_symbols=config.universe.all_symbols,
                cutoff_epoch_ms=config.risk.full_reset_before_epoch_ms,
            )
        if liquidated_records:
            for rec in liquidated_records:
                repo.clear_open_position_for_symbol(str(rec["symbol"]))
            consolidated_cash = live_client.get_known_usdt_balance() or 0.0
            notifier.send_alert(
                format_full_reset_alert(
                    liquidated_records=liquidated_records,
                    available_cash_usdt=consolidated_cash,
                    cop_per_usdt_rate=config.capital.cop_per_usdt_rate,
                )
            )

    existing_open_positions = (
        repo.fetch_all_open_positions()
        if args.mode in ("realtime", "live")
        else []
    )
    partial_sell_done_by_symbol: dict[str, bool] = {}

    if not existing_open_positions and live_client is not None:
        holdings = live_client.fetch_active_spot_holdings(config.universe.all_symbols)
        known_free_usdt = live_client.get_known_usdt_balance() or 0.0
        inferred_roles = infer_reconciled_slot_roles(
            holdings=holdings,
            free_usdt=known_free_usdt,
            risk_config=config.risk,
        )
        for held_sym, held_qty, held_entry, has_partial_sell in holdings:
            upper_held = held_sym.upper()
            partial_sell_done_by_symbol[upper_held] = has_partial_sell
            held_notional = round(held_qty * held_entry, 6)
            held_role = inferred_roles.get(upper_held, SlotRole.SCALP)
            held_target_profit = (
                config.risk.swing_target_net_profit_usdt
                if held_role == SlotRole.SWING
                else config.risk.min_target_net_profit_usdt
            )
            if config.risk.no_loss_spot_mode:
                rec_sl, rec_tp = compute_no_loss_exit_levels(
                    entry_price=held_entry,
                    quantity=held_qty,
                    notional_usdt=held_notional,
                    taker_fee_rate=config.exchange.taker_fee_rate,
                    min_target_net_profit_usdt=held_target_profit,
                    include_live_spread_cushion=True,
                    min_floor_net_profit_usdt=(
                        0.002 if held_role == SlotRole.SWING else None
                    ),
                )
            else:
                rec_sl = round(held_entry * 0.9940, 8)
                rec_tp = round(held_entry * 1.0075, 8)
            reconciled_pos = Position(
                position_id=f"reconciled-{held_sym.lower()}",
                symbol=held_sym,
                opened_at=datetime.now(tz=timezone.utc),
                entry_price=held_entry,
                quantity=held_qty,
                notional_usdt=held_notional,
                entry_fee_usdt=round(held_notional * config.exchange.taker_fee_rate, 6),
                stop_loss_price=rec_sl,
                take_profit_price=rec_tp,
                peak_price=held_entry,
                slot_role=held_role,
                target_net_profit_usdt=held_target_profit,
                trough_price=held_entry,
            )
            repo.save_open_position_for_symbol(reconciled_pos)
            existing_open_positions.append(reconciled_pos)
            logger.info(
                "Reconciled active Binance Spot holding on startup | "
                "symbol=%s role=%s qty=%s entry=%s tp=%s partial_unlock_done=%s",
                held_sym,
                held_role.value,
                format_quantity(held_qty),
                format_price(held_entry),
                format_price(rec_tp),
                has_partial_sell,
            )

    existing_open_pos = existing_open_positions[0] if existing_open_positions else None
    held_symbols_set = {pos.symbol.upper() for pos in existing_open_positions}

    active_macro_regime: MacroMarketRegime = MacroMarketRegime.NEUTRAL
    initial_universe_candles: dict[str, list[Candle]] = {}
    initial_qualified_symbols: set[str] = set()
    initial_swing_candidates: set[str] = set()
    initial_adaptive_wide_symbols: set[str] = set()
    intel_service = MarketIntelligenceService(
        exchange_config=config.exchange,
        mode=config.risk.btc_buy_lock_mode,
        strict=config.risk.btc_lock_strict_mode,
        tracked_symbols=(
            config.universe.all_symbols
            if config.risk.enable_universal_3d_stabilization_lock
            else ("BTCUSDT",)
        ),
    )
    latest_intel_report: MarketIntelligenceReport | None = None

    if existing_open_pos is not None:
        config = replace(
            config,
            exchange=replace(config.exchange, symbol=existing_open_pos.symbol),
        )

    if args.auto_select:
        try:
            initial_universe_candles = await fetch_universe_candles(
                config=config,
                candle_count=args.backtest_candles,
            )
            if "BTCUSDT" in initial_universe_candles:
                active_macro_regime = evaluate_macro_regime(
                    initial_universe_candles["BTCUSDT"], config.strategy
                )
                logger.info(
                    "Macro Bitcoin market regime evaluated: %s",
                    active_macro_regime.value,
                )
            rankings = evaluate_universe_projection(
                candles_by_symbol=initial_universe_candles,
                config=config,
            )
            log_universe_ranking(rankings)
            latest_intel_report = await intel_service.refresh(
                candles_by_symbol=initial_universe_candles,
                force=True,
            )
            logger.info(
                "MARKET INTELLIGENCE | %s",
                format_market_intelligence_log(latest_intel_report),
            )
            blocked_initial: set[str] = set()
            if config.risk.enable_universal_3d_stabilization_lock:
                blocked_initial.update(
                    sym.upper() for sym in latest_intel_report.locked_symbols
                )
            if latest_intel_report.btc_lock_state == BtcLockState.LOCKED:
                blocked_initial.add("BTCUSDT")
            filtered_rankings = [
                r for r in rankings if r.symbol.upper() not in blocked_initial
            ]
            initial_qualified_symbols = select_qualified_universe_symbols(
                filtered_rankings or rankings, max_symbols=8
            )
            initial_swing_candidates = select_swing_candidate_symbols(
                rankings=rankings,
                blocked_symbols=blocked_initial,
                max_symbols=5,
                excluded_symbols=config.risk.swing_excluded_symbols,
            )
            if config.risk.require_strict_swing_uptrend:
                strict_initial = {
                    sym.upper()
                    for sym in latest_intel_report.swing_approved_symbols
                }
                initial_swing_candidates = initial_swing_candidates & strict_initial
            initial_adaptive_wide_symbols = select_adaptive_wide_stop_symbols(
                rankings=rankings,
                candles_by_symbol=initial_universe_candles,
                blocked_symbols=blocked_initial,
            )
            logger.info(
                "ADAPTIVE WIDE STOP-LOSS (4000 COP) | symbols=%s",
                sorted(initial_adaptive_wide_symbols) or "NONE",
            )
            pick_pool = filtered_rankings or rankings
            if pick_pool:
                non_held = [
                    item
                    for item in pick_pool
                    if item.symbol.upper() not in held_symbols_set
                ]
                if existing_open_pos is None:
                    best_symbol = pick_pool[0].symbol
                    config = replace(
                        config,
                        exchange=replace(config.exchange, symbol=best_symbol),
                    )
                elif config.risk.allow_secondary_symbol_slot and non_held:
                    best_symbol = non_held[0].symbol
                    config = replace(
                        config,
                        exchange=replace(config.exchange, symbol=best_symbol),
                    )
        except Exception as exc:
            logger.warning(
                "Initial universe scan failed (%s); defaulting to %s.",
                exc,
                config.exchange.symbol,
            )
    elif args.mode in ("realtime", "live"):
        latest_intel_report = await intel_service.refresh(force=True)
        logger.info(
            "MARKET INTELLIGENCE | %s",
            format_market_intelligence_log(latest_intel_report),
        )

    use_multi_radar = bool(args.auto_select and args.mode != "backtest")
    provider = BinanceMarketDataClient(
        config=config.exchange,
        symbols=config.universe.all_symbols if use_multi_radar else None,
    )

    if args.mode == "backtest":
        historical_candles = await provider.fetch_paginated_historical_candles(
            total_candles=args.backtest_candles
        )
        report = run_historical_backtest(
            candles=historical_candles,
            config=config,
        )
        log_backtest_summary(report)
        return

    notifier.send_alert(
        format_startup_alert(
            mode=args.mode,
            symbol=config.exchange.symbol,
            interval=config.exchange.interval,
        )
    )

    asyncio.create_task(
        start_periodic_health_heartbeat(
            notifier=notifier,
            config=config,
            live_client=live_client,
            get_active_symbol=lambda: config.exchange.symbol,
            get_intelligence_report=lambda: latest_intel_report,
        )
    )
    asyncio.create_task(start_pending_alert_flusher(notifier=notifier))

    last_recovery_alert_time: float = 0.0
    orchestrator = build_default_orchestrator(
        config=config,
        provider=provider,
        notifier=notifier,
        live_client=live_client,
        multi_symbol_mode=use_multi_radar,
    )
    if latest_intel_report is not None:
        orchestrator.set_market_intelligence(latest_intel_report)
    if (
        args.mode == "live"
        and live_client is not None
        and config.risk.btc_unlock_mode == "PARTIAL_50"
    ):
        btc_pos = orchestrator._engine.get_open_position("BTCUSDT")
        if (
            btc_pos is not None
            and not partial_sell_done_by_symbol.get("BTCUSDT", False)
            and btc_pos.quantity >= 0.00025
        ):
            orchestrator._engine.execute_controlled_partial_unlock(
                symbol="BTCUSDT",
                fraction=0.50,
            )
    if initial_qualified_symbols:
        orchestrator.set_qualified_symbols(initial_qualified_symbols)
    if initial_swing_candidates:
        orchestrator.set_swing_candidate_symbols(initial_swing_candidates)
    if initial_adaptive_wide_symbols:
        orchestrator.set_adaptive_wide_stop_symbols(initial_adaptive_wide_symbols)
    if use_multi_radar:
        for sym_candles in initial_universe_candles.values():
            for seed_candle in sym_candles:
                orchestrator._upsert_candle(seed_candle)
    elif config.exchange.symbol in initial_universe_candles:
        for seed_candle in initial_universe_candles[config.exchange.symbol]:
            orchestrator._upsert_candle(seed_candle)

    while True:
        try:
            orchestrator.set_macro_regime(active_macro_regime)
            if not args.auto_select or args.max_events is not None:
                await orchestrator.run_realtime_session(max_ws_events=args.max_events)
                return

            rescan_seconds = max(args.rescan_hours * 3600.0, 180.0)
            try:
                await asyncio.wait_for(
                    orchestrator.run_realtime_session(max_ws_events=None),
                    timeout=rescan_seconds,
                )
                logger.warning(
                    "Realtime trading session completed unexpectedly; "
                    "restarting trading cycle."
                )
                continue
            except TimeoutError:
                buffered_check = orchestrator.get_buffered_universe_candles(
                    min_candles=60
                )
                if (
                    not orchestrator._engine.can_open_additional_positions()
                    and len(buffered_check) < len(config.universe.all_symbols)
                ):
                    held_syms = [
                        p.symbol for p in orchestrator._engine.active_positions
                    ]
                    logger.info(
                        "Skipping REST universe rescan while max slots (%s) are filled "
                        "or cash below minimum.",
                        ",".join(held_syms),
                    )
                    continue

                logger.info(
                    "Running scheduled %.2fh universe projection rescan...",
                    args.rescan_hours,
                )
                try:
                    buffered_universe = orchestrator.get_buffered_universe_candles(
                        min_candles=60
                    )
                    if len(buffered_universe) >= len(config.universe.all_symbols):
                        universe_candles = buffered_universe
                    elif BinanceMarketDataClient.is_cooldown_active():
                        logger.info(
                            "Skipping REST universe rescan: Binance 418 cooldown "
                            "active; using %d buffered symbols.",
                            len(buffered_universe),
                        )
                        universe_candles = buffered_universe
                    else:
                        universe_candles = await fetch_universe_candles(
                            config=config,
                            candle_count=args.backtest_candles,
                        )
                    if not universe_candles:
                        logger.info(
                            "Universe candles unavailable; keeping current symbol %s.",
                            config.exchange.symbol,
                        )
                        continue
                    if "BTCUSDT" in universe_candles:
                        active_macro_regime = evaluate_macro_regime(
                            universe_candles["BTCUSDT"], config.strategy
                        )
                        logger.info(
                            "Updated Macro Bitcoin regime: %s",
                            active_macro_regime.value,
                        )
                    rankings = evaluate_universe_projection(
                        candles_by_symbol=universe_candles,
                        config=config,
                    )
                    log_universe_ranking(rankings)
                    latest_intel_report = await intel_service.refresh(
                        candles_by_symbol=universe_candles
                    )
                    logger.info(
                        "MARKET INTELLIGENCE | %s",
                        format_market_intelligence_log(latest_intel_report),
                    )
                    orchestrator.set_market_intelligence(latest_intel_report)
                    blocked_rescan: set[str] = set()
                    if config.risk.enable_universal_3d_stabilization_lock:
                        blocked_rescan.update(
                            sym.upper() for sym in latest_intel_report.locked_symbols
                        )
                    if latest_intel_report.btc_lock_state == BtcLockState.LOCKED:
                        blocked_rescan.add("BTCUSDT")
                    filtered_rankings = [
                        r for r in rankings if r.symbol.upper() not in blocked_rescan
                    ]
                    orchestrator.set_qualified_symbols(
                        select_qualified_universe_symbols(
                            filtered_rankings or rankings, max_symbols=8
                        )
                    )
                    rescan_swing_candidates = select_swing_candidate_symbols(
                        rankings=rankings,
                        blocked_symbols=blocked_rescan,
                        max_symbols=5,
                        excluded_symbols=config.risk.swing_excluded_symbols,
                    )
                    if config.risk.require_strict_swing_uptrend:
                        strict_rescan = {
                            sym.upper()
                            for sym in latest_intel_report.swing_approved_symbols
                        }
                        rescan_swing_candidates = (
                            rescan_swing_candidates & strict_rescan
                        )
                    orchestrator.set_swing_candidate_symbols(rescan_swing_candidates)
                    rescan_adaptive_wide = select_adaptive_wide_stop_symbols(
                        rankings=rankings,
                        candles_by_symbol=universe_candles,
                        blocked_symbols=blocked_rescan,
                    )
                    orchestrator.set_adaptive_wide_stop_symbols(rescan_adaptive_wide)
                    logger.info(
                        "ADAPTIVE WIDE STOP-LOSS (4000 COP) | symbols=%s",
                        sorted(rescan_adaptive_wide) or "NONE",
                    )
                    for sym_candles in universe_candles.values():
                        for seed_candle in sym_candles:
                            orchestrator._upsert_candle(seed_candle)
                    pick_pool = filtered_rankings or rankings
                    if pick_pool and pick_pool[0].symbol != config.exchange.symbol:
                        new_symbol = pick_pool[0].symbol
                        config = replace(
                            config,
                            exchange=replace(config.exchange, symbol=new_symbol),
                        )
                except Exception as exc:
                    logger.warning(
                        "Periodic universe rescan failed (%s); "
                        "keeping current symbol %s.",
                        exc,
                        config.exchange.symbol,
                    )
        except Exception as session_exc:
            now_ts = time.time()
            sleep_duration = (
                600.0
                if "418" in str(session_exc)
                or "MarketDataIngestionError" in type(session_exc).__name__
                else 30.0
            )
            logger.error(
                "Trading session encountered error (%s); resuming in %.0fs...",
                session_exc,
                sleep_duration,
            )
            if now_ts - last_recovery_alert_time >= 900.0:
                last_recovery_alert_time = now_ts
                notifier.send_alert(
                    format_recovery_alert(
                        error=session_exc,
                        sleep_seconds=sleep_duration,
                    )
                )
            await asyncio.sleep(sleep_duration)


def main(argv: Sequence[str] | None = None) -> None:
    """Entrypoint for starting the paper trading, scanning, or live runner.

    Args:
        argv: Optional list of CLI argument strings.
    """
    configure_structured_logging()
    parsed_args = parse_cli_arguments(argv)
    try:
        asyncio.run(run_application(parsed_args))
    except KeyboardInterrupt:
        logger.info("Trading pipeline session stopped by user.")


if __name__ == "__main__":
    main()

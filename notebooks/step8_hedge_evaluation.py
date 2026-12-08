"""Development-only evaluation on complete market calendars.

Arrays use (session, account). Independent hard-band and partial-adjustment
accounts reproduce the project's idealized fixed-coefficient return accounting.
A partial adjustment is a development comparator motivated by Gârleanu and
Pedersen (2013), not their optimal policy. Fee scenarios price hedge turnover
only. Stock rebalancing, bid/ask execution, financing and borrow are unobserved.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from os import cpu_count
from types import SimpleNamespace

import numpy as np
import pandas as pd


from hedging.domain import TradingCalendar
from hedging.evaluation import expected_sessions, select_events
from hedging.models import Forecasts, ReferenceInputs
from hedging.models.methods.reference_forecast import carry_forward_levels
from hedging.real_data.cohort_io import SPY_PERMNO
from hedging.strategy import hedge_instructions, replay_returns, revision_targets
from hedging.strategy.accounting import ReplayPolicy


LIMITS = (-1.0, 2.0)


def attach_public_decisions(
    frame: pd.DataFrame, forecasts: dict[str, Forecasts], *, hedge_id=None
) -> pd.DataFrame:
    """Project the team's dated forecasts and decisions onto a local evaluation tape."""
    keys = pd.MultiIndex.from_frame(frame[["series_id", "session"]])
    if not keys.is_unique or not forecasts:
        raise ValueError("Expected unique evaluation keys and named forecasts")
    instruments = {
        f.signals.market_id
        for f in forecasts.values()
        if isinstance(f.signals, ReferenceInputs)
    }
    if "decision_hedge_id" in frame:
        instruments.update(frame.decision_hedge_id.unique())
    if hedge_id is not None:
        instruments.add(hedge_id)
    if len(instruments) != 1:
        raise ValueError(
            "Expected one declared hedge instrument for this decision tape"
        )
    hedge_id = next(iter(instruments))
    common = {}
    values = {}
    for method, forecast in forecasts.items():
        if forecast.method_id != method:
            raise ValueError("Forecast delivery does not use the requested method ID")
        instructions = hedge_instructions(
            forecast, strategy_id=method, hedge_id=hedge_id, band=0, limits=LIMITS
        )
        revisions = revision_targets(forecast, limits=LIMITS)

        def align(rows):
            keyed = rows.set_index(
                ["series_id", "signal_session"], verify_integrity=True
            )
            if len(keyed) != len(keys) or not keys.isin(keyed.index).all():
                raise ValueError(f"Decision tape differs from forecast scope: {method}")
            return keyed.reindex(keys)

        h2 = align(instructions)
        h3 = align(forecast.rows.loc[forecast.rows.horizon.eq(3)])
        revision = align(revisions)
        common_rows = {
            "decision_source_id": h2.source_id,
            "decision_clock_id": h2.clock_id,
            "decision_hedge_id": h2.hedge_id,
            "decision_previous_session": pd.Series(
                forecast.signals.calendar.previous_session, index=keys
            ),
            "decision_execution_session": h2.execution_session,
            "decision_target_session": h2.target_session,
            "decision_old_hedge": revision.old_hedge,
        }
        for name, column in common_rows.items():
            original = common.get(
                name,
                pd.Series(frame[name].array, index=keys) if name in frame else None,
            )
            if (
                original is not None
                and not (column.eq(original) | (column.isna() & original.isna()))
                .fillna(False)
                .all()
            ):
                raise ValueError(f"Incompatible decision context: {name}")
            common[name] = column
        values.update(
            {
                f"{method}_h2": h2.beta_level,
                f"{method}_h3": h3.beta_level,
                f"{method}_instruction_target": h2.target_ratio,
                f"{method}_instruction_status": h2.status.astype("category"),
                f"{method}_revision_target": revision.target_ratio,
                f"{method}_revision_status": revision.status.astype("category"),
            }
        )
    add = pd.DataFrame(
        {k: v.array for k, v in {**common, **values}.items()}, index=frame.index
    )
    return pd.concat(
        [frame.drop(columns=add.columns.intersection(frame.columns)), add], axis=1
    )


def reference_levels(
    frame, clock, source_id, method, after, *, reference_spec_id, hedge_id=SPY_PERMNO
):
    """Carry forward an observed reference on the study's common revision anchor."""
    rows = frame[["series_id", "session", "beta_before"]].assign(beta_after=after)
    inputs = ReferenceInputs(
        rows, clock, source_id, reference_spec_id, market_id=hedge_id
    )
    return carry_forward_levels(inputs, method_id=method)


def _replay_stock(job):
    """Deliver one stock's dated instructions to the shared return accounting."""
    (
        clock,
        sid,
        stock_return,
        market_return,
        stock_ok,
        market_ok,
        terminal,
        instructions,
        fraction,
        initial,
    ) = job
    dates = clock.sessions
    hedge_id = instructions.hedge_id.iloc[0]
    identity = dict(
        series_id=sid, hedge_id=hedge_id, source_id=instructions.source_id.iloc[0]
    )
    method = instructions.strategy_id.iloc[0]
    facts = pd.DataFrame(
        dict(
            **identity,
            session=dates,
            stock_excess=stock_return,
            hedge_excess=market_return,
            stock_tradable=stock_ok,
            hedge_tradable=market_ok,
            stock_exit=terminal,
            settlement=False,
        )
    )
    ratios = instructions.target_ratio.to_numpy(dtype=float)
    policy = ReplayPolicy(
        1.0, 1.0, LIMITS, 0.0, 0.0, "first_tradable_close", initial_ratio=initial
    )

    def replay():
        return replay_returns(
            clock,
            facts,
            instructions,
            series_id=sid,
            hedge_id=hedge_id,
            strategy_id=method,
            policy=policy,
            expected_signals=dates[:-2],
            liquidation_session=dates[-1],
        )

    def executable(positions):
        return (
            stock_ok[1:-1]
            & market_ok[1:-1]
            & np.isfinite(ratios)
            & positions.beginning_stock_exposure.to_numpy()[1:-1].astype(bool)
            & positions.ending_stock_exposure.to_numpy()[1:-1].astype(bool)
        )

    positions = replay()
    can_adjust = executable(positions)
    if fraction != 1.0:
        if instructions.band.iloc[0] != 0.0 or not 0.0 < fraction < 1.0:
            raise ValueError(
                "Step 8 partial adjustment uses a fraction in (0, 1) and zero band"
            )
        # The stock entry and exit schedule is independent of the hedge target.
        # Compute realized partial fills on that schedule, then use only fills
        # through each signal close to form its next instruction.
        start = policy.clipped(initial)
        sequence = pd.Series(np.r_[start, ratios[can_adjust]])
        holdings = sequence.ewm(alpha=fraction, adjust=False).mean().to_numpy()
        fills_to_signal = np.r_[0, np.cumsum(can_adjust)[:-1]]
        opening_target = holdings[fills_to_signal]
        instructions["target_ratio"] = opening_target + fraction * (
            ratios - opening_target
        )
        positions = replay()
    opening = positions.beginning_hedge_exposure.to_numpy()
    distance = np.full(len(dates), np.nan)
    distance[1:-1] = np.where(can_adjust, np.abs(ratios - opening[1:-1]), np.nan)
    return (
        positions.gross_excess_return.to_numpy(),
        positions.unhedged_excess_return.to_numpy(),
        positions.hedge_turnover_proxy.to_numpy(),
        distance,
        opening,
        positions.beginning_stock_exposure.to_numpy().astype(bool),
    )


def replay_panel(
    clock,
    accounts,
    y,
    x,
    stock_trade,
    hedge_trade,
    terminal,
    delivered,
    *,
    fraction=1.0,
    initial=1.0,
    executor=None,
):
    """Compose the existing replay once per stock, then stack its reported fields."""
    jobs = (
        (clock, sid, *values, fraction, initial)
        for sid, *values in zip(
            accounts,
            y.T,
            x.T,
            stock_trade.T,
            hedge_trade.T,
            terminal.T,
            delivered,
            strict=True,
        )
    )

    def stack(results):
        fields = ("gross", "unhedged", "turnover", "distance", "opening", "stock_open")
        return SimpleNamespace(
            **{
                name: np.column_stack(columns)
                for name, columns in zip(
                    fields, zip(*results, strict=True), strict=True
                )
            }
        )

    if executor is not None:
        return stack(executor.map(_replay_stock, jobs, chunksize=4))
    if len(accounts) < 16:
        return stack(map(_replay_stock, jobs))
    with ProcessPoolExecutor(max_workers=min(8, cpu_count() or 1)) as pool:
        return stack(pool.map(_replay_stock, jobs, chunksize=4))


def _observed_clock(frame):
    previous = frame.decision_previous_session.drop_duplicates()
    if len(previous) != 1:
        raise ValueError("Expected one preceding close on the observed tape")
    clock = TradingCalendar(
        pd.Index(frame.session.unique()).sort_values(),
        previous_session=None if pd.isna(previous.iloc[0]) else previous.iloc[0],
    )
    if not frame.decision_clock_id.eq(clock.clock_id).all():
        raise ValueError("Observed sessions do not match the decision calendar")
    return clock


def _instructions(frame, method, *, policy_id=None, band=0):
    """Restore the already published rows without recomputing their dates or targets."""
    issued = frame.loc[frame.decision_target_session.notna()]
    return pd.DataFrame(
        dict(
            series_id=issued.series_id,
            hedge_id=issued.decision_hedge_id,
            source_id=issued.decision_source_id,
            clock_id=issued.decision_clock_id,
            method_id=method,
            strategy_id=policy_id or method,
            signal_session=issued.session,
            execution_session=issued.decision_execution_session,
            target_session=issued.decision_target_session,
            target_ratio=issued[f"{method}_instruction_target"],
            band=band,
            limit_low=LIMITS[0],
            limit_high=LIMITS[1],
            status=issued[f"{method}_instruction_status"],
        )
    )


def _mean(values, mask, axis=None):
    mask = mask & np.isfinite(values)
    denominator = np.sum(mask, axis=axis)
    return np.divide(
        np.where(mask, values, 0.0).sum(axis=axis),
        denominator,
        out=np.full(np.shape(denominator), np.nan),
        where=denominator > 0,
    )


class Panel:
    """Read an explicitly rectangular calendar without compressing an issuer's gaps."""

    def __init__(self, table, date, account):
        self.data = table.sort_values([date, *account])
        self.dates = pd.Index(self.data[date].unique())
        self.keys = self.data[account].drop_duplicates(ignore_index=True)
        n, k = len(self.dates), len(self.keys)
        if (
            n == 0
            or k == 0
            or len(self.data) != n * k
            or self.data.duplicated([date, *account]).any()
        ):
            raise ValueError(
                "Supply all market-session/account rows, including missing returns"
            )
        self.shape = (n, k)

    def field(self, name, boolean=False):
        column = self.data[name]
        if boolean:
            values = column.fillna(False).to_numpy(dtype=bool)
        else:
            values = column.to_numpy(dtype=float, na_value=np.nan)
        return values.reshape(self.shape)


def _lag(array, periods):
    result = np.full(array.shape, np.nan)
    if periods:
        result[periods:] = array[:-periods]
    else:
        result[:] = array
    return result


def _events(panel):
    clock = _observed_clock(panel.data)
    ids = pd.Index(panel.keys.series_id)
    schedule = expected_sessions(clock, ids, first=panel.dates[0], last=panel.dates[-1])
    events = select_events(
        schedule,
        panel.data[["series_id", "session", "is_extreme"]],
        calendar=clock,
        cooldown_sessions=6,
        cooldown_scope="per_stock",
    )
    accepted = events.loc[events.event_status.eq("accepted")]
    i = clock.sessions.get_indexer(accepted.signal_session)
    j = ids.get_indexer(accepted.series_id)
    return i, j


def _event_data(p, methods, energy_cut, *, require_parent_support=False):
    y, x = p.field("stock_excess"), p.field("market_excess")
    can = p.field("stock_can_trade", True) & p.field("market_can_trade", True)
    ok = (
        np.isfinite(x) & np.isfinite(y) & can & p.field("paired_return_available", True)
    )
    ok &= ~p.field("is_terminal", True)
    i, j = _events(p)
    old = p.field("decision_old_hedge")[i, j]
    keys = p.keys.iloc[j].reset_index(drop=True)
    keys["signal_session"] = p.dates.to_numpy()[i]
    keys["size_quintile"] = p.field("size_quintile")[i, j]
    energy = p.field("market_energy_5")[i, j]
    keys["energy"] = np.where(
        ~np.isfinite(energy),
        "unavailable",
        np.where(energy > energy_cut, "high", "low"),
    )
    records, coverage = [], []
    targets = np.column_stack(
        [p.field(f"{method}_revision_target")[i, j] for method in methods]
    )
    ready = np.isfinite(targets).all(axis=1)
    if require_parent_support:
        ready &= p.field("v1_event_eligible", True)[i, j]
    target = p.data.decision_target_session.to_numpy().reshape(p.shape)[i, j]
    execution = p.data.decision_execution_session.to_numpy().reshape(p.shape)[i, j]
    target_idx = p.dates.get_indexer(target)
    execution_idx = p.dates.get_indexer(execution)
    for h in (1, 5):
        indices = target_idx[:, None] + np.arange(h)
        beyond = (target_idx < 0) | (indices[:, -1] >= len(p.dates))
        safe = np.clip(indices, 0, len(p.dates) - 1)
        exec_ok = (execution_idx >= 0) & can[np.maximum(execution_idx, 0), j]
        window = np.all(ok[safe, j[:, None]], axis=1)
        eligible = ~beyond & exec_ok & window & np.isfinite(old)
        common = eligible & ready
        reasons = np.select(
            [
                beyond,
                ~exec_ok,
                ~window,
                ~np.isfinite(old),
                ~ready,
            ],
            [
                "outside_window",
                "nontradable_execution",
                "unavailable_outcome",
                "missing_reference",
                "missing_forecast",
            ],
            default="available",
        )
        for reason, count in zip(*np.unique(reasons, return_counts=True), strict=True):
            coverage.append(dict(horizon=h, status=reason, events=count))
        common_idx = np.flatnonzero(common)
        yy, xx = y[safe[common], j[common, None]], x[safe[common], j[common, None]]
        base = ((yy - old[common, None] * xx) ** 2).mean(axis=1)
        for k, m in enumerate(methods):
            g = keys.iloc[common_idx].copy()
            g["horizon"], g["method"] = h, m
            g["hold_mse"] = base
            g["mse"] = ((yy - targets[common, k, None] * xx) ** 2).mean(axis=1)
            g["delta_mse"] = g.mse - g.hold_mse
            records.append(g)
    scored = [g for g in records if not g.empty]
    evidence = (
        pd.concat(scored, ignore_index=True) if scored else records[0].iloc[:0].copy()
    )
    return evidence, pd.DataFrame(coverage)


def _block_counts(n, length, draws, seed):
    b = min(n, length)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - b + 1, size=(draws, (n + b - 1) // b))
    blocks = (starts[:, :, None] + np.arange(b)).reshape(draws, -1)[:, :n]
    offset = np.arange(draws)[:, None] * n
    return np.bincount((offset + blocks).ravel(), minlength=draws * n).reshape(draws, n)


def _interval_limits(draws):
    """Follow shared inference's all-finite rule on reused paired draws."""
    return (
        np.quantile(draws, [0.025, 0.975])
        if np.isfinite(draws).all()
        else (np.nan, np.nan)
    )


def _block_ci(counts, series):
    arr = np.asarray(series, float)
    num = counts @ np.nan_to_num(arr)
    den = counts @ np.isfinite(arr).astype(float)
    z = np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)
    return _interval_limits(z)


def _strata(size, energy, cut):
    yield "all", "all", np.ones(energy.shape, bool)
    for k in range(1, 6):
        yield "size_quintile", str(k), size == k
    yield "signal_market_energy", "low", energy <= cut
    yield "signal_market_energy", "high", energy > cut


def _event_summaries(events, dates, counts):
    rows = []
    if events.empty:
        return pd.DataFrame()

    def groups(frame):
        yield "all", "all", frame
        for field in ("size_quintile", "energy"):
            for value, g in frame.groupby(field, sort=False, observed=True):
                yield field, str(value), g

    for (method, h), by in events.groupby(["method", "horizon"], sort=False):
        for stratum, value, g in groups(by):
            ds = (
                g.groupby("signal_session")
                .delta_mse.agg(["sum", "count"])
                .reindex(dates, fill_value=0.0)
            )
            num = counts @ ds["sum"].to_numpy()
            den = counts @ ds["count"].to_numpy(dtype=float)
            boot = np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)
            lo, hi = _interval_limits(boot)
            rows.append(
                dict(
                    method=method,
                    horizon=h,
                    stratum=stratum,
                    group=value,
                    events=len(g),
                    dates=g.signal_session.nunique(),
                    mse=g.mse.mean(),
                    hold_mse=g.hold_mse.mean(),
                    delta_mse=g.delta_mse.mean(),
                    lower95=lo,
                    upper95=hi,
                )
            )
    return pd.DataFrame(rows)


def _account_summary(a, dates, size, risk_energy, fee_energy, cut, fee_bps, method):
    results = []
    for stratum, group, mask in _strata(size, risk_energy, cut):
        valid = mask & np.isfinite(a.gross)
        n = valid.sum(axis=1)
        if not np.any(n):
            continue
        gross_mse = _mean(a.gross**2, valid, axis=1)
        unhedged_mse = _mean(a.unhedged**2, valid, axis=1)
        gm, um = np.nanmean(gross_mse), np.nanmean(unhedged_mse)
        # Fees attach to the trade close, including opening and terminal liquidation.
        # Fee and risk strata follow the signal observable for each respective action.
        cost_mask = (
            mask
            if stratum != "signal_market_energy"
            else (fee_energy <= cut if group == "low" else fee_energy > cut)
        )
        exposed = cost_mask & (a.stock_open | (a.opening != 0) | (a.turnover != 0))
        turn = _mean(a.turnover, exposed, axis=1)
        mean_gross = np.nanmean(_mean(a.gross, valid, axis=1))
        mean_turn = np.nanmean(turn) if np.isfinite(turn).any() else np.nan
        # Matched daily fee proxy: sum fees on *all* active records, then use same
        # denominator for gross and cost. Missing marked P&L is never a zero gain.
        groupsame = mask & (a.stock_open | (a.opening != 0) | (a.turnover != 0))
        known_net = groupsame & (
            np.isfinite(a.gross) | (~a.stock_open & (a.opening == 0))
        )
        earning = np.where(~a.stock_open & (a.opening == 0), 0.0, a.gross)
        eligible_pnl = _mean(earning, known_net, axis=1)
        charge = _mean(a.turnover, known_net, axis=1)
        tail_loss = -a.gross[valid]
        q = np.quantile(tail_loss, 0.99)
        row = dict(
            method=method,
            stratum=stratum,
            group=group,
            stock_days=int(n.sum()),
            dates=int((n > 0).sum()),
            mse=gm,
            unhedged_mse=um,
            risk_eliminated=1 - gm / um if um > 0 else np.nan,
            mean_gross_excess=mean_gross,
            loss_var99=q,
            loss_es99=tail_loss[tail_loss >= q].mean(),
            turnover_per_active_day=mean_turn,
            total_turnover=a.turnover[cost_mask].sum(),
            unknown_active_pnl=int((groupsame & ~known_net).sum()),
            turnover_on_unknown_pnl=a.turnover[groupsame & ~known_net].sum(),
        )
        row["known_net_stock_days"] = int(known_net.sum())
        row["mean_gross_on_net_support"] = np.nanmean(eligible_pnl)
        for fee in fee_bps:
            row[f"mean_fee_{fee:g}bp"] = np.nanmean(charge) * fee * 1e-4
            row[f"total_fee_{fee:g}bp"] = row["total_turnover"] * fee * 1e-4
            row[f"mean_net_excess_{fee:g}bp"] = np.nanmean(
                eligible_pnl - fee * 1e-4 * charge
            )
        results.append(row)
    return results


def _turnover(account):
    active = account.stock_open | (account.opening != 0) | (account.turnover != 0)
    daily = _mean(account.turnover, active, axis=1)
    return np.nanmean(daily) if np.isfinite(daily).any() else np.nan


def _publish_speed_control(frame, method, *, plan=None):
    pieces = []
    for (source, clock_id, hedge_id), rows in frame.groupby(
        ["decision_source_id", "decision_clock_id", "decision_hedge_id"], sort=False
    ):
        clock = _observed_clock(rows) if plan is None else plan.calendars[clock_id]
        forecast = reference_levels(
            rows,
            clock,
            source,
            method,
            rows[f"{method}_h2"],
            reference_spec_id="step8-turnover-matched-reference",
            hedge_id=hedge_id,
        )
        if f"{method}_h3" in rows:
            published = forecast.rows.drop(
                columns=["source_id", "clock_id", "method_id"]
            )
            keys = ["series_id", "session"]
            previous = rows.set_index(keys)[f"{method}_h3"]
            h3 = published.horizon.eq(3) & published.target_session.notna()
            lookup = pd.MultiIndex.from_frame(
                published.loc[h3, ["series_id", "signal_session"]]
            )
            level = previous.reindex(lookup).to_numpy(dtype=float)
            published.loc[h3, "beta_level"] = level
            published.loc[h3, "status"] = np.where(
                np.isfinite(level), "available", "missing_reference"
            )
            forecast = Forecasts(
                forecast.signals,
                None,
                method,
                published,
                {
                    **forecast.provenance,
                    "forecast_rule": "weight the selected reference controls",
                },
            )
        pieces.append(attach_public_decisions(rows, {method: forecast}))
    return pd.concat(pieces).reindex(frame.index)


def apply_matched_slow(panel, selection, *, plan=None):
    """Publish two horizon levels using the fixed development-selected speed mixture."""
    choice = selection.loc[selection.selected_on_development].iloc[0]
    for h in (2, 3):
        left = panel[f"{choice.slower_method}_h{h}"]
        weight = float(choice.faster_weight)
        if weight == 0:
            panel[f"turnover_matched_ew_h{h}"] = left
        else:
            right = panel[f"{choice.faster_method}_h{h}"]
            panel[f"turnover_matched_ew_h{h}"] = (1 - weight) * left + weight * right
    return _publish_speed_control(panel, "turnover_matched_ew", plan=plan)


def _match_speed(p, methods, turns, realized, rerun):
    """Interpolate neighboring EW controls only within their attainable turnover range."""
    rows = [
        dict(
            method=m,
            slower_method=m,
            faster_method=m,
            faster_weight=0.0,
            turnover=turns[m],
            target_turnover=realized,
            absolute_gap=abs(turns[m] - realized),
        )
        for m in methods
    ]
    below = [r for r in rows if r["turnover"] <= realized]
    above = [r for r in rows if r["turnover"] >= realized]
    if below and above:
        low = max(below, key=lambda r: r["turnover"])
        high = min(above, key=lambda r: r["turnover"])
        if low["method"] != high["method"]:
            left, right = low["method"], high["method"]
            a, b = p.field(left + "_h2"), p.field(right + "_h2")
            # Use the actual replay loss-independent turnover at each trial.
            from scipy.optimize import brentq

            def gap(w):
                return _turnover(rerun((1 - w) * a + w * b)) - realized

            if gap(0.0) * gap(1.0) < 0:
                w = brentq(gap, 0.0, 1.0, xtol=1e-7)
                tr = realized + gap(w)
                rows.append(
                    dict(
                        method="turnover_matched_ew",
                        slower_method=left,
                        faster_method=right,
                        faster_weight=w,
                        turnover=tr,
                        target_turnover=realized,
                        absolute_gap=abs(realized - tr),
                    )
                )
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(
            ["absolute_gap", "method"], kind="stable", ignore_index=True
        )
        result["selected_on_development"] = result.index == 0
        result["target_bracketed"] = bool(below and above)
        result["match_status"] = np.where(
            result.absolute_gap < 1e-7, "matched", "nearest_candidate"
        )
    return result


def evaluate_real(
    panel,
    methods,
    *,
    primary,
    energy_cut,
    slow_methods=(),
    fee_bps=(1, 5, 10),
    draws=1999,
    block_length=20,
    seed=529405,
    band_quantiles=(0.5, 0.75),
    partial_fraction=0.5,
    accounts=None,
):
    """Experiment A and B on development stock returns. Forecasts are unclipped levels.

    Each method has columns NAME_h2, NAME_h3. All slow candidates are scored
    with zero band; nominate the closest turnover to primary with deterministic
    ties. Thresholds use the zero-band primary's distribution of executable
    target gaps, with candidate-specific account paths subsequently replayed.
    """
    methods = tuple(dict.fromkeys([*methods, *slow_methods]))
    if primary not in methods or not methods:
        raise ValueError("Primary forecast must be one of the supplied methods")
    p = Panel(panel, "session", ["series_id"])
    clock = _observed_clock(p.data)
    dates = pd.DatetimeIndex(clock.sessions)
    if dates.min() < pd.Timestamp("2006-01-01") or dates.max() > pd.Timestamp(
        "2014-12-31"
    ):
        raise ValueError("Development replay is bounded to 2006–2014")
    counts = _block_counts(len(dates), block_length, draws, seed).astype(float)
    y = np.where(
        p.field("paired_return_available", True), p.field("stock_excess"), np.nan
    )
    x = p.field("market_excess")
    can = p.field("stock_can_trade", True)
    market_can = p.field("market_can_trade", True)
    terminal = p.field("is_terminal", True)
    size = p.field("size_quintile")
    energy = p.field("market_energy_5")
    erisk, efee = _lag(energy, 2), _lag(energy, 1)
    all_rows = []
    periods = []
    squared_returns = {}
    bands = []

    def account_for(method, tape, *, policy_id=None, band=0.0, fraction=1.0):
        delivered = (
            _instructions(frame, method, policy_id=policy_id, band=band)
            for _, frame in tape.groupby("series_id", sort=True)
        )
        return replay_panel(
            clock,
            p.keys.series_id,
            y,
            x,
            can,
            market_can,
            terminal,
            delivered,
            fraction=fraction,
        )

    def run(method, *, forecast_method=None, band=0.0, fraction=1.0):
        account = account_for(
            forecast_method or method,
            p.data,
            policy_id=method,
            band=band,
            fraction=fraction,
        )
        return summarize(method, account)

    def summarize(method, account):
        stats = _account_summary(
            account, dates, size, erisk, efee, energy_cut, fee_bps, method
        )
        for period, lo, hi in [
            ("calibration", 2006, 2009),
            ("rehearsal", 2010, 2011),
            ("archive", 2012, 2014),
        ]:
            within = (dates.year >= lo) & (dates.year <= hi)
            if not within.any():
                continue
            g, u = account.gross[within], account.unhedged[within]
            valid = np.isfinite(g)
            if not valid.any():
                continue
            mse = np.nanmean(_mean(g * g, valid, axis=1))
            base = np.nanmean(_mean(u * u, valid, axis=1))
            loss = -g[valid]
            tail = np.quantile(loss, 0.99)
            active = (
                account.stock_open[within]
                | (account.opening[within] != 0)
                | (account.turnover[within] != 0)
            )
            turns = _mean(account.turnover[within], active, axis=1)
            row = dict(
                method=method,
                period=period,
                dates=int(valid.any(axis=1).sum()),
                stock_days=int(valid.sum()),
                mse=mse,
                unhedged_mse=base,
                risk_eliminated=1 - mse / base if base > 0 else np.nan,
                loss_var99=tail,
                loss_es99=loss[loss >= tail].mean(),
                turnover_per_active_day=np.nanmean(turns),
            )
            periods.append(row)
        all_rows.extend(stats)
        squared_returns[method] = account.gross**2
        return account

    availability = []
    for m in methods:
        forecasts = p.field(m + "_h2")
        account = run(m)
        if accounts is not None:
            accounts[m] = account
        tr = can & market_can
        availability.append(
            dict(
                method=m,
                tradable_closes=int(tr.sum()),
                available_h2_at_tradable_close=int((tr & np.isfinite(forecasts)).sum()),
                missing_h2_at_tradable_close=int((tr & ~np.isfinite(forecasts)).sum()),
                available_h3_at_tradable_close=int(
                    (tr & np.isfinite(p.field(m + "_h3"))).sum()
                ),
            )
        )
        if m == primary:
            distances = account.distance[np.isfinite(account.distance)]
            for q in band_quantiles:
                if len(distances):
                    bands.append(
                        dict(
                            method=m,
                            quantile=q,
                            delta_h=np.quantile(distances, q),
                            admissible_updates=len(distances),
                        )
                    )
    del account
    for delta in dict.fromkeys(r["delta_h"] for r in bands):
        if delta > 0:
            run(f"{primary}/band={delta:.8g}", forecast_method=primary, band=delta)
    if partial_fraction is not None:
        if not 0 < partial_fraction < 1:
            raise ValueError("A partial fraction must lie inside (0,1)")
        run(
            f"{primary}/partial={partial_fraction:g}",
            forecast_method=primary,
            fraction=partial_fraction,
        )
    tab = pd.DataFrame(all_rows)
    turns = tab.loc[tab.stratum.eq("all")].set_index("method").turnover_per_active_day

    def trial(level):
        fields = [
            "series_id",
            "session",
            "beta_before",
            "decision_source_id",
            "decision_clock_id",
            "decision_previous_session",
            "decision_hedge_id",
        ]
        trial_tape = p.data[fields].assign(turnover_trial_h2=level.ravel())
        return account_for(
            "turnover_trial",
            _publish_speed_control(trial_tape, "turnover_trial"),
            policy_id="turnover_trial",
        )

    cand = _match_speed(
        p,
        slow_methods,
        turns,
        turns[primary],
        trial,
    )
    if not cand.empty:
        p.data = apply_matched_slow(p.data, cand)
        run("turnover_matched_ew")
        methods = (*methods, "turnover_matched_ew")
        tab = pd.DataFrame(all_rows)
    contrast = []
    reference_loss = squared_returns[primary]
    for m, loss in squared_returns.items():
        paired = np.isfinite(loss) & np.isfinite(reference_loss)
        for stratum, group, mask in _strata(size, erisk, energy_cut):
            support = paired & mask
            if not support.any():
                continue
            difference = _mean(loss - reference_loss, support, axis=1)
            lo, hi = _block_ci(counts, difference)
            contrast.append(
                dict(
                    method=m,
                    reference=primary,
                    stratum=stratum,
                    group=group,
                    paired_stock_days=int(support.sum()),
                    paired_dates=int(support.any(axis=1).sum()),
                    paired_mean_delta_mse=np.nanmean(difference),
                    lower95=lo,
                    upper95=hi,
                )
            )
    events, event_coverage = _event_data(p, methods, energy_cut)
    event_summary = _event_summaries(events, dates, counts)
    cov = pd.DataFrame(
        [
            dict(
                issuers=p.shape[1],
                calendar_sessions=p.shape[0],
                scheduled_stock_days=y.size,
                terminal_rows=terminal.sum(),
                unknown_terminal_returns=(terminal & ~np.isfinite(y)).sum(),
                nontradable_stock_days=(~can).sum(),
                missing_stock_returns=(~np.isfinite(y)).sum(),
            )
        ]
    )
    return dict(
        real_event_summary=event_summary,
        real_event_coverage=event_coverage,
        real_sequential=tab,
        real_sequential_periods=pd.DataFrame(periods),
        real_forecast_coverage=pd.DataFrame(availability),
        real_contrasts=pd.DataFrame(contrast),
        real_band_candidates=pd.DataFrame(bands),
        real_slow_turnover=cand,
        real_coverage=cov,
    )


@lru_cache(maxsize=24)
def _cluster_weights(k, draws, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(k, np.full(k, 1 / k), size=draws).astype(float)


def _stock_cluster(table, cols, seed, draws):
    """Resample entire anchor stocks; keep their families, days and siblings intact."""
    totals = table.groupby("stock_id", sort=True)[cols].sum()
    counts = table.groupby("stock_id", sort=True)[cols].count()
    weights = _cluster_weights(len(totals), draws, seed)
    numerator = weights @ totals.to_numpy()
    denominator = weights @ counts.to_numpy()
    simulations = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 0,
    )
    return np.array([_interval_limits(column) for column in simulations.T])


def evaluate_simulation(
    panel, methods, *, energy_cut, draws=1999, seed=529405, primary=None, plan=None
):
    """Control the common pre-onset position and compare paired losses with hold and N.

    Daily dynamic positions follow t's H2 target only for outcomes ending at t+2
    or later. Holding and dynamic positions start at the same pre-onset ratio.
    The group bootstrap resamples stock anchors conditional on the observed SPY.
    """
    names = list(methods)
    required = (
        "family_id",
        "stock_id",
        "variant",
        "mechanism",
        "relative_day",
        "series_id",
        "session",
        "stock_excess",
        "market_excess",
        "true_beta",
        "beta_before",
        "market_energy_5",
    )
    if set(required).difference(panel):
        raise ValueError(
            f"Missing simulation columns: {sorted(set(required).difference(panel))}"
        )
    dynamic = []
    revised = []
    for ident, frame in panel.groupby(
        ["family_id", "stock_id", "variant", "mechanism"], observed=True, sort=False
    ):
        f = frame.sort_values("relative_day").set_index(
            "relative_day", verify_integrity=True
        )
        if f.series_id.nunique() != 1 or f.decision_clock_id.nunique() != 1:
            raise ValueError(
                "Expected one declared series and clock per simulated sibling"
            )
        sid = f.series_id.iloc[0]
        clock = (
            _observed_clock(f)
            if plan is None
            else plan.calendars[plan.paths[sid].clock_id]
        )
        if (
            not f.decision_clock_id.eq(clock.clock_id).all()
            or not f.stock_can_trade.eq(True).fillna(False).all()
            or not f.market_can_trade.eq(True).fillna(False).all()
            or not f.is_terminal.eq(False).fillna(False).all()
        ):
            raise ValueError(
                "The paired simulation requires its registered clock and a tradable path"
            )
        ages = f.index.to_numpy(dtype=int)
        if -1 not in ages or 0 not in ages or (np.diff(ages) != 1).any():
            raise ValueError(
                "Paired evaluation needs a contiguous path including pre-onset and onset"
            )
        h0 = f.loc[0, "decision_old_hedge"]
        onset_energy = f.loc[0, "market_energy_5"]
        if not np.isfinite([h0, onset_energy]).all():
            raise ValueError(
                "Paired family lacks its common pre-onset hedge or onset energy"
            )
        keys = dict(
            zip(["family_id", "stock_id", "variant", "mechanism"], ident, strict=True)
        )
        keys["energy"] = "high" if onset_energy > energy_cut else "low"
        ys = f.stock_excess.to_numpy(float)
        xs = f.market_excess.to_numpy(float)
        betas = f.true_beta.to_numpy(float)
        index0 = f.index.get_loc(0)
        horizon = min(20, int(ages[-1]) - 1)
        if horizon < 1:
            continue
        used = slice(index0 + 2, index0 + 2 + horizon)
        hold_loss = np.mean((ys[used] - h0 * xs[used]) ** 2)
        hold_struct = np.mean((betas[used] - h0) ** 2 * xs[used] ** 2)
        # Score the 20 returns after execution. Initial and terminal account
        # flows do not enter response turnover on the matched experiment window.
        signal_rows = f.iloc[index0 : index0 + horizon]
        account_rows = f.iloc[index0 : used.stop]
        facts = account_rows[["series_id", "session", "stock_excess"]].assign(
            source_id=account_rows.decision_source_id,
            hedge_id=account_rows.decision_hedge_id,
            hedge_excess=account_rows.market_excess,
            stock_tradable=account_rows.stock_can_trade,
            hedge_tradable=account_rows.market_can_trade,
            stock_exit=account_rows.is_terminal,
            settlement=False,
        )
        policy = ReplayPolicy(
            1.0, 1.0, LIMITS, 0.0, 0.0, "first_tradable_close", initial_ratio=h0
        )
        for m in names:
            positions = replay_returns(
                clock,
                facts,
                _instructions(signal_rows, m),
                series_id=sid,
                hedge_id=facts.hedge_id.iloc[0],
                strategy_id=m,
                policy=policy,
                first_session=facts.session.iloc[0],
                last_session=facts.session.iloc[-1],
                expected_signals=signal_rows.session,
            )
            scored = positions.iloc[2:]
            beta_error = (betas[used] - scored.beginning_hedge_exposure.to_numpy()) ** 2
            mse = np.mean(scored.gross_excess_return.to_numpy() ** 2)
            dynamic.append(
                dict(
                    **keys,
                    method=m,
                    days=horizon,
                    mse=mse,
                    hold_mse=hold_loss,
                    gain_vs_hold=hold_loss - mse,
                    turnover=positions.hedge_turnover_proxy.iloc[1 : horizon + 1].sum(),
                    beta_mse=np.mean(beta_error),
                    systematic_gain=hold_struct - np.mean(beta_error * xs[used] ** 2),
                )
            )
        for elapsed in (0, 1, 3, 5, 10, 20):
            s = index0 + elapsed
            if s >= len(f):
                continue
            local = f.decision_old_hedge.iloc[s]
            actions = f[[f"{m}_revision_target" for m in names]].iloc[s].to_numpy(float)
            if not np.isfinite(actions).all():
                continue
            for h in (1, 5):
                if s + h + 1 >= len(f):
                    continue
                window = slice(s + 2, s + 2 + h)
                yy = ys[window]
                xx = xs[window]
                hold = np.mean((yy - local * xx) ** 2)
                losses = ((yy[:, None] - xx[:, None] * actions) ** 2).mean(axis=0)
                for m, loss, target in zip(names, losses, actions, strict=True):
                    revised.append(
                        dict(
                            **keys,
                            method=m,
                            elapsed=elapsed,
                            horizon=h,
                            mse=loss,
                            hold_mse=hold,
                            gain_vs_hold=hold - loss,
                            turnover=abs(target - local),
                        )
                    )
    day = pd.DataFrame(dynamic)
    event = pd.DataFrame(revised)
    if day.empty or event.empty:
        raise ValueError("No scored paired simulation families")
    # An O/V/B gain relative to holding can simply undo baseline hedge error.
    # Subtract the same method's N sibling gain to isolate incremental mechanism effects.
    keys = ["family_id", "stock_id", "method"]
    normal = day.loc[
        day.mechanism.eq("N") & day.variant.eq("ordinary"), keys + ["gain_vs_hold"]
    ]
    normal = normal.rename(columns={"gain_vs_hold": "n_gain"})
    day = day.merge(normal, on=keys, how="left", validate="many_to_one")
    if day.n_gain.isna().any():
        raise ValueError(
            "Every stress and ordinary sibling must have its matched ordinary N"
        )
    day["incremental_gain_vs_N"] = day.gain_vs_hold - day.n_gain

    primary = primary or ("primary_mixture" if "primary_mixture" in names else names[0])
    treatment_keys = ["family_id", "stock_id", "mechanism", "variant"]
    reference = day.loc[
        day.method.eq(primary), [*treatment_keys, "mse", "turnover"]
    ].rename(columns={"mse": "primary_mse", "turnover": "primary_turnover"})
    day = day.merge(reference, on=treatment_keys, validate="many_to_one")
    day["mse_minus_primary"] = day.mse - day.primary_mse
    day["turnover_minus_primary"] = day.turnover - day.primary_turnover

    def summary(frame, by, measures):
        out = []
        for tier, g in [
            ("all", frame),
            *frame.groupby("energy", observed=True, sort=True),
        ]:
            for ident, h in g.groupby(by, observed=True, sort=False):
                row = dict(
                    zip(by, ident, strict=True),
                    energy=tier,
                    families=h.family_id.nunique(),
                    stocks=h.stock_id.nunique(),
                )
                cilo = _stock_cluster(h, measures, seed, draws)
                for c, (lo, hi) in zip(measures, cilo, strict=True):
                    row.update({c: h[c].mean(), c + "_lo95": lo, c + "_hi95": hi})
                out.append(row)
        return pd.DataFrame(out)

    # Point estimates and family counts on the common-start horizon grid; CI
    # on the gain against hold comes from resampling the paired stock anchors.
    sim_event = summary(
        event,
        ["variant", "mechanism", "method", "elapsed", "horizon"],
        ["gain_vs_hold"],
    )
    more = (
        event.groupby(
            ["variant", "mechanism", "method", "elapsed", "horizon"], observed=True
        )[["mse", "hold_mse", "turnover"]]
        .mean()
        .reset_index()
        .assign(energy="all")
    )
    grid = ["variant", "mechanism", "method", "elapsed", "horizon", "energy"]
    per = (
        event.groupby(grid, observed=True)[["mse", "hold_mse", "turnover"]]
        .mean()
        .reset_index()
    )
    sim_event = sim_event.merge(pd.concat([more, per]), on=grid, validate="one_to_one")
    return dict(
        sim_dynamic=summary(
            day,
            ["variant", "mechanism", "method"],
            [
                "mse",
                "hold_mse",
                "gain_vs_hold",
                "incremental_gain_vs_N",
                "mse_minus_primary",
                "turnover_minus_primary",
                "turnover",
                "beta_mse",
                "systematic_gain",
            ],
        ),
        sim_event=sim_event,
        sim_family_evidence=day,
    )

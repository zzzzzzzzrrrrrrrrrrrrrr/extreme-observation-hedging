"""Development-only evaluation on complete market calendars.

Arrays use (session, account). Independent hard-band and partial-adjustment
accounts reproduce the project's idealized fixed-coefficient return accounting.
A partial adjustment is a development comparator motivated by Gârleanu and
Pedersen (2013), not their optimal policy. Fee scenarios price hedge turnover
only. Stock rebalancing, bid/ask execution, financing and borrow are unobserved.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd


LIMITS = (-1.0, 2.0)


@dataclass
class Account:
    gross: np.ndarray
    unhedged: np.ndarray
    turnover: np.ndarray
    distance: np.ndarray
    opening: np.ndarray
    stock_open: np.ndarray


def _replay(
    y,
    x,
    stock_trade,
    hedge_trade,
    terminal,
    forecast,
    *,
    band=0.0,
    fraction=1.0,
    initial=1.0,
):
    """Same close sequencing as replay_returns; evaluate entire issuer panel at once."""
    n, stocks = y.shape
    init = np.zeros(stocks, bool)
    exited = np.zeros(stocks, bool)
    stock = np.zeros(stocks, bool)
    hedge = np.zeros(stocks)
    gross = np.full_like(y, np.nan, dtype=float)
    unhedged = gross.copy()
    opening = np.zeros_like(gross)
    stock_open = np.zeros_like(y, bool)
    distance = gross.copy()
    turnover = np.zeros_like(gross)
    for i in range(n):
        stock_open[i], opening[i] = stock, hedge
        yy = np.where(stock, y[i], 0.0)
        xx = np.where(hedge != 0, x[i], 0.0)
        observed = (stock | (hedge != 0)) & np.isfinite(yy) & np.isfinite(xx)
        gross[i] = np.where(observed, yy - hedge * xx, np.nan)
        unhedged[i] = np.where(observed, yy, np.nan)
        exited |= terminal[i]
        can = stock_trade[i] & hedge_trade[i] & ~exited
        close = exited | (can & (i == n - 1))
        hedge = np.where(close & hedge_trade[i], 0.0, hedge)
        stock = np.where(close, False, stock)
        live = can & (i != n - 1)
        enter = live & ~init
        if i:
            target = np.clip(forecast[i - 1], *LIMITS)
            regular = live & init & np.isfinite(target)
            gap = np.abs(target - hedge)
            distance[i] = np.where(regular, gap, np.nan)
            trade = regular & (gap > band) & ~np.isclose(gap, band, rtol=1e-14, atol=0)
            hedge = np.where(trade, hedge + fraction * (target - hedge), hedge)
        hedge = np.where(enter, np.clip(initial, *LIMITS), hedge)
        stock |= enter
        init |= enter
        turnover[i] = np.abs(hedge - opening[i])
    return Account(gross, unhedged, turnover, distance, opening, stock_open)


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


def _events(flags):
    """Cooldown uses market-session distance, including unavailable stock returns."""
    rows = []
    for j in range(flags.shape[1]):
        next_date = 0
        for pos in np.flatnonzero(flags[:, j]):
            if pos >= next_date:
                rows.append((pos, j))
                next_date = pos + 7
    i, j = np.asarray(rows, dtype=int).reshape(-1, 2).T
    return i, j


def _event_data(p, methods, energy_cut):
    y, x = p.field("stock_excess"), p.field("market_excess")
    can = p.field("stock_can_trade", True) & p.field("market_can_trade", True)
    ok = (
        np.isfinite(x) & np.isfinite(y) & can & p.field("paired_return_available", True)
    )
    ok &= ~p.field("is_terminal", True)
    raw_old = p.field("beta_before")
    flags = p.field("is_extreme", True)
    i, j = _events(flags)
    old = np.clip(raw_old[i, j], *LIMITS)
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
    signals = np.column_stack(
        [
            p.field(m + "_h2")[i, j] - p.field(m + "_h3")[np.maximum(0, i - 1), j]
            for m in methods
        ]
    )
    signals[i == 0] = np.nan
    targets = np.clip(old[:, None] + signals, *LIMITS)
    for h in (1, 5):
        indices = i[:, None] + np.arange(2, 2 + h)
        beyond = indices[:, -1] >= len(p.dates)
        safe = np.minimum(indices, len(p.dates) - 1)
        exec_ok = can[np.minimum(i + 1, len(p.dates) - 1), j]
        window = np.all(ok[safe, j[:, None]], axis=1)
        eligible = ~beyond & exec_ok & window & np.isfinite(old)
        common = eligible & np.isfinite(targets).all(axis=1)
        reasons = np.select(
            [
                beyond,
                ~exec_ok,
                ~window,
                ~np.isfinite(old),
                ~np.isfinite(targets).all(axis=1),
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


def _block_ci(counts, series):
    arr = np.asarray(series, float)
    num = counts @ np.nan_to_num(arr)
    den = counts @ np.isfinite(arr).astype(float)
    z = np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)
    return (
        np.nanquantile(z, [0.025, 0.975]) if np.isfinite(z).any() else (np.nan, np.nan)
    )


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
            lo, hi = (
                np.nanquantile(boot, [0.025, 0.975])
                if np.isfinite(boot).any()
                else (np.nan, np.nan)
            )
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
    daily = {}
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
        daily[(stratum, group)] = gross_mse
    return results, daily


def _turnover(account):
    active = account.stock_open | (account.opening != 0) | (account.turnover != 0)
    daily = _mean(account.turnover, active, axis=1)
    return np.nanmean(daily) if np.isfinite(daily).any() else np.nan


def apply_matched_slow(panel, selection):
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
    return panel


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
    dates = pd.DatetimeIndex(p.dates)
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
    daily = {}
    bands = []

    def run(method, forecasts, band=0.0, fraction=1.0):
        account = _replay(
            y, x, can, market_can, terminal, forecasts, band=band, fraction=fraction
        )
        stats, series = _account_summary(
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
        daily[method] = series
        return account

    availability = []
    for m in methods:
        forecasts = p.field(m + "_h2")
        account = run(m, forecasts)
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
            run(f"{primary}/band={delta:.8g}", p.field(primary + "_h2"), band=delta)
    if partial_fraction is not None:
        if not 0 < partial_fraction < 1:
            raise ValueError("A partial fraction must lie inside (0,1)")
        run(
            f"{primary}/partial={partial_fraction:g}",
            p.field(primary + "_h2"),
            fraction=partial_fraction,
        )
    tab = pd.DataFrame(all_rows)
    turns = tab.loc[tab.stratum.eq("all")].set_index("method").turnover_per_active_day
    cand = _match_speed(
        p,
        slow_methods,
        turns,
        turns[primary],
        lambda f: _replay(y, x, can, market_can, terminal, f),
    )
    if not cand.empty:
        apply_matched_slow(p.data, cand)
        run("turnover_matched_ew", p.field("turnover_matched_ew_h2"))
        methods = (*methods, "turnover_matched_ew")
        tab = pd.DataFrame(all_rows)
    contrast = []
    for m, groups in daily.items():
        for group, loss in groups.items():
            difference = loss - daily[primary][group]
            lo, hi = _block_ci(counts, difference)
            contrast.append(
                dict(
                    method=m,
                    reference=primary,
                    stratum=group[0],
                    group=group[1],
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
    return np.nanquantile(simulations, [0.025, 0.975], axis=0).T


def evaluate_simulation(
    panel, methods, *, energy_cut, draws=1999, seed=529405, primary=None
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
        ages = f.index.to_numpy(dtype=int)
        if -1 not in ages or 0 not in ages or (np.diff(ages) != 1).any():
            raise ValueError(
                "Paired evaluation needs a contiguous path including pre-onset and onset"
            )
        h0 = np.clip(f.loc[0, "beta_before"], *LIMITS)
        onset_energy = f.loc[0, "market_energy_5"]
        if not np.isfinite([h0, onset_energy]).all():
            raise ValueError(
                "Paired family lacks its common pre-onset hedge or onset energy"
            )
        keys = dict(
            zip(["family_id", "stock_id", "variant", "mechanism"], ident, strict=True)
        )
        keys["energy"] = "high" if onset_energy > energy_cut else "low"
        holding = np.full(len(names), h0)
        ys = f.stock_excess.to_numpy(float)
        xs = f.market_excess.to_numpy(float)
        betas = f.true_beta.to_numpy(float)
        h2 = f[[m + "_h2" for m in names]].to_numpy(float)
        h3 = f[[m + "_h3" for m in names]].to_numpy(float)
        index0 = f.index.get_loc(0)
        horizon = min(20, int(ages[-1]) - 1)
        if horizon < 1:
            continue
        # Daily strategy starts from h0 and first acts on the onset forecast.
        entries = []
        turns = []
        b_errors = []
        structural = []
        for elapsed in range(horizon):
            signal = index0 + elapsed
            outcome = signal + 2
            next_h = np.where(
                np.isfinite(h2[signal]), np.clip(h2[signal], *LIMITS), holding
            )
            turns.append(np.abs(next_h - holding))
            holding = next_h
            yy, xx, beta = ys[outcome], xs[outcome], betas[outcome]
            entries.append((yy - holding * xx) ** 2)
            b_errors.append((beta - holding) ** 2)
            structural.append((beta - holding) ** 2 * xx**2)
        used = slice(index0 + 2, index0 + 2 + horizon)
        hold_loss = np.mean((ys[used] - h0 * xs[used]) ** 2)
        hold_struct = np.mean((betas[used] - h0) ** 2 * xs[used] ** 2)
        for m, mse, err, struct, turn in zip(
            names,
            np.mean(entries, axis=0),
            np.mean(b_errors, axis=0),
            np.mean(structural, axis=0),
            np.sum(turns, axis=0),
            strict=True,
        ):
            dynamic.append(
                dict(
                    **keys,
                    method=m,
                    days=horizon,
                    mse=mse,
                    hold_mse=hold_loss,
                    gain_vs_hold=hold_loss - mse,
                    turnover=turn,
                    beta_mse=err,
                    systematic_gain=hold_struct - struct,
                )
            )
        for elapsed in (0, 1, 3, 5, 10, 20):
            s = index0 + elapsed
            if s >= len(f):
                continue
            local = np.clip(f.beta_before.iloc[s], *LIMITS)
            actions = np.clip(local + (h2[s] - h3[s - 1]), *LIMITS)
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

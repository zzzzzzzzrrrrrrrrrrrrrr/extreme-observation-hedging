"""Matched risk and independently reconciled cash results for sequential replays."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .coverage import DAY_KEY, _keys, _numbers, _paired, _scope_frame, reconcile

__all__ = [
    "aggregate_account_risk",
    "evaluate_replays",
    "hedge_effectiveness",
    "ReplayEvaluation",
]

_RISK = ["gross_excess_return", "unhedged_excess_return"]
_CASH = ["turnover", "transaction_cost", "financing", "gross_pnl", "net_pnl"]
_ECONOMIC_PROTOCOL = (
    "initial_cash",
    "initial_ratio",
    "limit_low",
    "limit_high",
    "stock_cost_bps",
    "hedge_cost_bps",
    "exit_hedge",
    "claim_rf",
)
_LOSSES = ["gross_mse", "unhedged_mse", "loss_difference"]


@dataclass(frozen=True)
class ReplayEvaluation:
    coverage: pd.DataFrame
    paired: pd.DataFrame
    daily: pd.DataFrame
    summary: pd.DataFrame
    stocks: pd.DataFrame
    groups: pd.DataFrame


def hedge_effectiveness(gross_mse: pd.Series, unhedged_mse: pd.Series) -> pd.Series:
    """Fractional loss reduction from paired, aggregated MSEs with positive baseline."""
    return 1 - gross_mse.div(unhedged_mse.where(unhedged_mse > 0))


def aggregate_account_risk(
    stock_daily: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pool single-stock replay daily tables on common stock-days, then average dates."""
    _keys(stock_daily, ["series_id", "method", "session"], "Single-stock replay rows")
    count = stock_daily.paired_stocks
    if not count.isin([0, 1]).all():
        raise ValueError("A single-stock replay contributes zero or one paired stock")
    support = stock_daily.groupby(
        ["series_id", "session"], sort=False, observed=True
    ).paired_stocks.agg(["size", "min", "max"])
    if (
        not support["size"].eq(stock_daily.method.nunique()).all()
        or not support["min"].eq(support["max"]).all()
    ):
        raise ValueError("Every method must cover the same paired stock-days")
    stock_daily = _numbers(stock_daily.copy(deep=False), _LOSSES, allow_missing=True)
    paired = count.eq(1)
    if any(not stock_daily[col].notna().eq(paired).all() for col in _LOSSES):
        raise ValueError("Stock losses must be present exactly on paired stock-days")
    if (stock_daily.gross_mse.lt(0) | stock_daily.unhedged_mse.lt(0)).any():
        raise ValueError("Single-stock squared losses must be nonnegative")
    stock_daily["loss_difference"] = stock_daily.gross_mse - stock_daily.unhedged_mse
    totals = stock_daily.groupby(["method", "session"], observed=True)[
        [*_LOSSES, "paired_stocks"]
    ].sum(min_count=1)
    daily = totals[_LOSSES].div(
        totals.paired_stocks.where(totals.paired_stocks.gt(0)), axis=0
    )
    daily["paired_stocks"] = totals.paired_stocks
    return daily.reset_index(), _daily_risk_summary(daily)


def _risk_tables(paired, methods, sessions):
    work = paired[["session", "method", "stock_weight", *_LOSSES]].copy()
    maximum = work.groupby(["method", "session"], sort=False).stock_weight.transform(
        "max"
    )
    work["stock_weight"] = work.stock_weight / maximum
    work[_LOSSES] = work[_LOSSES].mul(work.stock_weight, axis=0)
    by_date = work.groupby(["method", "session"], sort=False, observed=True)
    daily = by_date[_LOSSES].sum().div(by_date.stock_weight.sum(), axis=0)
    daily["paired_stocks"] = by_date.size()
    grid = pd.MultiIndex.from_product([methods, sessions], names=["method", "session"])
    daily = daily.reindex(grid)
    daily["paired_stocks"] = daily.paired_stocks.fillna(0).astype(int)
    return daily.reset_index(), _daily_risk_summary(daily)


def _daily_risk_summary(daily):
    by_method = daily.groupby(level="method", sort=False, observed=True)
    summary = by_method[_LOSSES].mean()
    summary["paired_dates"] = by_method.gross_mse.count()
    summary["paired_stock_sessions"] = by_method.paired_stocks.sum()
    summary["hedge_effectiveness"] = hedge_effectiveness(
        summary.gross_mse, summary.unhedged_mse
    )
    return summary


def _cash_totals(rows):
    totals = {}
    for metric in _CASH:
        series = rows[metric]
        # Entry, liquidation and no-exposure sessions can have known cash flows.
        # A full-account total is unknown if even one scheduled cash flow is unknown.
        totals[metric] = series.sum(skipna=False)
        totals[f"{metric}_known_sessions"] = int(series.count())
    if {"beginning_equity", "equity"} <= set(rows):
        # In a self-financing book a span can have known endpoint change even
        # though a missing intervening valuation prevents daily attribution.
        ordered = rows.sort_values("session", kind="stable")
        start = (
            ordered.drop_duplicates("series_id").set_index("series_id").beginning_equity
        )
        end = (
            ordered.drop_duplicates("series_id", keep="last")
            .set_index("series_id")
            .equity
        )
        change = end - start
        totals["endpoint_equity_change"] = change.sum(skipna=False)
        totals["accounts_with_known_endpoint_change"] = int(change.count())
    original_capital = rows.drop_duplicates("series_id").notional.sum()
    totals["transaction_cost_bps"] = (
        10000 * totals["transaction_cost"] / original_capital
    )
    return totals


def _stock_stats(paired, expected, methods, tail_probability):
    keys = ["method", "series_id"]
    groups = paired.groupby(keys, sort=False, observed=True).gross_excess_return
    summary = groups.agg(["count", "mean", "var"]).rename(
        columns={
            "count": "paired_sessions",
            "mean": "mean_return",
            "var": "return_variance",
        }
    )
    losses = paired.assign(loss=-paired.gross_excess_return)
    tail = losses.groupby(keys, sort=False, observed=True).loss.quantile(
        1 - tail_probability
    )
    marked = losses.join(tail.rename("tail_cutoff"), on=keys)
    worst = (
        marked.loc[marked.loss.ge(marked.tail_cutoff)]
        .groupby(keys, sort=False, observed=True)
        .loss.mean()
    )
    summary["loss_quantile"] = tail
    summary["mean_tail_loss"] = worst
    index = pd.MultiIndex.from_product(
        [methods, expected.series_id.unique()], names=keys
    )
    summary = summary.reindex(index)
    summary["paired_sessions"] = summary.paired_sessions.fillna(0).astype(int)
    return summary.reset_index()


def evaluate_replays(
    expected,
    results,
    *,
    allowed_exclusions,
    tail_probability,
    stock_weights=None,
    stock_groups=None,
):
    """Evaluate all declared methods on the independent stock/session grid.

    For risk, average squared beginning-exposure returns over joint stock support
    within each date, then give equal weight to dates with at least one pair.
    Keep every date and coverage reason. The control uses each account's actual
    beginning stock exposure. Cash figures sum dollars over the entire schedule
    and report their own coverage. Cumulative cost bps use original stock
    notionals once per account. An idealized replay reports only its separately
    named hedge turnover proxy. When ledger marks are supplied, endpoint equity
    change measures each self-financing account over its entire supplied span.
    It may remain known when intermediate daily attribution fails. Stock tail
    statistics use losses = -gross return. Paired accounts must share the
    declared funding, limits, cost and exit assumptions at each stock/date key.
    Method-specific bands and targets may differ.
    """
    if isinstance(tail_probability, bool) or not 0 < tail_probability < 1:
        raise ValueError("Declare a tail probability strictly between zero and one")
    if expected.empty:
        raise ValueError("Declare a nonempty replay observation grid")
    coverage = reconcile(
        expected, results, keys=DAY_KEY, allowed_exclusions=allowed_exclusions
    )
    common = _paired(coverage, DAY_KEY)
    ids = pd.Index(expected.series_id.unique())
    if stock_weights is None:
        weights = pd.Series(1.0, index=ids)
    else:
        weights = pd.Series(stock_weights, dtype=float)
        if (
            not weights.index.is_unique
            or set(weights.index) != set(ids)
            or not np.isfinite(weights).all()
            or (weights <= 0).any()
        ):
            raise ValueError(
                "A prespecified positive weight is required for each stock"
            )
    capabilities = set()
    for frame in results.values():
        if "capability" not in frame:
            raise ValueError(
                "Declare share_and_cash or idealized_returns on each replay"
            )
        capabilities.update(frame.capability.unique())
    if len(capabilities) != 1 or not capabilities <= {
        "share_and_cash",
        "idealized_returns",
    }:
        raise ValueError("Compare replays from one common accounting capability")
    capability = capabilities.pop()
    amounts = _CASH if capability == "share_and_cash" else ["hedge_turnover_proxy"]
    protocol = list(_ECONOMIC_PROTOCOL)
    identities = ("source_id", "market_source_id", "clock_id", "hedge_id")
    accounts = []
    for name, original in results.items():
        frame = _scope_frame(original).copy()
        for field in (*protocol, *identities):
            if field not in frame or frame[field].isna().any():
                raise ValueError(f"Every paired replay needs a declared {field}")
        for field in identities[:3]:
            if (
                not frame[field]
                .map(lambda v: isinstance(v, str) and bool(v.strip()))
                .all()
            ):
                raise ValueError(f"Every paired replay needs a nonempty {field}")
        if protocol:
            changing = (
                frame.groupby("series_id", sort=False)[protocol].nunique().gt(1).any()
            )
            if changing.any():
                raise ValueError(f"An account changed its frozen {changing.idxmax()}")
        for col in ("method_id", "hedge_id", "band"):
            if col in frame and frame[col].nunique(dropna=False) != 1:
                raise ValueError(f"One named replay must use one {col}")
        for col in ("strategy_id", "source_id", "market_source_id", "clock_id"):
            if col in frame and (
                frame[col].isna().any()
                or (frame.groupby("series_id")[col].nunique(dropna=False) != 1).any()
            ):
                raise ValueError(f"A single stock account cannot change its {col}")

        if (
            "risk_status" in frame
            and not frame.status.eq(frame.risk_status).fillna(False).all()
        ):
            raise ValueError(
                "Use the risk availability status when reconciling replay results"
            )
        frame = _numbers(frame, [*_RISK, *amounts, "notional"], allow_missing=True)
        if (
            frame.notional.isna().any()
            or (frame.notional <= 0).any()
            or (frame.groupby("series_id").notional.nunique() != 1).any()
        ):
            raise ValueError(
                "Replay cash results require a fixed positive stock notional for each account"
            )
        if (
            (
                frame[
                    [
                        c
                        for c in (
                            "transaction_cost",
                            "turnover",
                            "hedge_turnover_proxy",
                        )
                        if c in amounts
                    ]
                ]
                < 0
            )
            .any()
            .any()
        ):
            raise ValueError(
                "Absolute turnover and transaction costs must be nonnegative"
            )
        available = frame.status.eq("available")
        if frame.loc[available, _RISK].isna().any().any():
            raise ValueError(
                "An available risk record needs both actual-exposure returns"
            )
        endpoint_fields = {"beginning_equity", "equity"}.intersection(frame)
        if endpoint_fields:
            if endpoint_fields != {"beginning_equity", "equity"}:
                raise ValueError("Supply both ledger equity endpoints")
            frame = _numbers(frame, sorted(endpoint_fields), allow_missing=True)
        accounts.append(
            frame.assign(method=name, stock_weight=frame.series_id.map(weights))
        )
    accounts = pd.concat(accounts, ignore_index=True)
    matching = [
        field
        for field in (
            "notional",
            *protocol,
            "clock_id",
            "source_id",
            "market_source_id",
            "hedge_id",
            "capability",
        )
        if field in accounts
    ]
    disagreements = (
        accounts.groupby(DAY_KEY, sort=False)[matching]
        .nunique(dropna=False)
        .gt(1)
        .any()
    )
    if disagreements.any():
        raise ValueError(
            f"Paired account deliveries disagree on {disagreements.idxmax()}"
        )
    paired = accounts.merge(common, on=DAY_KEY, validate="many_to_one")
    paired["gross_mse"] = paired.gross_excess_return.pow(2)
    paired["unhedged_mse"] = paired.unhedged_excess_return.pow(2)
    paired["loss_difference"] = paired.gross_mse - paired.unhedged_mse
    sessions = expected.session.drop_duplicates().sort_values()
    daily, summary = _risk_tables(paired, results, sessions)
    by_method = accounts.groupby("method", sort=False)
    if capability == "share_and_cash":
        economic = pd.DataFrame.from_dict(
            {name: _cash_totals(rows) for name, rows in by_method}, orient="index"
        )
    else:
        economic = by_method.hedge_turnover_proxy.agg(
            hedge_turnover_proxy=lambda values: values.sum(skipna=False),
            hedge_turnover_proxy_known_sessions="count",
        )
    summary = summary.join(economic).assign(capability=capability)
    stocks = _stock_stats(paired, expected, results, tail_probability)
    groups = []
    if stock_groups is not None:
        if (
            not isinstance(stock_groups, pd.DataFrame)
            or not stock_groups.index.is_unique
            or set(stock_groups.index) != set(ids)
            or not stock_groups.columns.is_unique
            or stock_groups.isna().any().any()
        ):
            raise ValueError(
                "Supply frozen group columns indexed by every stock and label unknown membership explicitly"
            )
        for dimension, labels in stock_groups.items():
            for group, members in labels.groupby(labels, sort=False, observed=True):
                subgroup = paired.loc[paired.series_id.isin(members.index)]
                _, stats = _risk_tables(subgroup, results, sessions)
                groups.append(
                    stats.assign(
                        group_variable=dimension,
                        group=group,
                        cohort_stocks=len(members),
                    ).reset_index()
                )
    return ReplayEvaluation(
        coverage,
        paired,
        daily,
        summary.reset_index(),
        stocks,
        pd.concat(groups, ignore_index=True) if groups else pd.DataFrame(),
    )

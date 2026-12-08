"""Paired development comparisons of two directional agreement rules on frozen paths."""

from pathlib import Path

import numpy as np
import pandas as pd

import step8_hedge_evaluation as v1
import step8_v2_evaluation as v2


CANDIDATES = ("v3_confirm", "v3_null")
CONTROLS = ("v2_b_overlay", "bswa", "primary_direct_ridge")
METHODS = (*CANDIDATES, *CONTROLS)
PAIRS = [(m, c) for m in CANDIDATES for c in CONTROLS] + [("v2_b_overlay", "bswa")]
FEES = (1, 5, 10)


def _events(real, cut, counts):
    # Apply historical common support after declustering. Never mask the flags
    # before declustering or alter the instructions in the sequential account.
    panel = v1.Panel(real, "session", ["series_id"])
    raw, coverage = v1._event_data(panel, METHODS, cut, require_parent_support=True)
    summary = v1._event_summaries(raw, panel.dates, counts)
    if raw.empty:
        return summary, coverage, pd.DataFrame()
    keys = ["series_id", "signal_session", "horizon"]
    losses = raw.pivot(index=keys, columns="method", values="mse")
    pieces = []
    for method, reference in PAIRS:
        pair = raw.loc[raw.method.eq(method)].join(
            losses[reference].rename("reference"), on=keys, validate="one_to_one"
        )
        pair = pair.assign(hold_mse=pair.reference, delta_mse=pair.mse - pair.reference)
        result = v1._event_summaries(pair, panel.dates, counts).rename(
            columns={"hold_mse": "reference_mse", "delta_mse": "paired_mean_delta_mse"}
        )
        pieces.append(result.assign(reference=reference))
    return summary, coverage, pd.concat(pieces, ignore_index=True)


def _dynamic(families):
    keys = ["family_id", "stock_id", "variant", "mechanism", "energy"]
    metrics = ["mse", "incremental_gain_vs_N"]
    scores = families.pivot(index=keys, columns="method", values=metrics)
    result = []
    for method, reference in PAIRS:
        diffs = (
            scores.xs(method, level="method", axis=1)
            - scores.xs(reference, level="method", axis=1)
        ).reset_index()
        for by in [["variant", "mechanism"], ["variant", "mechanism", "energy"]]:
            for name, group in diffs.groupby(by, observed=True, sort=False):
                ids = dict(zip(by, name, strict=True))
                ids.setdefault("energy", "all")
                bounds = v1._stock_cluster(group, metrics, v2.SEED, v2.DRAWS)
                result.append(
                    dict(
                        **ids,
                        method=method,
                        reference=reference,
                        families=group.family_id.nunique(),
                        stocks=group.stock_id.nunique(),
                        paired_mean_delta_mse=group.mse.mean(),
                        lower95=bounds[0, 0],
                        upper95=bounds[0, 1],
                        paired_delta_incremental_gain_vs_N=group.incremental_gain_vs_N.mean(),
                        gain_vs_N_lower95=bounds[1, 0],
                        gain_vs_N_upper95=bounds[1, 1],
                    )
                )
    return pd.DataFrame(result)


def _daily_draws(counts, daily):
    ok = np.isfinite(daily)
    numerator = counts @ np.nan_to_num(daily)
    denominator = counts @ ok.astype(float)
    return np.divide(
        numerator, denominator, out=np.full(len(counts), np.nan), where=denominator > 0
    )


def _pooled_es_draws(loss, counts):
    """Exact empirical ES99 of pooled stock-days under date multiplicities, including ties."""
    date, col = np.nonzero(np.isfinite(loss))
    if not len(date):
        return np.full(len(counts), np.nan)
    values = loss[date, col]
    order = np.argsort(-values)
    values, date = values[order], date[order]
    neg = -values
    population = counts @ np.bincount(date, minlength=loss.shape[0])
    result = np.full(len(counts), np.nan)
    # Find the relevant order statistic in the tail. Expand if a bootstrap sample
    # puts too little weight there, and include all ties at the chosen threshold.
    initial = min(len(values), max(32, int(0.025 * len(values))))
    for i in np.flatnonzero(population > 0):
        n = int(population[i])
        rank = n - int(np.ceil(0.99 * (n - 1)))
        length = initial
        while True:
            weights = counts[i, date[:length]]
            cumulative = np.cumsum(weights)
            if cumulative[-1] >= rank or length == len(values):
                break
            length = min(2 * length, len(values))
        at = np.searchsorted(cumulative, rank)
        end = np.searchsorted(neg, neg[at], side="right")
        weights = counts[i, date[:end]]
        result[i] = np.sum(values[:end] * weights) / weights.sum()
    return result


def _real_differences(real, cut, counts, accounts):
    p = v1.Panel(real, "session", ["series_id"])
    strata = list(
        v1._strata(
            p.field("size_quintile"), v1._lag(p.field("market_energy_5"), 2), cut
        )
    )

    common = np.logical_and.reduce(
        [np.isfinite(accounts[name].gross) for name in METHODS]
    )
    full_counts = np.vstack([np.ones(len(p.dates)), counts])
    daily_loss, distributions = {}, {}
    for method in METHODS:
        account = accounts[method]
        daily_loss[method] = {
            (level, group): v1._mean(account.gross**2, mask & common, axis=1)
            for level, group, mask in strata
            if (mask & common).any()
        }
        active = account.stock_open | (account.opening != 0) | (account.turnover != 0)
        known_flat = ~account.stock_open & (account.opening == 0)
        known = active & (np.isfinite(account.gross) | known_flat)
        daily_pnl = v1._mean(np.where(known_flat, 0.0, account.gross), known, axis=1)
        charge = v1._mean(account.turnover, known, axis=1)
        daily = {
            "mse": daily_loss[method]["all", "all"],
            "turnover_per_active_day": v1._mean(account.turnover, active, axis=1),
            **{
                f"mean_net_excess_{fee}bp": daily_pnl - fee * 1e-4 * charge
                for fee in FEES
            },
        }
        distributions[method] = {
            k: _daily_draws(full_counts, v) for k, v in daily.items()
        }
        distributions[method]["loss_es99"] = _pooled_es_draws(
            np.where(common, -account.gross, np.nan), full_counts
        )
    rows, econ = [], []
    for method, reference in PAIRS:
        for level, group, mask in strata:
            key = (level, group)
            if key not in daily_loss[method]:
                continue
            left, right = daily_loss[method][key], daily_loss[reference][key]
            delta = left - right
            lo, hi = v1._block_ci(counts, delta)
            rows.append(
                dict(
                    method=method,
                    reference=reference,
                    stratum=level,
                    group=group,
                    stock_days=int((mask & common).sum()),
                    dates=int(np.isfinite(delta).sum()),
                    mse=np.nanmean(left),
                    reference_mse=np.nanmean(right),
                    paired_mean_delta_mse=np.nanmean(delta),
                    lower95=lo,
                    upper95=hi,
                )
            )
        for metric, left in distributions[method].items():
            right = distributions[reference][metric]
            delta = left - right
            lo, hi = v1._interval_limits(delta[1:])
            econ.append(
                dict(
                    method=method,
                    reference=reference,
                    stratum="all",
                    group="all",
                    metric=metric,
                    estimate=left[0],
                    reference_estimate=right[0],
                    paired_difference=delta[0],
                    lower95=lo,
                    upper95=hi,
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(econ)


def evaluate_v3(real_panel, sim_panel, output, energy_cut, *, plan=None):
    """Score the locked agreement candidates on existing real and simulated panels.

    Requires all five methods' H2/H3 levels plus v1_event_eligible on real
    observations and v1_beta_eligible on simulated observations. All contrasts
    report method minus reference. Output belongs in a distinct v3 directory.
    """
    accounts = {}
    real = v1.evaluate_real(
        real_panel,
        METHODS,
        primary="v3_confirm",
        energy_cut=energy_cut,
        slow_methods=(),
        band_quantiles=(),
        partial_fraction=None,
        fee_bps=FEES,
        block_length=v2.BLOCK,
        draws=v2.DRAWS,
        seed=v2.SEED,
        accounts=accounts,
    )
    counts = v1._block_counts(
        real_panel.session.nunique(), v2.BLOCK, v2.DRAWS, v2.SEED
    ).astype(float)
    events, coverage, event_diffs = _events(real_panel, energy_cut, counts)
    sequential, economic = _real_differences(real_panel, energy_cut, counts, accounts)
    sim = v1.evaluate_simulation(
        sim_panel,
        METHODS,
        primary="v3_confirm",
        plan=plan,
        energy_cut=energy_cut,
        draws=v2.DRAWS,
        seed=v2.SEED,
    )
    if "v1_beta_eligible" not in sim_panel:
        raise ValueError("V3 beta evaluation needs the original eligibility mask")
    beta, beta_diffs = v2._beta_tables(
        sim_panel, energy_cut, methods=METHODS, pairs=PAIRS
    )
    tables = {
        **{
            key: real[key]
            for key in (
                "real_sequential",
                "real_sequential_periods",
                "real_forecast_coverage",
                "real_coverage",
            )
        },
        "real_event_summary": events,
        "real_event_coverage": coverage,
        "real_event_contrasts": event_diffs,
        "real_contrasts": sequential,
        "real_economic_contrasts": economic,
        "sim_beta_mse": beta,
        "sim_beta_contrasts": beta_diffs,
        "sim_dynamic_contrasts": _dynamic(sim["sim_family_evidence"]),
        **sim,
    }
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(folder / f"{name}.csv", index=False)
    return tables

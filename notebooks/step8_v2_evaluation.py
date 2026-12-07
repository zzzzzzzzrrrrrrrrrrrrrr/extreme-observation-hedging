"""Score frozen Step 8 overlays on paired paths and unchanged development accounts."""

from pathlib import Path

import numpy as np
import pandas as pd

from hedging.strategy.step8_return_replay import replay_development_panel
import step8_hedge_evaluation as v1


OVERLAYS = ("v2_b_overlay", "v2_normal_overlay")
BENCHMARKS = ("bswa", "primary_direct_ridge", "primary_mixture", "turnover_matched_ew")
METHODS = (*OVERLAYS, *BENCHMARKS)
STATES = ("N", "O", "V", "B")
DRAWS = 1999
BLOCK = 20
SEED = 529405


def _event_tables(real, energy_cut, counts):
    # Inject an admission-only level into Experiment A's finite-forecast check.
    # Leave extreme flags intact: even an unavailable event must occupy its
    # seven-session cooldown. The earlier-close sentinel is always observed.
    event_only = real.assign(
        support_h2=real.v1_event_eligible.map({True: 0.0, False: np.nan}),
        support_h3=0.0,
    )
    panel = v1.Panel(event_only, "session", ["series_id"])
    events, coverage = v1._event_data(panel, (*METHODS, "support"), energy_cut)
    events = events.loc[events.method.ne("support")]
    summary = v1._event_summaries(events, panel.dates, counts)
    if events.empty:
        return summary, coverage, pd.DataFrame()
    keys = ["series_id", "signal_session", "horizon"]
    refs = events.loc[events.method.isin(BENCHMARKS)].pivot(
        index=keys, columns="method", values="mse"
    )
    scores = events.loc[events.method.isin(OVERLAYS)].join(
        refs, on=keys, validate="many_to_one"
    )
    contrasts = []
    for name in BENCHMARKS:
        paired = scores.assign(
            hold_mse=scores[name], delta_mse=scores.mse - scores[name]
        )
        result = v1._event_summaries(paired, panel.dates, counts).rename(
            columns={"hold_mse": "reference_mse", "delta_mse": "paired_mean_delta_mse"}
        )
        contrasts.append(result.assign(reference=name))
    return summary, coverage, pd.concat(contrasts, ignore_index=True)


def _sequential_contrasts(real, energy_cut, counts):
    """Paired method minus comparator on identical stock-dates after full replay."""
    p = v1.Panel(real, "session", ["series_id"])
    y = np.where(
        p.field("paired_return_available", True), p.field("stock_excess"), np.nan
    )
    static = [
        y,
        p.field("market_excess"),
        p.field("stock_can_trade", True),
        p.field("market_can_trade", True),
        p.field("is_terminal", True),
    ]
    # Forecast NAs retain each account's prior holding. Only valuation support is
    # intersected, after execution, so missing instructions never liquidate trades.
    loss = {
        name: replay_development_panel(*static, p.field(name + "_h2")).gross ** 2
        for name in METHODS
    }
    common = np.logical_and.reduce([np.isfinite(s) for s in loss.values()])
    strata = v1._strata(
        p.field("size_quintile"), v1._lag(p.field("market_energy_5"), 2), energy_cut
    )
    rows = []
    for stratum, group, mask in strata:
        used = mask & common
        if not used.any():
            continue
        daily = {name: v1._mean(a, used, axis=1) for name, a in loss.items()}
        for overlay in OVERLAYS:
            for benchmark in BENCHMARKS:
                diff = daily[overlay] - daily[benchmark]
                lo, hi = v1._block_ci(counts, diff)
                rows.append(
                    dict(
                        method=overlay,
                        reference=benchmark,
                        stratum=stratum,
                        group=group,
                        stock_days=int(used.sum()),
                        dates=int(used.any(axis=1).sum()),
                        mse=np.nanmean(daily[overlay]),
                        reference_mse=np.nanmean(daily[benchmark]),
                        paired_mean_delta_mse=np.nanmean(diff),
                        lower95=lo,
                        upper95=hi,
                    )
                )
    return pd.DataFrame(rows)


def _stock_totals(frame, columns, stocks):
    """One row per stock and mechanism; missing subgroup support has zero weight."""
    layout = pd.MultiIndex.from_product(
        [stocks, STATES], names=["stock_id", "mechanism"]
    )
    sums = frame.groupby(["stock_id", "mechanism"], observed=True)[columns].sum()
    return (
        sums.reindex(layout, fill_value=0)
        .to_numpy()
        .reshape(len(stocks), len(STATES), len(columns))
    )


def _posterior_mean(sums, population, multiplicities):
    # Restore equal N/O/V/B prior in each stock-bootstrap population before
    # conditioning on an extreme, mechanism or energy stratum.
    total = np.einsum("ds,sm->dm", multiplicities, population)
    sub = np.einsum("ds,smv->dmv", multiplicities, sums)
    weights = np.divide(0.25, total, out=np.zeros_like(total), where=total > 0)
    mass_and_loss = np.einsum("dm,dmv->dv", weights, sub)
    denominator = mass_and_loss[:, 0, None]
    eligible = (denominator > 0) & (total > 0).all(axis=1)[:, None]
    return np.divide(
        mass_and_loss[:, 1:],
        denominator,
        out=np.full_like(mass_and_loss[:, 1:], np.nan),
        where=eligible,
    )


def _beta_tables(sim, energy_cut):
    """Unclipped forecast loss on common eligible ordinary supervised windows."""
    scope = sim.variant.eq("ordinary") & sim.supervised.fillna(False)
    if "v1_beta_eligible" in sim:
        scope &= sim.v1_beta_eligible.fillna(False)
    main = sim.loc[scope]
    estimates, contrasts = [], []
    for h in (2, 3):
        values = [f"{name}_h{h}" for name in METHODS]
        truth = f"true_beta_h{h}"
        eligible = (
            np.isfinite(main[[truth, *values]]).all(axis=1)
            & np.isfinite(main.base_weight)
            & main.base_weight.gt(0)
        )
        df = main.loc[
            eligible,
            [
                "stock_id",
                "family_id",
                "mechanism",
                "is_extreme",
                "market_energy_5",
                "base_weight",
            ],
        ].copy()
        if set(df.mechanism.unique()) != set(STATES):
            raise ValueError(f"Equal prior lacks four-state support for beta_h{h}")
        for name, col in zip(METHODS, values, strict=True):
            df[name] = (
                main.loc[eligible, "base_weight"]
                * (main.loc[eligible, col] - main.loc[eligible, truth]) ** 2
            )
        stock_ids = np.sort(df.stock_id.unique())
        population = _stock_totals(df, ["base_weight"], stock_ids)[:, :, 0]
        boot = v1._cluster_weights(len(stock_ids), DRAWS, SEED)
        multiplicities = np.vstack([np.ones(len(stock_ids)), boot])
        slices = [
            ("all", "all", df),
            ("extreme", "extreme", df.loc[df.is_extreme.fillna(False)]),
            ("market_energy", "high", df.loc[df.market_energy_5.gt(energy_cut)]),
            ("market_energy", "low", df.loc[df.market_energy_5.le(energy_cut)]),
            *(
                ("mechanism", kind, group)
                for kind, group in df.groupby("mechanism", observed=True)
            ),
        ]
        for subset, group, part in slices:
            if part.empty:
                continue
            all_loss = _posterior_mean(
                _stock_totals(part, ["base_weight", *METHODS], stock_ids),
                population,
                multiplicities,
            )
            meta = dict(
                horizon=h,
                subset=subset,
                group=group,
                stock_days=len(part),
                stocks=part.stock_id.nunique(),
                families=part.family_id.nunique(),
            )
            for i, name in enumerate(METHODS):
                lo, hi = np.nanquantile(all_loss[1:, i], [0.025, 0.975])
                estimates.append(
                    dict(
                        **meta,
                        method=name,
                        beta_mse=all_loss[0, i],
                        lower95=lo,
                        upper95=hi,
                    )
                )
            for i, name in enumerate(OVERLAYS):
                for j, benchmark in enumerate(BENCHMARKS, start=len(OVERLAYS)):
                    diff = all_loss[:, i] - all_loss[:, j]
                    lo, hi = np.nanquantile(diff[1:], [0.025, 0.975])
                    contrasts.append(
                        dict(
                            **meta,
                            method=name,
                            reference=benchmark,
                            beta_mse=all_loss[0, i],
                            reference_beta_mse=all_loss[0, j],
                            paired_mean_delta_beta_mse=diff[0],
                            lower95=lo,
                            upper95=hi,
                            valid_bootstrap_draws=int(np.isfinite(diff[1:]).sum()),
                        )
                    )
    return pd.DataFrame(estimates), pd.DataFrame(contrasts)


def _dynamic_contrasts(family_evidence):
    """Realized 20-session simulation hedge loss, paired within treatment/stock/family."""
    key = ["family_id", "stock_id", "mechanism", "variant"]
    piv = family_evidence.pivot(index=key, columns="method", values="mse")
    energy = family_evidence.drop_duplicates(key).set_index(key)["energy"]
    out = []
    for name in OVERLAYS:
        for ref in BENCHMARKS:
            effects = (
                (piv[name] - piv[ref])
                .rename("difference")
                .to_frame()
                .join(energy)
                .reset_index()
            )
            for grouping, group in [
                (("variant", "mechanism"), effects),
                (("variant", "mechanism", "energy"), effects),
            ]:
                for by, g in group.groupby(list(grouping), sort=False, observed=True):
                    ids = dict(zip(grouping, by, strict=True))
                    ids.setdefault("energy", "all")
                    lo, hi = v1._stock_cluster(g, ["difference"], SEED, DRAWS)[0]
                    out.append(
                        dict(
                            **ids,
                            method=name,
                            reference=ref,
                            families=g.family_id.nunique(),
                            stocks=g.stock_id.nunique(),
                            paired_mean_delta_mse=g.difference.mean(),
                            lower95=lo,
                            upper95=hi,
                        )
                    )
    return pd.DataFrame(out)


def evaluate_v2(real_panel, sim_panel, output, energy_cut):
    """Write directly comparable v2 diagnostics and return the generated tables.

    Real inputs carry v1_event_eligible at the event close (including the v1
    prior-close H3 check). The two overlays and four frozen competitors supply
    unclipped H2/H3 levels. Simulated rows additionally carry v1 truth and role
    fields, the common v1 beta eligibility, base_weight and supervised.
    """
    real = v1.evaluate_real(
        real_panel,
        METHODS,
        primary="v2_b_overlay",
        energy_cut=energy_cut,
        slow_methods=(),
        band_quantiles=(),
        partial_fraction=None,
        fee_bps=(1, 5, 10),
        draws=DRAWS,
        block_length=BLOCK,
        seed=SEED,
    )
    counts = v1._block_counts(real_panel.session.nunique(), BLOCK, DRAWS, SEED).astype(
        float
    )
    events, coverage, event_diffs = _event_tables(real_panel, energy_cut, counts)
    sequential_diffs = _sequential_contrasts(real_panel, energy_cut, counts)
    sim = v1.evaluate_simulation(
        sim_panel,
        METHODS,
        energy_cut=energy_cut,
        draws=DRAWS,
        seed=SEED,
        primary="v2_b_overlay",
    )
    beta, beta_diffs = _beta_tables(sim_panel, energy_cut)
    tables = {
        "real_sequential": real["real_sequential"],
        "real_sequential_periods": real["real_sequential_periods"],
        "real_forecast_coverage": real["real_forecast_coverage"],
        "real_coverage": real["real_coverage"],
        "real_event_summary": events,
        "real_event_coverage": coverage,
        "real_event_contrasts": event_diffs,
        "real_contrasts": sequential_diffs,
        "sim_beta_mse": beta,
        "sim_beta_contrasts": beta_diffs,
        "sim_dynamic_contrasts": _dynamic_contrasts(sim["sim_family_evidence"]),
        **sim,
    }
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    for table_name, frame in tables.items():
        frame.to_csv(folder / f"{table_name}.csv", index=False)
    return tables

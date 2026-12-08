"""Explicit orchestration for the empirical-body/fixed-tail experiment.

The current fixed generator is the matched control. This experimental helper
does not change public contracts, run on import, or promote a candidate method.
"""

from dataclasses import asdict
from datetime import date
from hashlib import sha256
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from hedging.domain import PairSelection, TradingCalendar
from hedging.real_data import load_study_observations
from hedging.reference.methods.ew import ReferenceSettings, estimate_reference
from hedging.samples import SamplePlan
from hedging.simulation import FamilyRequest
from hedging.simulation.methods.fixed_market import OnsetCollision, FixedMarketFamily
from hedging.simulation.methods.hybrid.empirical_body import (
    make_body_library,
    apply_body_background,
)

from fullstack_experiment import (
    FEATURE_COLUMNS,
    FEATURE_SPEC_ID,
    REFERENCE,
    approved_protocol,
    observable_features,
    write_json,
)


SPY = 84398
ENVIRONMENTS = ("A", "H")


def paired_body_families(
    law,
    library,
    market,
    request,
    *,
    base_beta,
    residual_scale,
    onset,
    previous_session,
    preceding_market=(),
    rf=0.0,
):
    """Explicit fixed-treatment paired experiment; no method owns its comparator."""
    original = FixedMarketFamily(
        law,
        market,
        base_beta,
        residual_scale,
        onset,
        previous_session,
        preceding_market=tuple(preceding_market),
        rf=rf,
    )(family_id=request.family_id, path_ids=dict(request.path_ids), seed=request.seed)
    return apply_body_background(
        original,
        law,
        library,
        market,
        request,
        residual_scale=residual_scale,
        preceding_market=preceding_market,
        rf=rf,
    )


def body_protocol():
    """Approved generator change with the already specified downstream settings."""
    spec = approved_protocol()
    spec.update(
        experiment_id="empirical-body-fixed-tail-20261208-v1",
        master_seed=2026120820,
    )
    spec["inference"]["seed"] = 2026120821
    spec["generator_comparison"] = {
        "A": "current FixedMarketFamily, unchanged output for identical requests",
        "H": "empirical ordinary innovations; frozen conditional JumpLaw and ScoreVol",
        "fit_interval": ["2006-01-01", "2009-12-31"],
        "body_support": "finite filtered q with abs(q)<=frozen stock cutoff",
        "body_weighting": "equal eligible stock-day, matching original pooled body fit",
        "stock_eligibility": "at least 200 finite pre-update training residuals and positive training SD",
        "normalization": "raw residual divided by stock training SD (ddof=1), then frozen pre-update ScoreVol scale",
        "sampling": "L=1 empirical inverse CDF of the paired original body uniform; independently generated stock paths",
        "smoothing": None,
        "variance_renormalization": False,
        "centering": "all branches subtract (1-p_t)*empirical_body_mean+p_t*conditional_tail_mean",
        "tail_flags": "original latent JumpLaw branch; not abs(centered innovation)>cutoff",
        "frozen": [
            "ScoreVol rule and coefficients",
            "JumpLaw clock/sign/GPD coefficients",
            "market state",
            "actual B/O/V intervention arrays",
            "return-floor mapping",
        ],
        "interventions": "copy actual A beta, additive shock/reversal and residual multiplier arrays to H",
        "rejections": "A onset collision rejects both environments; no replacement",
        "roles": "A/H siblings and every mechanism stay in one common role",
        "qualification": "N has no additional intervention; historical residuals do not have known latent mechanism labels",
    }
    spec["cross_evaluation"] = {
        "fits": ["A-trained", "H-trained"],
        "environments": ["A", "H", "real-2011"],
        "calibration": "each fit uses only its home probability and home alarm calibration; freeze for transfer",
        "comparison": "H-trained versus A-trained within each common evaluation environment",
        "transfer": "explicit public Signals.transfer_id; retain original training and evaluation provenance",
        "alarm_uncertainty": "paired home-calibration groups; independently resample paired evaluation groups",
        "acceptance": "detection alone is insufficient; assess N/O/V false alarms, delay, beta error, hedge loss and turnover with paired uncertainty",
        "background_screen": "check numerical/label consistency before fitting; report body and feedback changes without importing the preceding joint-background gate",
        "interpretation": "conditional adaptive development evidence, not a final holdout or a claim that the body is the established bottleneck",
    }
    return spec


def load_training_residuals(study_directory, market, verified, output):
    """Load and process only permitted 2006--2009 training observations."""
    study, output = Path(study_directory), Path(output)
    training_market = market.loc["2006-01-01":"2009-12-31"]
    dates = training_market.index
    if dates.empty or dates[0].year != 2006 or dates[-1].year != 2009:
        raise ValueError("Require a complete ordered 2006--2009 market calendar")
    preceding = pd.read_parquet(
        study / "daily",
        columns=["permno", "dlycaldt"],
        filters=[
            ("dlycaldt", ">=", date(2005, 12, 1)),
            ("dlycaldt", "<", date(2006, 1, 1)),
            ("permno", "=", SPY),
        ],
    )
    previous = pd.to_datetime(preceding.dlycaldt)
    if (
        previous.empty
        or previous.duplicated().any()
        or not previous.between("2005-12-01", "2005-12-31").all()
        or not preceding.permno.eq(SPY).all()
    ):
        raise ValueError("Invalid bounded predecessor metadata")
    calendar = TradingCalendar(dates, previous_session=previous.max())
    prepared = load_study_observations(study, calendar=calendar, rf_unit="decimal")
    history = prepared.history
    if len(history.series_ids) != 500 or history.market_id != SPY:
        raise ValueError("Keep the original fixed 500-stock cohort")
    facts = history.at_session_closes()
    x = (
        facts.drop_duplicates("session")
        .set_index("session")
        .market_excess.reindex(dates)
    )
    if not np.allclose(x, training_market, rtol=1e-12, atol=1e-12):
        raise ValueError("The bounded study market differs from frozen market inputs")
    settings = ReferenceSettings(**verified["manifest"]["reference"])
    selection = PairSelection(
        stock_terminal=False,
        stock_unknown=False,
        market_terminal=False,
        market_unknown=False,
    )
    reference = estimate_reference(
        history,
        settings,
        residual_selection=selection,
        update_selection=selection,
        start=dates[0],
        end=dates[-1],
    )
    frame = reference.rows[["series_id", "session", "residual"]]
    residuals = frame.pivot(
        index="session", columns="series_id", values="residual"
    ).reindex(dates)
    digest = sha256(b"empirical-body-training-observations/v1")
    digest.update(calendar.clock_id.encode())
    digest.update(
        pd.util.hash_pandas_object(facts, index=False).to_numpy(dtype="<u8").tobytes()
    )
    residuals.to_parquet(output / "training-residuals.parquet")
    audit = {
        "source_id": digest.hexdigest(),
        "reference": asdict(settings),
        "selection": asdict(selection),
        "stocks": len(history.series_ids),
        "first_session": str(dates[0]),
        "last_session": str(dates[-1]),
        "calendar_id": calendar.clock_id,
        "rows": len(facts),
        "finite_residuals": int(np.isfinite(residuals.to_numpy()).sum()),
        "read_scope": "2006--2009 observation rows; December 2005 predecessor dates and earlier terminal identity metadata only",
        "rf_unit": "decimal; existing study assumption",
    }
    write_json(output / "training-input-audit.json", audit)
    return residuals, training_market, audit


def prepare_body_library(residuals, training_market, law, output):
    """Estimate the one changed distribution; never refit the frozen law."""
    output = Path(output)
    library = make_body_library(residuals, training_market, law)
    with (output / "body-library.pkl").open("wb") as stream:
        pickle.dump(library, stream, protocol=pickle.HIGHEST_PROTOCOL)
    audit = {key: value for key, value in library.items() if key != "values"}
    write_json(output / "body-library-audit.json", audit)
    return library


def _cache_family(family, request, destination):
    selection = PairSelection(
        stock_terminal=True,
        stock_unknown=True,
        market_terminal=True,
        market_unknown=True,
    )
    clock = family.history.calendar
    reference = estimate_reference(
        family.history,
        REFERENCE,
        residual_selection=selection,
        update_selection=selection,
        start=clock.sessions[0],
        end=clock.sessions[-1],
    )
    features = observable_features(reference)
    artifact = family.feature_artifact(
        lambda history: features[["series_id", "session", *FEATURE_COLUMNS]].copy(),
        feature_spec_id=FEATURE_SPEC_ID,
    )
    item = {
        "family": family,
        "reference": reference,
        "features": features,
        "artifact": artifact,
        "request": request,
    }
    with (destination / (request["family_id"] + ".pkl")).open("wb") as stream:
        pickle.dump(item, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return item


def generate_matched_families(law, library, market, requests, output, protocol):
    """Generate both complete environments under a common frozen request plan."""
    output = Path(output)
    destinations = {env: output / env / "families" for env in ENVIRONMENTS}
    for destination in destinations.values():
        destination.mkdir(parents=True, exist_ok=False)
    latent_dir = output / "paired-latent"
    latent_dir.mkdir(exist_ok=False)
    requests.to_parquet(output / "requests.parquet", index=False)
    records = {env: [] for env in ENVIRONMENTS}
    manifests = {env: [] for env in ENVIRONMENTS}
    calendars, audits, background = {}, [], []
    warmup, signals, tail = (
        protocol["path"][key] for key in ("warmup", "signals", "target_tail")
    )
    length = warmup + signals + tail
    shared_roles = {}
    for number, row in enumerate(requests.to_dict("records")):
        start = row["market_start"]
        window = market.iloc[start : start + length]
        request = FamilyRequest(
            row["family_id"],
            row["seed"],
            dict(zip(("N", "O", "V", "B"), range(4), strict=True)),
        )
        try:
            pair = paired_body_families(
                law,
                library,
                window,
                request,
                base_beta=row["base_beta"],
                residual_scale=row["residual_scale"],
                onset=warmup,
                previous_session=market.index[start - 1],
                preceding_market=tuple(market.iloc[max(0, start - 20) : start]),
            )
        except OnsetCollision:
            for env in ENVIRONMENTS:
                records[env].append({**row, "status": "onset_collision"})
            continue
        family_a, family_h = pair["A"], pair["H"]
        if (
            family_a.innovation_group_id != family_h.innovation_group_id
            or family_a.family_id != family_h.family_id
        ):
            raise ValueError(
                "Matched environments must retain shared family/noise identities"
            )
        group = family_a.innovation_group_id
        if group in shared_roles and shared_roles[group] != row["role"]:
            raise ValueError("A shared innovation group crosses supervised roles")
        shared_roles[group] = row["role"]
        audits.append(
            {"family_id": row["family_id"], "role": row["role"], **pair["audit"]}
        )
        np.savez_compressed(latent_dir / f"{row['family_id']}.npz", **pair["latent"])
        for env in ENVIRONMENTS:
            family = pair[env]
            family.verify()
            clock = family.history.calendar
            if (
                len(clock.sessions) != length
                or clock.sessions[warmup] != row["first_signal"]
            ):
                raise ValueError("Generated dates differ from the planned request")
            item = _cache_family(family, row, destinations[env])
            manifests[env].append(family.path_manifest)
            calendars[clock.clock_id] = clock
            records[env].append(
                {
                    **row,
                    "status": "retained",
                    "generation_id": family.generation_id,
                    "innovation_group_id": group,
                }
            )
            # Descriptive N-path evidence only: no 22-day ACF20 claim or tuning gate.
            null_id = family.path_manifest.loc[
                family.path_manifest.mechanism.eq("N"), "series_id"
            ].item()
            feature = item["features"]
            selected = feature.series_id.eq(null_id) & feature.session.between(
                row["first_signal"], row["last_signal"]
            )
            values = feature.loc[selected, "standardized_residual"].to_numpy()
            background.append(
                {
                    "family_id": row["family_id"],
                    "role": row["role"],
                    "environment": env,
                    "finite_N_scores": int(np.isfinite(values).sum()),
                    "N_tail3_fraction": float(np.mean(np.abs(values) > 3))
                    if np.isfinite(values).all()
                    else np.nan,
                }
            )
        if (number + 1) % 50 == 0:
            print(
                f"Prepared {number + 1}/{len(requests)} matched A/H requests",
                flush=True,
            )
    receipts, plans = {}, {}
    for env in ENVIRONMENTS:
        directory = output / env
        receipts[env] = pd.DataFrame(records[env])
        receipts[env].to_parquet(directory / "family-receipts.parquet", index=False)
        requests.to_parquet(directory / "requests.parquet", index=False)
        if not manifests[env]:
            raise ValueError("No family was retained; preserve rejection records")
        manifest = pd.concat(manifests[env], ignore_index=True)
        manifest.to_parquet(directory / "path-manifest.parquet", index=False)
        kept = receipts[env].loc[receipts[env].status.eq("retained")]
        if set(kept.role) != set(protocol["roles"]):
            raise ValueError("Every role must retain families")
        plans[env] = SamplePlan(
            manifest,
            family_splits=dict(zip(kept.family_id, kept.role, strict=True)),
            calendars=calendars.values(),
        )
        with (directory / "sample-plan-construction.pkl").open("wb") as stream:
            pickle.dump(
                {
                    "manifest": manifest,
                    "family_splits": dict(plans[env].family_splits),
                    "calendars": list(calendars.values()),
                },
                stream,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        write_json(
            directory / "sample-plan.json",
            {
                "plan_id": plans[env].plan_id,
                "family_splits": dict(plans[env].family_splits),
                "role_purposes": {
                    key: value["purpose"] for key, value in protocol["roles"].items()
                },
            },
        )
        receipts[env].groupby(["role", "status"]).size().unstack(fill_value=0).to_csv(
            directory / "family-counts.csv"
        )
    if not receipts["A"][["family_id", "role", "status"]].equals(
        receipts["H"][["family_id", "role", "status"]]
    ):
        raise ValueError("Counterfactual family admission differs across environments")
    write_json(output / "paired-generation-audit.json", audits)
    pd.DataFrame(background).to_parquet(
        output / "N-path-diagnostics.parquet", index=False
    )
    write_json(
        output / "role-isolation.json",
        {
            "groups": len(shared_roles),
            "groups_per_role": pd.Series(shared_roles).value_counts().to_dict(),
            "same_roles_and_rejections": True,
            "shared_group_roles": shared_roles,
        },
    )
    return receipts, plans


def save_fit(fits, output):
    output = Path(output)
    write_json(output / "fit-audit.json", fits.audit)
    with (output / "fits.pkl").open("wb") as stream:
        pickle.dump(fits, stream, protocol=pickle.HIGHEST_PROTOCOL)


def artifact_summary(output):
    """Load small completed-result tables for the executable notebook report."""
    output = Path(output)
    tables = {}
    for domain in ("A", "H", "real"):
        directory = output / "comparison" / domain
        if directory.exists():
            for path in directory.glob("*.csv"):
                tables[f"{domain}/{path.stem}"] = pd.read_csv(path)
    return tables

"""Thin model and instruction calls for the current full-stack development study.

Importing this module does not fit models, read inputs, or write artifacts. The
notebook owns the dated sample plan, generation, output paths, and evaluation.
"""

from dataclasses import asdict, dataclass

import pandas as pd

from hedging.domain import MECHANISMS
from hedging.models.api import (
    ExpertLevels,
    Forecasts,
    Probabilities,
    ReferenceInputs,
    Signals,
)
from hedging.models.combination import combine_forecasts
from hedging.models.methods.calibration import fit_temperature
from hedging.models.methods.calibration.temperature import TemperatureCalibration
from hedging.models.methods.conditional_beta import fit_experts
from hedging.models.methods.conditional_beta.correction import FittedExperts
from hedging.models.methods.direct_beta import fit_direct
from hedging.models.methods.direct_beta.direct import FittedDirect
from hedging.models.methods.reference_forecast import (
    carry_forward_levels,
    reference_forecasts,
)
from hedging.models.methods.regressors.ridge import RidgeRegressor
from hedging.models.methods.state import fit_classifier
from hedging.models.methods.state.classifier import FittedClassifier
from hedging.models.methods.state.hgb import HGBClassifier
from hedging.models.prior_adjustment import adjust_prior
from hedging.reference.api import ReferenceResult
from hedging.strategy import hedge_instructions


PREDICTORS = (
    "beta_before",
    "beta_se_before",
    "standardized_residual",
    "market_excess",
    "market_volatility",
    "fast_minus_slow_beta",
    "bounded_market_residual_score",
    "local_residual_reversal",
    "residual_energy_switch",
)
MIXTURE_METHOD = "fullstack/state-mixture/v1"
DIRECT_METHOD = "fullstack/direct-ridge/v1"
EW_METHOD = "fullstack/ew63-carry-forward/v1"
TARGET_PRIOR_ID = "fullstack/equal-mechanism-prior/v1"


@dataclass(frozen=True)
class ModelSettings:
    """Explicit approved settings; new settings require a new experiment identity."""

    max_leaf_nodes: int = 7
    max_iter: int = 100
    learning_rate: float = 0.05
    min_samples_leaf: int = 40
    l2_regularization: float = 1.0
    random_state: int = 2026120731
    early_stopping: bool = False
    ridge_regularization: float = 0.1
    temperature_bounds: tuple[float, float] = (0.25, 4.0)

    def classifier(self):
        names = (
            "max_leaf_nodes",
            "max_iter",
            "learning_rate",
            "min_samples_leaf",
            "l2_regularization",
            "random_state",
            "early_stopping",
        )
        return HGBClassifier(**{name: getattr(self, name) for name in names})


@dataclass(frozen=True)
class FullstackFits:
    classifier: FittedClassifier
    calibrator: TemperatureCalibration
    experts: FittedExperts
    direct: FittedDirect
    audit: dict


@dataclass(frozen=True)
class FullstackPredictions:
    raw_probabilities: Probabilities
    calibrated_probabilities: Probabilities
    adjusted_probabilities: Probabilities
    expert_levels: ExpertLevels
    forecasts: dict[str, Forecasts]


def _admission_summary(rows):
    """Describe actual consumed windows without changing their weights."""
    masses = rows.groupby("mechanism").effective_weight.sum()
    total = float(masses.sum())
    if not total > 0:
        raise ValueError("Each approved fitted head needs positive training support")
    return {
        "rows": len(rows),
        "positive_weight_rows": int(rows.effective_weight.gt(0).sum()),
        "families": int(rows.family_id.nunique()),
        "effective_prior": {
            state: float(masses.get(state, 0.0) / total) for state in MECHANISMS
        },
    }


def fit_models(
    training, probability_calibration, *, plan, settings=ModelSettings()
) -> FullstackFits:
    """Fit one classifier, one temperature, eight experts and two direct heads.

    Both inputs must be public, verified TrainingPopulation records. This call
    never consumes the tuning/threshold or development-comparison populations.
    """
    training.require_role("training")
    probability_calibration.require_role("probability_calibration")
    if any(
        population.feature_columns != PREDICTORS
        for population in (training, probability_calibration)
    ):
        raise ValueError(
            "The full-stack study requires the ordered compact nine columns"
        )
    if training.experiment != probability_calibration.experiment:
        raise ValueError("Training and calibration must share the declared experiment")
    target_prior = dict.fromkeys(MECHANISMS, 0.25)
    before = {
        "experiment": asdict(training.experiment),
        "training_population_id": training.population_id,
        "probability_calibration_population_id": probability_calibration.population_id,
        "training_rows": len(training.features),
        "probability_calibration_rows": len(probability_calibration.features),
        "predictors": list(PREDICTORS),
        "settings": asdict(settings),
        "target_prior": target_prior,
        "target_prior_id": TARGET_PRIOR_ID,
    }
    classifier = fit_classifier(
        training,
        algorithm=settings.classifier(),
        predictors=PREDICTORS,
        model_id="fullstack/hgb-compact9/v1",
    )
    experts = fit_experts(
        training,
        algorithm=RidgeRegressor(settings.ridge_regularization),
        predictors=PREDICTORS,
        model_id="fullstack/conditional-ridge/v1",
    )
    direct = fit_direct(
        training,
        algorithm=RidgeRegressor(settings.ridge_regularization),
        predictors=PREDICTORS,
        model_id=DIRECT_METHOD,
        target_prior=target_prior,
        target_prior_id=TARGET_PRIOR_ID,
    )
    expert_audit = {
        f"h{horizon}/{state}": _admission_summary(experts.admitted[horizon, state])
        for horizon in (2, 3)
        for state in MECHANISMS
    }
    calibrator = fit_temperature(
        probability_calibration,
        [classifier.predict(signals) for signals in probability_calibration.signals()],
        training=training,
        training_rows=classifier.admitted,
        plan=plan,
        calibrator_id="fullstack/temperature/v1",
        temperature_bounds=settings.temperature_bounds,
        alignment="class_reweight",
    )
    audit = {
        "inputs": before,
        "classifier": {
            "model_id": classifier.model_id,
            "training_prior": dict(classifier.training_prior),
            **_admission_summary(classifier.admitted),
        },
        "calibration": {
            "calibrator_id": calibrator.calibrator_id,
            "temperature": float(calibrator.temperature),
            "bounds": list(calibrator.bounds),
            "at_boundary": calibrator.temperature in calibrator.bounds,
            "alignment": calibrator.alignment,
            "base_prior": dict(calibrator.base_prior),
            "effective_prior": dict(calibrator.calibration_effective_prior),
            "admission": _admission_summary(calibrator.admitted),
            "first_stage_admission_verified": True,
        },
        "experts": {"model_id": experts.model_id, "heads": expert_audit},
        "direct": {
            "model_id": direct.model_id,
            "heads": {
                str(horizon): {
                    "base_prior": dict(direct.base_priors[horizon]),
                    **_admission_summary(direct.admitted[horizon]),
                }
                for horizon in (2, 3)
            },
        },
    }
    return FullstackFits(classifier, calibrator, experts, direct, audit)


def _reference_forecast(
    signals: Signals,
    reference: ReferenceResult | ReferenceInputs,
    reference_spec_id: str,
) -> Forecasts:
    keys = signals.rows[["series_id", "session"]]
    if isinstance(reference, ReferenceResult):
        return reference_forecasts(
            reference,
            calendar=signals.calendar,
            source_id=signals.source_id,
            reference_spec_id=reference_spec_id,
            method_id=EW_METHOD,
            signal_keys=keys,
        )
    if not isinstance(reference, ReferenceInputs):
        raise TypeError("Supply ReferenceResult or ReferenceInputs")
    reference.verify()
    if (
        reference.source_id != signals.source_id
        or reference.calendar.clock_id != signals.calendar.clock_id
        or reference.reference_spec_id != reference_spec_id
    ):
        raise ValueError(
            "Reference source, clock or specification differs from signals"
        )
    expected = pd.MultiIndex.from_frame(keys)
    indexed = reference.rows.set_index(["series_id", "session"], verify_integrity=True)
    if not expected.isin(indexed.index).all():
        raise ValueError("Reference is missing a requested signal")
    subset = ReferenceInputs(
        indexed.reindex(expected).reset_index(),
        signals.calendar,
        signals.source_id,
        reference_spec_id,
        market_id=reference.market_id,
    )
    return carry_forward_levels(subset, method_id=EW_METHOD)


def predict_models(
    fits: FullstackFits,
    signals: Signals,
    reference: ReferenceResult | ReferenceInputs,
    *,
    reference_spec_id: str,
) -> FullstackPredictions:
    """Publish three original forecast deliveries on the same requested grid.

    Reference histories may be longer than the requested signals. The caller
    should include the pre-event signal for the h3 event-revision comparison.
    No fallback is applied to beta predictions or probability diagnostics.
    """
    signals.verify()
    raw = fits.classifier.predict(signals)
    calibrated = fits.calibrator.apply(raw)
    adjusted = adjust_prior(
        calibrated,
        target_prior=fits.direct.target_prior,
        target_prior_id=TARGET_PRIOR_ID,
    )
    levels = fits.experts.predict(signals)
    mixture = combine_forecasts(adjusted, levels, method_id=MIXTURE_METHOD)
    direct = fits.direct.predict(signals)
    reference_forecast = _reference_forecast(signals, reference, reference_spec_id)
    forecasts = {
        MIXTURE_METHOD: mixture,
        DIRECT_METHOD: direct,
        EW_METHOD: reference_forecast,
    }
    keys = ["series_id", "signal_session", "horizon", "target_session"]
    for forecast in forecasts.values():
        pd.testing.assert_frame_equal(mixture.rows[keys], forecast.rows[keys])
    return FullstackPredictions(raw, calibrated, adjusted, levels, forecasts)


def make_instructions(predictions, *, hedge_id, limits=(-1.0, 3.0), band=0.0):
    """Use the existing decision owner for h2 instructions and named EW fallback.

    Returns the per-method instruction frames and a concatenated coverage audit.
    Forecasts remain unchanged, including their unavailable values. If both the
    primary and reference are unavailable, the instruction remains unavailable;
    the replay owner handles the existing position under its declared policy.
    """
    reference = predictions.forecasts[EW_METHOD]
    instructions, audits = {}, []
    for method_id, forecast in predictions.forecasts.items():
        rows = hedge_instructions(
            forecast,
            strategy_id=f"{method_id}/band-{band:g}",
            hedge_id=hedge_id,
            limits=limits,
            band=band,
            fallback=None if method_id == EW_METHOD else reference,
        )
        instructions[method_id] = rows
        audit = rows.copy()
        if method_id == EW_METHOD:
            audit["primary_status"] = audit.status
            audit["target_method_id"] = EW_METHOD
            audit["fallback_method_id"] = None
            audit["fallback_status"] = "not_applicable"
        audit["used_fallback"] = audit.target_method_id.eq(EW_METHOD) & (
            method_id != EW_METHOD
        )
        audits.append(audit)
    return instructions, pd.concat(audits, ignore_index=True)

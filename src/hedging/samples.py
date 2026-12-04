"""Frozen family splits and clock-aligned supervision for simulated paths."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
import hashlib
from numbers import Integral
from types import MappingProxyType

import numpy as np
import pandas as pd

from hedging.domain import MECHANISMS
from hedging.domain import TradingCalendar
from hedging.domain.artifacts import content_digest
from hedging.features import validate_feature_columns
from hedging.simulation.api.contracts import (
    GENERATION_FIELDS,
    MANIFEST_FIELDS,
    TRUTH_FIELDS,
    verify_simulation_frame,
)

__all__ = [
    "SPLIT_NAMES",
    "SamplePlan",
    "SupervisedSamples",
    "assign_family_splits",
    "build_samples",
    "verify_sample_delivery",
]


SPLIT_NAMES = ("training", "tuning", "probability_calibration", "final_evaluation")
_KEYS = ["series_id", "session"]


def _ids(values, name):
    ids = pd.Index(values)
    if ids.empty or ids.hasnans:
        raise ValueError(f"Supply nonempty {name} with no missing identifiers")
    if pd.api.types.infer_dtype(ids) != "integer" and not all(
        isinstance(x, str) and x.strip() for x in ids
    ):
        raise ValueError(f"Use integer or nonempty string {name}")
    return ids.unique()


def assign_family_splits(family_ids, *, counts: Mapping, seed: int) -> dict:
    """Randomly assign whole families using four explicit counts and a seed.

    Save the returned mapping with the sample protocol and reuse it for every
    mechanism and horizon. Sorting first makes assignment independent of input
    ordering. An intentionally unused group has an explicit count of zero.
    """
    family_ids = list(family_ids)
    ids = _ids(family_ids, "family IDs")
    if len(ids) != len(family_ids):
        raise ValueError("List each family once when assigning splits")
    if (
        not isinstance(counts, Mapping)
        or set(counts) != set(SPLIT_NAMES)
        or any(
            isinstance(n, bool) or not isinstance(n, Integral) or n < 0
            for n in counts.values()
        )
    ):
        raise ValueError("Supply a nonnegative integer count for each split")
    if sum(counts.values()) != len(ids):
        raise ValueError("Split counts must allocate every family exactly once")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("Supply a nonnegative integer seed")
    ordered = ids.sort_values().take(np.random.default_rng(seed).permutation(len(ids)))
    groups = [split for split in SPLIT_NAMES for _ in range(counts[split])]
    return dict(zip(ordered, groups, strict=True))


@dataclass(frozen=True)
class _Path:
    family_id: object
    mechanism: str
    first_session: object
    first_signal_session: object
    last_session: object
    generation_id: str
    clock_id: str
    dgp_id: str
    dgp_version: str
    innovation_group_id: str


@dataclass(frozen=True, init=False)
class SamplePlan:
    """Snapshot expected path lives and split assignments before consuming batches.

    Each manifest row comes from the generation specification or an independent
    producer declaration. Supply the independently scheduled calendars, then
    reuse this plan across all batches and roles, including related DGP variants.
    """

    plan_id: str
    paths: Mapping
    family_splits: Mapping
    calendars: Mapping[str, TradingCalendar]

    def __init__(
        self,
        manifest: pd.DataFrame,
        *,
        family_splits: Mapping,
        calendars: Iterable[TradingCalendar],
    ):
        fields = list(MANIFEST_FIELDS)
        if not manifest.columns.is_unique or not set(fields) <= set(manifest):
            raise ValueError(
                "Expected a path manifest with DGP, generation, innovation group, ownership and lifetime"
            )
        ids = _ids(manifest.series_id, "planned path IDs")
        if len(ids) != len(manifest):
            raise ValueError("Planned path IDs must be unique across the run")
        families = _ids(manifest.family_id, "planned family IDs")
        if (
            not isinstance(family_splits, Mapping)
            or set(family_splits) != set(families)
            or not set(family_splits.values()) <= set(SPLIT_NAMES)
        ):
            raise ValueError(
                "Freeze one named split assignment for each planned family"
            )
        if (
            not manifest.mechanism.isin(MECHANISMS).all()
            or not all(
                manifest[key]
                .map(lambda v: isinstance(v, str) and bool(v.strip()))
                .all()
                for key in (*GENERATION_FIELDS, "innovation_group_id", "clock_id")
            )
            or manifest[fields].isna().any().any()
        ):
            raise ValueError("Expected known path ownership, generation and lifetime")
        splits = dict(family_splits)
        roles = manifest.family_id.map(splits)
        if roles.groupby(manifest.innovation_group_id).nunique().gt(1).any():
            raise ValueError(
                "Shared innovation groups must stay in one split across families and DGPs"
            )
        clocks = {calendar.clock_id: calendar for calendar in calendars}
        if not set(manifest.clock_id) <= clocks.keys():
            raise ValueError(
                "Supply the independent trading calendar for each planned path clock"
            )
        paths = {}
        for row in manifest[fields].to_dict("records"):
            sid = row.pop("series_id")
            path = _Path(**row)
            clock = clocks[path.clock_id]
            if not (
                clock.position(path.first_session)
                <= clock.position(path.first_signal_session)
                <= clock.position(path.last_session)
            ):
                raise ValueError(
                    "Expected ordered path life and warm-up bounds on the planned clock"
                )
            paths[sid] = path
        canonical = manifest[fields].assign(split=roles).sort_values("series_id")
        row_hashes = pd.util.hash_pandas_object(canonical, index=False)
        plan_id = hashlib.sha256(row_hashes.to_numpy(dtype="<u8").tobytes()).hexdigest()
        object.__setattr__(self, "plan_id", plan_id)
        object.__setattr__(self, "paths", MappingProxyType(paths))
        object.__setattr__(self, "family_splits", MappingProxyType(splits))
        object.__setattr__(self, "calendars", MappingProxyType(clocks))

    def _select(self, path_ids):
        if path_ids is None:
            return self.paths
        keys = list(path_ids)
        if (
            len(_ids(keys, "requested paths")) != len(keys)
            or not set(keys) <= self.paths.keys()
        ):
            raise ValueError("Select distinct path IDs from the frozen plan")
        return {key: self.paths[key] for key in keys}


@dataclass(frozen=True)
class SupervisedSamples:
    """Aligned signal keys on both tables; features use the declared observable schema."""

    features: pd.DataFrame
    targets: pd.DataFrame
    first_signal: int | pd.Timestamp
    last_signal: int | pd.Timestamp
    last_target: int | pd.Timestamp
    plan_id: str
    feature_spec_id: str
    path_ids: tuple
    signal_sessions: tuple
    generation_id: str
    dgp_id: str
    dgp_version: str

    def __post_init__(self):
        object.__setattr__(self, "features", self.features.copy(deep=True))
        object.__setattr__(self, "targets", self.targets.copy(deep=True))
        object.__setattr__(self, "_content_id", self._digest())

    def _digest(self):
        return content_digest(*(getattr(self, f.name) for f in fields(self)))

    @property
    def content_id(self):
        return self._content_id

    def verify(self):
        if self._digest() != self.content_id:
            raise ValueError("Supervised samples changed after delivery")


def _keyed_rows(frame, columns, calendar):
    rows = frame.loc[:, columns].copy()
    _ids(rows["series_id"], "path IDs")
    labels = rows["session"].unique()
    normalized = {s: calendar.label(s) for s in labels}
    rows["session"] = rows["session"].map(normalized)
    if not rows["session"].isin(calendar.sessions).all():
        raise ValueError("Feature or truth session outside the supplied calendar")
    if rows.duplicated(_KEYS).any():
        raise ValueError("Expected unique (series_id, session) keys")
    return rows


def _beta_values(values):
    observed = values.dropna()
    if values.dtype.kind in "mM" or (
        not observed.empty
        and pd.api.types.infer_dtype(observed)
        not in {"integer", "floating", "mixed-integer-float"}
    ):
        raise ValueError("Expected a finite numeric beta or a missing value")
    beta = values.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(beta).any():
        raise ValueError("Expected a finite numeric beta or a missing value")
    return beta


def _target_metadata(sessions, positions, cutoff, path_end, beta):
    """Scheduled target labels and their availability under the frozen bounds."""
    on_clock = positions < len(sessions)
    labels = (
        pd.array(sessions, dtype="Int64")
        if pd.api.types.is_integer_dtype(sessions.dtype)
        else sessions.array
    )
    dates = labels.take(np.where(on_clock, positions, -1), allow_fill=True)
    status = np.select(
        [~on_clock, positions > cutoff, positions > path_end, ~np.isfinite(beta)],
        ["outside_clock", "outside_target_window", "outside_path", "missing_beta"],
        default="available",
    )
    return dates, status


def build_samples(
    features: pd.DataFrame,
    truth: pd.DataFrame,
    calendar: TradingCalendar,
    *,
    reference: pd.DataFrame,
    feature_columns: Iterable[str],
    plan: SamplePlan,
    path_ids=None,
    first_signal,
    last_signal,
    last_target,
) -> SupervisedSamples:
    """Align a batch of paths that share a clock and inclusive sample bounds.

    Supply the observable schema and an independently keyed reference beta.
    The anchor need not be selected as a predictor. If selected, both copies agree.
    Pass the simulator's first eligible session (or a later start) to exclude
    warm-up. last_signal ends the signal sample; last_target is the latest
    permitted label. These independently specified boundaries allow an embargo
    and incomplete horizons at the tail. Use separate calls for paths with
    different clocks or bounds, and reuse the same global family assignment.

    Simulation truth covers each path on consecutive sessions during its life.
    Every path must have a signal feature row and a class label on every
    requested signal session, including dates with missing returns. Missing
    individual betas are allowed. beta_available refers to the raw future
    level; estimation of a correction additionally needs reference_available.
    Feature readiness and further model-specific selection are separate.
    """
    paths = plan._select(path_ids)
    if any(path.clock_id != calendar.clock_id for path in paths.values()):
        raise ValueError("The alignment clock differs from the frozen path clock")
    # Both producer stamps are checked against an independent generation plan.
    # Handle different generations in separate calls, then verify the delivery.
    for frame in (features, truth, reference):
        verify_simulation_frame(frame)
        for key in GENERATION_FIELDS:
            value = frame.attrs.get(key)
            if not isinstance(value, str) or any(
                value != getattr(p, key) for p in paths.values()
            ):
                raise ValueError(
                    "Feature and truth generation, DGP and version must match the planned source"
                )
    spec = features.attrs.get("feature_spec_id")
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Missing feature specification on the feature artifact")
    # A projected truth table may also carry generator-specific supervision fields.
    names = validate_feature_columns(feature_columns, reserved=truth.columns)
    signal_columns = [*_KEYS, *names]
    if not features.columns.is_unique or set(features.columns) != set(signal_columns):
        raise ValueError("Expected only signal keys and the common feature columns")
    truth_columns = list(TRUTH_FIELDS)
    if not truth.columns.is_unique or not set(truth_columns).issubset(truth.columns):
        raise ValueError(
            "Simulation truth requires path, session, family, class and beta"
        )
    first, last, cutoff = (
        calendar.position(t) for t in (first_signal, last_signal, last_target)
    )
    if not first <= last <= cutoff:
        raise ValueError("Require first_signal <= last_signal <= last_target")

    x = _keyed_rows(features, signal_columns, calendar)
    if "is_warmup" in truth:
        truth_columns.append("is_warmup")
    y = _keyed_rows(truth, truth_columns, calendar)
    if set(x["series_id"]) != set(y["series_id"]):
        raise ValueError("Feature and truth populations must name the same paths")
    if set(x["series_id"]) != paths.keys():
        raise ValueError("Feature/truth path coverage differs from the planned paths")
    _ids(y["family_id"], "family IDs")
    if not y["mechanism"].isin(MECHANISMS).all():
        raise ValueError("Each truth record needs its generating N/O/V/B label")
    ownership = y[["series_id", "family_id", "mechanism"]].drop_duplicates()
    if ownership["series_id"].duplicated().any():
        raise ValueError("Each path must have one family and generating mechanism")
    for sid, family, mechanism in ownership.itertuples(index=False, name=None):
        if family != paths[sid].family_id or mechanism != paths[sid].mechanism:
            raise ValueError(
                "Path ownership differs from the frozen family/split assignment"
            )

    sessions = calendar.sessions
    y["position"] = sessions.get_indexer(y["session"])
    if "is_warmup" in y:
        warmup = y["is_warmup"]
        if not pd.api.types.is_bool_dtype(warmup) or warmup.isna().any():
            raise ValueError("Simulation warm-up flags must be known booleans")
        if (warmup & y["position"].between(first, last)).any():
            raise ValueError("Signal bounds overlap a path's designated warm-up")
    spans = y.groupby("series_id", sort=False)["position"].agg(["min", "max", "size"])
    for sid, (observed_start, observed_end, size) in spans.iterrows():
        path = paths[sid]
        born, ready, ends = (
            calendar.position(label)
            for label in (
                path.first_session,
                path.first_signal_session,
                path.last_session,
            )
        )
        if not born <= ready <= ends or first < ready or last > ends:
            raise ValueError(
                "Signal bounds overlap warm-up or fall outside the declared path life"
            )
        if (observed_start, observed_end, size) != (born, ends, ends - born + 1):
            raise ValueError(
                "Missing or extra truth row against the declared path life"
            )

    x = x.loc[x["session"].between(sessions[first], sessions[last])]
    if len(x) != len(spans) * (last - first + 1):
        raise ValueError("Missing a feature row in the requested path/session grid")
    x = x.sort_values(_KEYS, ignore_index=True)
    target = x[_KEYS].merge(
        ownership, on="series_id", validate="many_to_one", sort=False
    )
    target["split"] = target["family_id"].map(dict(plan.family_splits))
    target["class_available"] = True
    ref = _keyed_rows(reference, [*_KEYS, "beta_before"], calendar)
    ref = x[_KEYS].merge(
        ref, on=_KEYS, how="left", validate="one_to_one", indicator=True
    )
    if not ref["_merge"].eq("both").all():
        raise ValueError("Reference anchor must cover every requested signal key")
    target["beta_before"] = _beta_values(ref["beta_before"])
    if "beta_before" in names and not np.array_equal(
        _beta_values(x["beta_before"]), target["beta_before"].to_numpy(), equal_nan=True
    ):
        raise ValueError("Reference predictor differs from the explicit anchor")
    target["reference_available"] = target["beta_before"].notna()
    label_rows = y.loc[y["position"].between(first + 2, min(cutoff, last + 3))]
    beta_by_key = label_rows.set_index(["series_id", "position"])["true_beta"]
    signal_positions = sessions.get_indexer(x["session"])
    path_end = target["series_id"].map(spans["max"]).to_numpy()
    for horizon in (2, 3):
        future = signal_positions + horizon
        # The lookup contains only labels inside the cutoff and the verified path lives.
        keys = pd.MultiIndex.from_arrays([target["series_id"], future])
        beta = _beta_values(beta_by_key.reindex(keys))
        dates, status = _target_metadata(sessions, future, cutoff, path_end, beta)
        target[f"target_session_{horizon}"] = dates
        target[f"future_beta_{horizon}"] = beta
        target[f"beta_available_{horizon}"] = np.isfinite(beta)
        target[f"target_status_{horizon}"] = status
    x.attrs.clear()
    target.attrs.clear()
    return SupervisedSamples(
        x,
        target,
        sessions[first],
        sessions[last],
        sessions[cutoff],
        plan.plan_id,
        spec,
        tuple(paths),
        tuple(sessions[first : last + 1]),
        **{key: features.attrs[key] for key in GENERATION_FIELDS},
    )


def _verify_target_delivery(targets, clock, cutoff, path_end):
    positions = clock.sessions.get_indexer(targets.session)
    for h in (2, 3):
        fields = [
            f"{name}_{h}"
            for name in (
                "target_session",
                "future_beta",
                "beta_available",
                "target_status",
            )
        ]
        if not targets.columns.is_unique or not set(fields) <= set(targets):
            raise ValueError("Missing or duplicate target delivery fields")
        actual_date, beta_field, available, actual_status = (
            targets[name] for name in fields
        )
        beta = _beta_values(beta_field)
        dates, status = _target_metadata(
            clock.sessions, positions + h, cutoff, path_end, beta
        )
        on_clock = pd.notna(dates)
        if not np.array_equal(actual_date.notna(), on_clock) or not np.array_equal(
            actual_date[on_clock], dates[on_clock]
        ):
            raise ValueError("Delivered target session disagrees with forecast horizon")
        if not pd.api.types.is_bool_dtype(available) or available.isna().any():
            raise ValueError(
                "Supervision availability flags require known boolean values"
            )
        if not np.array_equal(available, np.isfinite(beta)) or not np.array_equal(
            available, status == "available"
        ):
            raise ValueError(
                "Future beta availability exceeds the permitted target window"
            )
        if actual_status.isna().any() or not actual_status.eq(status).all():
            raise ValueError(
                "Delivered target status disagrees with its window, path or beta"
            )


def verify_sample_delivery(
    batches,
    *,
    plan: SamplePlan,
    windows,
    feature_spec_id,
    feature_columns,
    path_ids=None,
) -> None:
    """Reconcile disjoint path batches to one frozen plan at the model handoff.

    Omit path_ids for the full delivery. Explicit subsets support exploration
    and role-restricted deliveries. Each path belongs to one batch, whose
    interval can differ from other batches. Supply the protocol's independently
    declared (first_signal, last_signal, last_target) session labels. A common
    tuple covers all requested paths; a mapping declares one tuple per path.
    Deliver one DGP and version per call. The plan supplies the independent
    trading calendars used to reconcile the full expected signal grid.
    """
    columns = {*_KEYS, *feature_columns}
    paths = plan._select(path_ids)
    if len({(path.dgp_id, path.dgp_version) for path in paths.values()}) != 1:
        raise ValueError(
            "Deliver a single DGP and specification version per model or evaluation input"
        )
    expected = set(paths)
    if isinstance(windows, Mapping):
        if set(windows) != expected:
            raise ValueError(
                "Declare a signal and target window for each expected path"
            )
    else:
        windows = dict.fromkeys(expected, windows)
    received = set()
    for batch in batches:
        batch.verify()
        if batch.plan_id != plan.plan_id:
            raise ValueError(
                "Sample batches do not share the frozen generation/split plan"
            )
        if (
            batch.feature_spec_id != feature_spec_id
            or not batch.features.columns.is_unique
            or set(batch.features) != columns
        ):
            raise ValueError(
                "Delivered feature specification or columns differ from the protocol"
            )
        ids = set(batch.path_ids)
        if (
            not ids
            or len(ids) != len(batch.path_ids)
            or received & ids
            or not ids <= expected
        ):
            raise ValueError("Duplicate or unrequested path in sample delivery")
        if any(
            getattr(batch, key) != getattr(paths[sid], key)
            for sid in ids
            for key in GENERATION_FIELDS
        ):
            raise ValueError(
                "Delivered batch provenance differs from its planned generation"
            )
        bounds = (batch.first_signal, batch.last_signal, batch.last_target)
        if any(tuple(windows[sid]) != bounds for sid in ids):
            raise ValueError(
                "Delivered signal or target window differs from the protocol"
            )
        clock_ids = {paths[sid].clock_id for sid in ids}
        if len(clock_ids) != 1:
            raise ValueError("A sample batch must use one planned clock")
        clock = plan.calendars[clock_ids.pop()]
        start, stop, cutoff = (clock.position(label) for label in bounds)
        if not start <= stop <= cutoff or any(
            start < clock.position(paths[sid].first_signal_session)
            or stop > clock.position(paths[sid].last_session)
            for sid in ids
        ):
            raise ValueError(
                "Delivery window exceeds the planned signal life or target cutoff"
            )
        sessions = tuple(clock.sessions[start : stop + 1])
        if batch.signal_sessions != sessions:
            raise ValueError(
                "Delivered signal sessions differ from the independent trading calendar"
            )
        expected_keys = pd.MultiIndex.from_product(
            [batch.path_ids, sessions], names=_KEYS
        )
        keys = pd.MultiIndex.from_frame(batch.targets[_KEYS])
        if (
            not keys.is_unique
            or len(keys) != len(expected_keys)
            or not expected_keys.isin(keys).all()
            or not batch.features[_KEYS].equals(batch.targets[_KEYS])
        ):
            raise ValueError("Incomplete or misaligned delivered signal keys")
        owners = batch.targets[
            ["series_id", "family_id", "mechanism", "split"]
        ].drop_duplicates()
        for sid, family, mechanism, role in owners.itertuples(index=False, name=None):
            path = plan.paths[sid]
            if (family, mechanism, role) != (
                path.family_id,
                path.mechanism,
                plan.family_splits[path.family_id],
            ):
                raise ValueError(
                    "Delivered family, mechanism or split differs from the plan"
                )
        path_end = batch.targets.series_id.map(
            {sid: clock.position(paths[sid].last_session) for sid in ids}
        ).to_numpy()
        _verify_target_delivery(batch.targets, clock, cutoff, path_end)
        received.update(ids)
    if received != expected:
        raise ValueError("Missing planned paths from the sample delivery")

"""Producer handoff for a family of paths with fixed N/O/V/B labels."""

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from hedging.observations import ObservationHistory

__all__ = ["SimulationOutput", "GENERATION_FIELDS", "MANIFEST_FIELDS", "TRUTH_FIELDS"]

GENERATION_FIELDS = ("generation_id", "dgp_id", "dgp_version")
TRUTH_FIELDS = ("series_id", "session", "family_id", "mechanism", "true_beta")
MANIFEST_FIELDS = (
    "series_id",
    "family_id",
    "mechanism",
    "first_session",
    "first_signal_session",
    "last_session",
    "generation_id",
    "clock_id",
    "dgp_id",
    "dgp_version",
    "innovation_group_id",
)


def _stamp(frame, source):
    """Stamp fresh producer output or check a previously stamped frame."""
    recorded = {key: frame.attrs[key] for key in source if key in frame.attrs}
    if recorded and recorded != source:
        raise ValueError(
            "Frame has a different generation or incomplete DGP provenance"
        )
    result = frame.copy(deep=False)
    result.attrs.update(source)
    return result


@dataclass(frozen=True)
class SimulationOutput:
    """One producer's observable history, separate truth and declared path lives.

    Supply the manifest from the requested paths and clock, including per-path
    first signal sessions. The innovation group identifies the underlying shared
    draws across related variants, even if a variant uses a different family name.
    Source fields are bound at production. Persist them with each artifact.
    """

    history: ObservationHistory
    truth: pd.DataFrame
    generation_id: str
    path_manifest: pd.DataFrame
    family_id: int | str
    dgp_id: str = field(kw_only=True)
    dgp_version: str = field(kw_only=True)
    innovation_group_id: str = field(kw_only=True)

    def __post_init__(self):
        source = self._source()
        lineage = {**source, "innovation_group_id": self.innovation_group_id}
        if not all(isinstance(v, str) and v.strip() for v in lineage.values()):
            raise ValueError(
                "Supply nonempty DGP, version, generation and innovation group IDs"
            )
        manifest = self.path_manifest
        required = set(MANIFEST_FIELDS).difference(lineage)
        if not manifest.columns.is_unique or not required.issubset(manifest):
            raise ValueError(
                "Declare each path, its family, mechanism, clock and lifetime"
            )
        if (
            not manifest["series_id"].is_unique
            or set(manifest["series_id"]) != set(self.history.series_ids)
            or not manifest["family_id"].eq(self.family_id).fillna(False).all()
            or not manifest["clock_id"]
            .eq(self.history.calendar.clock_id)
            .fillna(False)
            .all()
        ):
            raise ValueError(
                "Manifest differs from the observable paths, family or clock"
            )
        recorded = set(lineage).intersection(manifest)
        if recorded and (
            recorded != lineage.keys()
            or any(
                not manifest[k].eq(v).fillna(False).all() for k, v in lineage.items()
            )
        ):
            raise ValueError(
                "Manifest has a different generation or incomplete lineage"
            )
        if not self.truth.columns.is_unique or not set(TRUTH_FIELDS) <= set(self.truth):
            raise ValueError(
                "Truth requires path, session, family, mechanism and true beta"
            )
        object.__setattr__(self, "truth", _stamp(self.truth, source))
        object.__setattr__(self, "path_manifest", manifest.assign(**lineage))

    def _source(self):
        return {key: getattr(self, key) for key in GENERATION_FIELDS}

    def feature_artifact(
        self,
        compute: Callable[[ObservationHistory], pd.DataFrame],
        *,
        feature_spec_id: str,
    ) -> pd.DataFrame:
        """Run the observable feature producer and bind its result for supervision."""
        if not isinstance(feature_spec_id, str) or not feature_spec_id.strip():
            raise ValueError("Supply a versioned feature specification")
        features = compute(self.history)
        if not isinstance(features, pd.DataFrame):
            raise TypeError("The feature producer must return a DataFrame")
        if features.attrs.get("feature_spec_id", feature_spec_id) != feature_spec_id:
            raise ValueError(
                "Feature producer returned a different feature specification"
            )
        result = _stamp(features, self._source())
        result.attrs["feature_spec_id"] = feature_spec_id
        return result

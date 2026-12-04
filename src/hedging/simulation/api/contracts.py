"""Producer handoff for a family of paths with fixed N/O/V/B labels."""

from collections.abc import Callable
from dataclasses import dataclass, field, fields

import pandas as pd

from hedging.domain import MECHANISMS, ObservationHistory
from hedging.domain.artifacts import content_digest

__all__ = [
    "SimulationOutput",
    "GENERATION_FIELDS",
    "MANIFEST_FIELDS",
    "TRUTH_FIELDS",
    "verify_simulation_frame",
]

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
    verify_simulation_frame(frame)
    recorded = {key: frame.attrs[key] for key in source if key in frame.attrs}
    if recorded and recorded != source:
        raise ValueError(
            "Frame has a different generation or incomplete DGP provenance"
        )
    result = frame.copy(deep=True)
    result.attrs.pop("delivery_content_id", None)
    result.attrs.update(source)
    result.attrs["delivery_content_id"] = content_digest(result)
    return result


def verify_simulation_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Verify and return an unsealed view for explicit projection or revision.

    Source stamps survive; a projected frame must not inherit the parent's seal.
    Raw caller-owned frames are trusted inputs, not authenticated deliveries.
    """
    recorded = frame.attrs.get("delivery_content_id")
    projected = frame.copy(deep=False)
    projected.attrs = {
        k: v for k, v in frame.attrs.items() if k != "delivery_content_id"
    }
    if recorded is not None:
        if content_digest(projected) != recorded:
            raise ValueError("Simulation frame changed after delivery")
    return projected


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
        owner_fields = ["series_id", "family_id", "mechanism"]
        declared = pd.MultiIndex.from_frame(manifest[owner_fields])
        observed = pd.MultiIndex.from_frame(self.truth[owner_fields].drop_duplicates())
        if (
            not manifest.mechanism.isin(MECHANISMS).all()
            or not observed.isin(declared).all()
        ):
            raise ValueError(
                "Truth path, family and mechanism must agree with the path manifest"
            )
        object.__setattr__(self, "truth", _stamp(self.truth, source))
        object.__setattr__(self, "path_manifest", manifest.assign(**lineage))
        self._content_id: str
        object.__setattr__(self, "_content_id", self._digest())

    def _digest(self) -> str:
        return content_digest(
            *(
                getattr(self, f.name)
                for f in fields(self)
                if f.name not in {"history", "truth", "path_manifest"}
            ),
            self.history.calendar.clock_id,
            self.history.market_id,
            # The final vintage includes late releases and their availability dates.
            self.history.at_close(self.history.calendar.sessions[-1]),
            self.truth,
            self.path_manifest,
        )

    @property
    def content_id(self) -> str:
        return self._content_id

    def verify(self) -> None:
        if self._digest() != self.content_id:
            raise ValueError("Simulation output changed after delivery")

    def _source(self):
        return {key: getattr(self, key) for key in GENERATION_FIELDS}

    def feature_artifact(
        self,
        compute: Callable[[ObservationHistory], pd.DataFrame],
        *,
        feature_spec_id: str,
    ) -> pd.DataFrame:
        """Run the observable feature producer and bind its result for supervision."""
        self.verify()
        if not isinstance(feature_spec_id, str) or not feature_spec_id.strip():
            raise ValueError("Supply a versioned feature specification")
        features = compute(self.history)
        if not isinstance(features, pd.DataFrame):
            raise TypeError("The feature producer must return a DataFrame")
        if features.attrs.get("feature_spec_id", feature_spec_id) != feature_spec_id:
            raise ValueError(
                "Feature producer returned a different feature specification"
            )
        features = features.copy()
        features.attrs["feature_spec_id"] = feature_spec_id
        return _stamp(features, self._source())

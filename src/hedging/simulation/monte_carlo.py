"""Invoke independently configured family generators on explicit run requests."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import Protocol

from hedging.domain import MECHANISMS

from .contracts import SimulationOutput

__all__ = ["FamilyRequest", "FamilyGenerator", "run_monte_carlo"]


@dataclass(frozen=True)
class FamilyRequest:
    """One reproducible family and the private path tokens requested from its DGP."""

    family_id: str
    seed: int
    path_ids: Mapping[str, int | str]

    def __post_init__(self):
        if not isinstance(self.family_id, str) or not self.family_id.strip():
            raise ValueError("A family needs a nonempty string identity")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, Integral)
            or self.seed < 0
        ):
            raise ValueError("Supply a nonnegative integer seed")
        if (
            not isinstance(self.path_ids, Mapping)
            or not self.path_ids
            or set(self.path_ids).difference(MECHANISMS)
        ):
            raise ValueError("Request private tokens keyed by N/O/V/B mechanisms")


class FamilyGenerator(Protocol):
    """The shared invocation boundary; construction binds implementation settings."""

    def __call__(
        self, *, family_id: str, path_ids: Mapping[str, int | str], seed: int
    ) -> SimulationOutput: ...


def run_monte_carlo(
    generator: FamilyGenerator, requests: Iterable[FamilyRequest]
) -> tuple[SimulationOutput, ...]:
    """Generate and verify requested families without selecting laws or sample roles.

    Related variants retain their original innovation groups. The caller freezes
    their family roles together in a SamplePlan before using the outputs.
    """
    requests = tuple(requests)
    if len({request.family_id for request in requests}) != len(requests):
        raise ValueError("A Monte Carlo run requires distinct family identities")
    outputs = []
    for request in requests:
        output = generator(
            family_id=request.family_id, seed=request.seed, path_ids=request.path_ids
        )
        output.verify()
        if (
            output.family_id != request.family_id
            or len(output.path_manifest) != len(request.path_ids)
            or set(output.path_manifest.mechanism) != set(request.path_ids)
        ):
            raise ValueError(
                "The generator did not deliver the requested family/mechanisms"
            )
        outputs.append(output)
    return tuple(outputs)

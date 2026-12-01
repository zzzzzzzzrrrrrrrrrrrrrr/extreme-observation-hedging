"""Public signal decisions and account replay entry points."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .decision import hedge_instructions, revision_targets
    from .replay import replay_shares, replay_returns

__all__ = ["hedge_instructions", "revision_targets", "replay_shares", "replay_returns"]


def __getattr__(name):
    if name in {"hedge_instructions", "revision_targets"}:
        from . import decision

        return getattr(decision, name)
    if name in {"replay_shares", "replay_returns"}:
        from . import replay

        return getattr(replay, name)
    raise AttributeError(name)

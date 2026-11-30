"""Named generating mechanisms shared by simulation, supervision and model records."""

# Generation visits these labels in this order when accumulating its artifact digest.
MECHANISMS = ("N", "O", "V", "B")

__all__ = ["MECHANISMS"]

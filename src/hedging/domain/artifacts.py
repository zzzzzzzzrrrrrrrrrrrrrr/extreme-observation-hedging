"""Content fingerprints for published records, without storage or lifecycle machinery."""

from collections.abc import Mapping
import hashlib
import pickle

import pandas as pd

__all__ = ["content_digest"]


def content_digest(*parts) -> str:
    """Bind values and metadata; no serialized input is ever loaded here."""
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, pd.DataFrame):
            pieces = (tuple(part.columns), tuple(map(str, part.dtypes)), part.attrs)
            values = pd.util.hash_pandas_object(part, index=True).to_numpy("<u8")
        else:
            pieces, values = (part,), None
        # Separate serialization avoids binding incidental object sharing.
        for piece in pieces:
            if isinstance(piece, Mapping):
                piece = dict(piece)
            encoded = pickle.dumps(piece, protocol=5)
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        if values is not None:
            digest.update(values.tobytes())
    return digest.hexdigest()

"""Checks for uploaded data: model-schema matching and drift for any dataset."""
import re
import numpy as np
import pandas as pd
from trustml import core

def match_features(frame, features):
    """Match names ignoring case, spaces and punctuation. Return (model rows, missing names)."""
    key = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    found = {}
    for column in frame.columns:
        found.setdefault(key(column), []).append(column)
    missing = [f for f in features if key(f) not in found]
    if missing:
        return None, missing
    ambiguous = [f for f in features if len(found[key(f)]) > 1]
    if ambiguous:
        raise ValueError(f"More than one column matches: {ambiguous}")
    return pd.DataFrame({f: pd.to_numeric(frame[found[key(f)][0]], errors="coerce") for f in features}), []

def usable_rows(rows):
    """True where every value is finite and non-negative. Nothing is filled in."""
    return pd.Series(np.isfinite(rows).all(axis=1) & (rows >= 0).all(axis=1), index=rows.index)

def profile(frame):
    return pd.DataFrame({"type": ["numeric" if pd.api.types.is_numeric_dtype(frame[c]) else "text" for c in frame],
                         "missing %": (frame.isna().mean() * 100).round(1).to_numpy(),
                         "unique": frame.nunique().to_numpy()}, index=frame.columns)

def compare(baseline, batch):
    """PSI for shared columns of any dataset (missing values are excluded)."""
    out, skipped = {}, []
    for column in [c for c in baseline.columns if c in batch.columns]:
        a, b = baseline[column].dropna(), batch[column].dropna()
        numeric = pd.api.types.is_numeric_dtype(a)
        if min(len(a), len(b)) < 50 or numeric != pd.api.types.is_numeric_dtype(b):
            skipped.append(column)
        elif numeric:
            out[column] = core.drift(a.to_frame(), b.to_frame())[column]
        elif a.nunique() > 50:
            skipped.append(column)
        else:
            cats = sorted(set(a) | set(b))
            p, q = (np.clip(s.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy(), 1e-4, None)
                    for s in (a, b))
            out[column] = float(((q - p) * np.log(q / p)).sum())
    return pd.Series(out, dtype=float).sort_values(), skipped

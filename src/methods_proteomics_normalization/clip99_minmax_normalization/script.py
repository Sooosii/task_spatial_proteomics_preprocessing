import numpy as np
import anndata as ad

try:
    import scipy.sparse as sp
except Exception:  # pragma: no cover
    sp = None


def _dense(x) -> np.ndarray:
    if sp is not None and sp.issparse(x):
        return x.toarray()
    return np.asarray(x)


def _get_counts_matrix(adata: ad.AnnData) -> np.ndarray:
    if "counts" in adata.layers:
        return _dense(adata.layers["counts"])
    return _dense(adata.X)


def clip_minmax_transform(X: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    """Per-marker clip at a percentile, then min-max scale to [0, 1] across cells.

    Negative intensities are clipped to 0 first. For each marker the upper bound
    is the given percentile of its intensities and the lower bound is its
    minimum; values above the upper bound are set to it, and the result is
    (x - min) / (upper - min). A marker whose upper bound equals its minimum
    (constant, or too sparse for the percentile to rise above the minimum) is
    returned as 0 for every cell.
    """
    if not 0.0 < percentile <= 100.0:
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")
    X = np.clip(np.asarray(X, dtype=np.float64), 0.0, None)
    lo = X.min(axis=0, keepdims=True)
    hi = np.percentile(X, percentile, axis=0, keepdims=True)
    span = hi - lo
    safe_span = np.where(span > 0, span, 1.0)
    return np.where(span > 0, (np.minimum(X, hi) - lo) / safe_span, 0.0)


def run(par: dict):
    adata = ad.read_h5ad(par["input"])
    X = _get_counts_matrix(adata)
    percentile = float(par["percentile"])

    adata.layers["normalized"] = clip_minmax_transform(X, percentile).astype(np.float32)
    adata.uns.setdefault("normalization", {})
    adata.uns["normalization"].update(
        {
            "method": "clip99_minmax_normalization",
            "description": (
                f"Per-marker clip at the {percentile:g}th percentile, "
                "then min-max scaling to [0, 1] across cells."
            ),
            "percentile": percentile,
            "scale": None,
            "cofactor": None,
        }
    )

    adata.write_h5ad(par["output"], compression="gzip")


## VIASH START
par = {
    "input": "input.h5ad",
    "scale": 10000.0,
    "cofactor": 5.0,
    "transform": "log1p",
    "percentile": 99.0,
    "output": "output.h5ad",
}
meta = {"name": "clip99_minmax_normalization"}
## VIASH END


if __name__ == "__main__":
    if "par" in globals():
        run(par)
    else:
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("--input", required=True)
        ap.add_argument("--scale", type=float, default=10000.0)
        ap.add_argument("--cofactor", type=float, default=5.0)
        ap.add_argument("--transform", default="log1p")
        ap.add_argument("--percentile", type=float, default=99.0)
        ap.add_argument("--output", required=True)
        run(vars(ap.parse_args()))

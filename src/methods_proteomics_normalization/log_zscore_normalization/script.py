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


def log_zscore_transform(X: np.ndarray) -> np.ndarray:
    """Per-marker z-score of log1p(x) across cells (population SD).

    Negative intensities are clipped to 0 first so that log1p is defined.
    A marker with zero variance is returned as 0 for every cell. Non-finite
    input is refused: a single NaN would otherwise make a whole marker's mean
    and SD NaN, and that marker would silently come out as 0.
    """
    X = np.asarray(X, dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("input intensities contain NaN or infinite values")
    L = np.log1p(np.clip(X, 0.0, None))
    # A constant marker is detected by max == min rather than sd == 0: the
    # mean of identical floats need not equal them exactly, so its sd can come
    # out as ~1e-16 instead of 0 and the z-score would be rounding noise.
    varying = L.max(axis=0, keepdims=True) > L.min(axis=0, keepdims=True)
    mean = L.mean(axis=0, keepdims=True)
    sd = L.std(axis=0, keepdims=True)
    safe_sd = np.where(varying, sd, 1.0)
    return np.where(varying, (L - mean) / safe_sd, 0.0)


def run(par: dict):
    adata = ad.read_h5ad(par["input"])
    X = _get_counts_matrix(adata)

    adata.layers["normalized"] = log_zscore_transform(X).astype(np.float32)
    adata.uns.setdefault("normalization", {})
    adata.uns["normalization"].update(
        {
            "method": "log_zscore_normalization",
            "description": "Per-marker z-score of log1p(x) across cells.",
            "log1p": True,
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
    "output": "output.h5ad",
}
meta = {"name": "log_zscore_normalization"}
## VIASH END


if __name__ == "__main__":
    run(par)

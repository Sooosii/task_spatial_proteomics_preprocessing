import numpy as np
import anndata as ad

try:
    import scipy.sparse as sp
except Exception:  # pragma: no cover
    sp = None


# Shared by zscore_normalization and log_zscore_normalization; the component
# name decides whether intensities are log1p-transformed first.
DESCRIPTIONS = {
    "zscore_normalization": "Per-marker z-score of raw intensities across cells.",
    "log_zscore_normalization": "Per-marker z-score of log1p(x) across cells.",
}


def _dense(x) -> np.ndarray:
    if sp is not None and sp.issparse(x):
        return x.toarray()
    return np.asarray(x)


def _get_counts_matrix(adata: ad.AnnData) -> np.ndarray:
    if "counts" in adata.layers:
        return _dense(adata.layers["counts"])
    return _dense(adata.X)


def zscore_transform(X: np.ndarray, log1p: bool) -> np.ndarray:
    """Per-marker z-score across cells (population SD), optionally of log1p(x).

    Negative intensities are clipped to 0 first, as in the other normalization
    methods (and so that log1p is defined). A marker with zero variance is
    returned as 0 for every cell.
    """
    L = np.clip(np.asarray(X, dtype=np.float64), 0.0, None)
    if log1p:
        L = np.log1p(L)
    mean = L.mean(axis=0, keepdims=True)
    sd = L.std(axis=0, keepdims=True)
    safe_sd = np.where(sd > 0, sd, 1.0)
    return np.where(sd > 0, (L - mean) / safe_sd, 0.0)


def run(par: dict, name: str):
    if name not in DESCRIPTIONS:
        raise ValueError(f"unknown component name {name!r}; expected one of {sorted(DESCRIPTIONS)}")
    log1p = name == "log_zscore_normalization"

    adata = ad.read_h5ad(par["input"])
    X = _get_counts_matrix(adata)

    adata.layers["normalized"] = zscore_transform(X, log1p).astype(np.float32)
    adata.uns.setdefault("normalization", {})
    adata.uns["normalization"].update(
        {
            "method": name,
            "description": DESCRIPTIONS[name],
            "log1p": log1p,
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
meta = {"name": "zscore_normalization"}
## VIASH END


if __name__ == "__main__":
    run(par, meta["name"])

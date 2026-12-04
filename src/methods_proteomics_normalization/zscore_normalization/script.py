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


def zscore_transform(X: np.ndarray) -> np.ndarray:
    """Per-marker z-score of log1p(x) across cells (population SD).

    Negative intensities are clipped to 0 first so that log1p is defined.
    A marker with zero variance is returned as 0 for every cell.
    """
    L = np.log1p(np.clip(np.asarray(X, dtype=np.float64), 0.0, None))
    mean = L.mean(axis=0, keepdims=True)
    sd = L.std(axis=0, keepdims=True)
    safe_sd = np.where(sd > 0, sd, 1.0)
    return np.where(sd > 0, (L - mean) / safe_sd, 0.0)


def run(par: dict):
    adata = ad.read_h5ad(par["input"])
    X = _get_counts_matrix(adata)

    adata.layers["normalized"] = zscore_transform(X).astype(np.float32)
    adata.uns.setdefault("normalization", {})
    adata.uns["normalization"].update(
        {
            "method": "zscore_normalization",
            "description": "Per-marker z-score of log1p(x) across cells.",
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
    if "par" in globals():
        run(par)
    else:
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("--input", required=True)
        ap.add_argument("--scale", type=float, default=10000.0)
        ap.add_argument("--cofactor", type=float, default=5.0)
        ap.add_argument("--transform", default="log1p")
        ap.add_argument("--output", required=True)
        run(vars(ap.parse_args()))

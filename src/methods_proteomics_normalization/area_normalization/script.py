import numpy as np
import anndata as ad

try:
    import scipy.sparse as sp
except Exception:  # pragma: no cover
    sp = None


# Aggregation statistics whose values grow with cell size, and those that are
# already per-pixel. Written by every protein aggregation component in
# uns["aggregation"]["statistic"].
EXTENSIVE_STATISTICS = {"sum"}
INTENSIVE_STATISTICS = {"mean", "median"}


def _dense(x) -> np.ndarray:
    if sp is not None and sp.issparse(x):
        return x.toarray()
    return np.asarray(x)


def _get_counts_matrix(adata: ad.AnnData) -> np.ndarray:
    if "counts" in adata.layers:
        return _dense(adata.layers["counts"])
    return _dense(adata.X)


def _get_statistic(adata: ad.AnnData) -> str:
    statistic = adata.uns.get("aggregation", {}).get("statistic")
    known = EXTENSIVE_STATISTICS | INTENSIVE_STATISTICS
    if statistic not in known:
        raise ValueError(
            "area normalization needs uns['aggregation']['statistic'] to be one of "
            f"{sorted(known)}, got {statistic!r}"
        )
    return statistic


def _get_areas(adata: ad.AnnData) -> np.ndarray:
    if "area" not in adata.obs.columns:
        raise ValueError("area normalization needs obs['area']")
    areas = np.asarray(adata.obs["area"], dtype=np.float64)
    if not np.isfinite(areas).all() or (areas <= 0).any():
        raise ValueError("every cell must have a finite obs['area'] > 0")
    return areas


def area_transform(
    X: np.ndarray, areas: np.ndarray, statistic: str, target_area: float
) -> np.ndarray:
    """log1p of each cell's intensity rescaled to a cell of `target_area`.

    A sum grows with cell size, so it is divided by the cell's area first; a
    mean or median is already per pixel. Either way the result is the
    per-pixel intensity times `target_area`, so sum and mean aggregation of
    the same cells give the same output. Negative intensities are clipped to 0.
    """
    X = np.clip(np.asarray(X, dtype=np.float64), 0.0, None)
    if statistic in EXTENSIVE_STATISTICS:
        X = X / areas[:, None]
    return np.log1p(X * target_area)


def run(par: dict):
    adata = ad.read_h5ad(par["input"])
    X = _get_counts_matrix(adata)
    statistic = _get_statistic(adata)
    areas = _get_areas(adata)

    target_area = par.get("target_area")
    target_area = float(np.median(areas)) if target_area is None else float(target_area)
    if not np.isfinite(target_area) or target_area <= 0:
        raise ValueError(f"--target_area must be a finite value > 0, got {target_area}")

    adata.layers["normalized"] = area_transform(X, areas, statistic, target_area).astype(np.float32)
    adata.uns.setdefault("normalization", {})
    adata.uns["normalization"].update(
        {
            "method": "area_normalization",
            "description": "log1p of per-pixel intensity times the target cell area.",
            "aggregation_statistic": statistic,
            "divided_by_area": statistic in EXTENSIVE_STATISTICS,
            "target_area": target_area,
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
    "target_area": None,
    "output": "output.h5ad",
}
meta = {"name": "area_normalization"}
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
        ap.add_argument("--target_area", type=float, default=None)
        ap.add_argument("--output", required=True)
        run(vars(ap.parse_args()))

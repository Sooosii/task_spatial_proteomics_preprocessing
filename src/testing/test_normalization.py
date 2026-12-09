"""Smoke test shared by every methods_proteomics_normalization component."""

import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np

## VIASH START
meta = {
    "name": "total_log1p_normalization",
    "executable": "target/executable/methods_proteomics_normalization/total_log1p_normalization/total_log1p_normalization",
    "resources_dir": "src/testing",
}
## VIASH END

sys.path.insert(0, meta["resources_dir"])
import isp_fixtures  # noqa: E402

name = meta["name"]
work = Path("test_work")
work.mkdir(exist_ok=True)

input_path = work / "cell_by_protein_qc.h5ad"
output_path = work / "cell_by_protein_norm.h5ad"

SCALE = 10000.0
COFACTOR = 5.0

original = isp_fixtures.make_cell_by_protein(input_path)
raw = np.asarray(original.layers["counts"], dtype=np.float64)

print(f">> Running {name}", flush=True)
subprocess.run(
    [
        meta["executable"],
        "--input", str(input_path),
        "--scale", str(SCALE),
        "--cofactor", str(COFACTOR),
        "--output", str(output_path),
    ],
    check=True,
)

print(">> Checking output file exists", flush=True)
assert output_path.exists(), "cell_by_protein_norm.h5ad was not written"

adata = ad.read_h5ad(output_path)

print(">> Checking the normalization contract", flush=True)
assert adata.shape == original.shape, f"normalization must not change shape: {adata.shape}"
assert "counts" in adata.layers, "layers['counts'] must be preserved for normalization diagnostics"
assert "normalized" in adata.layers, "layers['normalized'] is required by the normalization API"
assert np.allclose(adata.layers["counts"], original.layers["counts"]), (
    "the raw counts layer must survive normalization unchanged"
)

norm = np.asarray(adata.layers["normalized"], dtype=np.float64)
assert norm.shape == raw.shape
assert np.isfinite(norm).all(), "normalized values contain NaN or infinite values"

print(">> Checking uns['normalization'] metadata", flush=True)
assert adata.uns["normalization"]["method"] == name, (
    f"uns['normalization']['method'] is {adata.uns['normalization']['method']}, expected {name}"
)

print(">> Checking the transformation itself", flush=True)
if name == "no_normalization":
    assert np.allclose(norm, raw, rtol=1e-5), (
        "the no-normalization control must copy raw intensities through unchanged"
    )
elif name == "total_log1p_normalization":
    totals = raw.sum(axis=1, keepdims=True)
    totals[totals <= 0] = 1.0
    expected = np.log1p(raw / totals * SCALE)
    assert np.allclose(norm, expected, rtol=1e-4, atol=1e-5), (
        "normalized layer does not match per-cell total scaling followed by log1p"
    )
elif name == "normalize_total_intensity":
    # Superseded combined component; defaults to the log1p transform.
    totals = raw.sum(axis=1, keepdims=True)
    totals[totals <= 0] = 1.0
    expected = np.log1p(raw / totals * SCALE)
    assert np.allclose(norm, expected, rtol=1e-4, atol=1e-5), (
        "normalized layer does not match per-cell total scaling followed by log1p"
    )
elif name == "arcsinh_normalization":
    expected = np.arcsinh(raw / COFACTOR)
    assert np.allclose(norm, expected, rtol=1e-4, atol=1e-5), (
        "normalized layer does not match arcsinh(x / cofactor)"
    )
elif name == "clr_normalization":
    clipped = np.clip(raw, 0.0, None)
    geo = np.exp(np.log1p(clipped).mean(axis=1, keepdims=True))
    expected = np.log1p(clipped / geo)
    assert np.allclose(norm, expected, rtol=1e-4, atol=1e-5), (
        "normalized layer does not match per-cell CLR log1p(x / exp(mean(log1p(x))))"
    )
elif name in ("zscore_normalization", "log_zscore_normalization"):
    log1p = name == "log_zscore_normalization"
    base = np.clip(raw, 0.0, None)
    if log1p:
        base = np.log1p(base)
    mu, sd = base.mean(axis=0), base.std(axis=0)
    expected = np.where(sd > 0, (base - mu) / np.where(sd > 0, sd, 1.0), 0.0)
    what = "log1p(x)" if log1p else "the raw intensities"
    assert np.allclose(norm, expected, rtol=1e-4, atol=1e-5), (
        f"normalized layer does not match the per-marker z-score of {what}"
    )
    assert adata.uns["normalization"]["log1p"] is log1p
    varying = sd > 0
    assert np.allclose(norm[:, varying].mean(axis=0), 0.0, atol=1e-4), "markers are not centred"
    assert np.allclose(norm[:, varying].std(axis=0), 1.0, atol=1e-3), "markers do not have unit variance"
elif name == "clip99_minmax_normalization":
    # Default percentile (99); the test does not pass --percentile.
    nonneg = np.clip(raw, 0.0, None)
    lo = nonneg.min(axis=0)
    hi = np.percentile(nonneg, 99.0, axis=0)
    span = hi - lo
    expected = np.where(
        span > 0, (np.minimum(nonneg, hi) - lo) / np.where(span > 0, span, 1.0), 0.0
    )
    assert np.allclose(norm, expected, rtol=1e-4, atol=1e-5), (
        "normalized layer does not match the per-marker 99th percentile clip + min-max"
    )
    assert norm.min() >= 0.0 and norm.max() <= 1.0 + 1e-6, "values fall outside [0, 1]"
    varying = span > 0
    assert np.allclose(norm[:, varying].min(axis=0), 0.0, atol=1e-6), "marker minimum is not 0"
    assert np.allclose(norm[:, varying].max(axis=0), 1.0, atol=1e-6), "marker maximum is not 1"
    assert np.allclose(norm[:, ~varying], 0.0), "a marker with no spread must be 0"
elif name == "area_normalization":
    # The fixture is mean-aggregated, so intensities are already per pixel and
    # are only rescaled to a cell of median area.
    areas = original.obs["area"].to_numpy(dtype=np.float64)
    median_area = np.median(areas)
    expected = np.log1p(np.clip(raw, 0.0, None) * median_area)
    assert np.allclose(norm, expected, rtol=1e-4, atol=1e-5), (
        "normalized layer does not match log1p(mean intensity x median area)"
    )
    assert adata.uns["normalization"]["divided_by_area"] is False

    print(">> Checking sum aggregation of the same cells gives the same result", flush=True)
    summed = original.copy()
    summed.layers["counts"] = (raw * areas[:, None]).astype(np.float32)
    summed.X = summed.layers["counts"].copy()
    summed.uns["aggregation"] = {"method": "fixture", "statistic": "sum"}
    sum_input, sum_output = work / "sum_input.h5ad", work / "sum_output.h5ad"
    summed.write_h5ad(sum_input)
    subprocess.run(
        [meta["executable"], "--input", str(sum_input), "--output", str(sum_output)],
        check=True,
    )
    from_sum = ad.read_h5ad(sum_output)
    assert from_sum.uns["normalization"]["divided_by_area"] is True
    assert np.allclose(from_sum.layers["normalized"], norm, rtol=1e-4, atol=1e-5), (
        "sum and mean aggregation of the same cells must normalize to the same values"
    )

    print(">> Checking a cell without a positive area is refused", flush=True)
    bad = original.copy()
    bad.obs["area"] = bad.obs["area"].astype(float)
    bad.obs.iloc[0, bad.obs.columns.get_loc("area")] = 0.0
    bad_input = work / "bad_area.h5ad"
    bad.write_h5ad(bad_input)
    result = subprocess.run(
        [meta["executable"], "--input", str(bad_input), "--output", str(work / "bad_out.h5ad")],
        capture_output=True,
    )
    assert result.returncode != 0, "a cell with area 0 should make the component fail"
else:
    raise AssertionError(f"no expected transformation defined for component '{name}'")

if name != "no_normalization":
    assert not np.allclose(norm, raw), f"{name} left the intensities unchanged"

print(">> All checks passed", flush=True)

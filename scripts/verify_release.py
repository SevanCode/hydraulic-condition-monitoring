"""Read-only verification of the distributed v1 archive; no model training."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

import argparse
import tempfile
import zipfile
from pathlib import PurePosixPath

DEFAULT_ARCHIVE = Path(__file__).resolve().parents[1] / "outputs/hydraulic_research_final_release_v1.zip"
EXPECTED_ZIP = "3e3e2d708462f95a709e1013d57664b6f72bc9096ba1b910bace46090df458ce"

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def verify(root, members):
    manifest = pd.read_csv(root / "release_manifest.csv")
    assert len(manifest) == 612 and manifest.file.is_unique
    assert set(manifest.file) | {"release_manifest.csv"} == members
    for row in manifest.itertuples(index=False):
        p = root / row.file
        assert p.is_file() and p.stat().st_size == row.size_bytes
        assert sha(p) == row.sha256, p

    final = root / "part5_optuna_sensitivity_v1" / "optimized_main_experiments"
    pub = final / "publication"
    audit = pd.read_csv(pub / "final_reproducibility_audit.csv")
    assert len(audit) == 71 and audit.status.eq("PASS").all()
    meta = pd.read_csv(root / "processed/cycle_metadata.csv")
    inventory = pd.read_csv(pub / "main_prediction_inventory.csv")
    paired = pd.read_csv(final / "comparison/paired_original_optimized_metrics.csv")
    keys = ["model", "target", "split", "seed"]
    assert len(inventory) == 384 and len(paired) == 192
    assert not paired.duplicated(keys).any()
    assert not inventory.duplicated(keys + ["configuration"]).any()

    for key, group in inventory.groupby(keys):
        model, target, split, seed = key
        split_name = "time_fixed" if split == "time" else f"{split}_seed{seed}"
        split_file = root / "part2_extension/splits" / f"{split_name}.csv"
        assignments = pd.read_csv(split_file).sort_values("row_index")
        test = assignments.loc[assignments.partition.eq("test"), "row_index"].to_numpy()
        labels = np.sort(meta[target].unique())
        ref = paired.loc[
            paired.model.eq(model) & paired.target.eq(target)
            & paired.split.eq(split) & paired.seed.eq(seed)
        ].iloc[0]
        assert set(group.configuration) == {"original", "optimized"}
        for row in group.itertuples(index=False):
            path = root / row.file
            assert sha(path) == row.sha256
            d = pd.read_csv(path)
            assert np.array_equal(d.row_index.to_numpy(), test)
            assert np.array_equal(d.y_true.to_numpy(), meta.iloc[test][target].to_numpy())
            assert d.split_sha256.eq(sha(split_file)).all()
            assert np.isin(d.y_pred, labels).all()
            full = set(d.y_true.unique()) == set(labels)
            scores = {
                "accuracy": accuracy_score(d.y_true, d.y_pred),
                "macro_f1": f1_score(d.y_true, d.y_pred, labels=labels,
                                     average="macro", zero_division=0) if full else np.nan,
                "balanced_accuracy": balanced_accuracy_score(d.y_true, d.y_pred)
                                     if full else np.nan,
            }
            for metric, value in scores.items():
                assert np.isclose(value, ref[f"{row.configuration}_{metric}"],
                                  atol=1e-10, rtol=0, equal_nan=True)

    diagnostics = pd.read_csv(pub / "rq2_prediction_inventory.csv")
    assert len(diagnostics) == 60
    assert diagnostics.file.is_unique
    for row in diagnostics.itertuples(index=False):
        assert sha(root / row.file) == row.sha256

    print("Archive integrity, 384 main predictions/metrics and 60 diagnostic file hashes verified.")
    print(pd.read_csv(pub / "tables/table_02_overall_model_comparison.csv"))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without Python's -O option; checks use assertions.")
    assert sha(args.archive) == EXPECTED_ZIP, "Distributed archive SHA-256 differs"
    with tempfile.TemporaryDirectory(prefix="hydraulic_verify_") as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(args.archive) as z:
            names = z.namelist()
            assert len(names) == 613 and len(set(names)) == 613
            assert z.testzip() is None
            for name in names:
                p = PurePosixPath(name)
                assert not p.is_absolute() and ".." not in p.parts and "\\" not in name
            z.extractall(root)
        verify(root, set(names))


if __name__ == "__main__":
    main()

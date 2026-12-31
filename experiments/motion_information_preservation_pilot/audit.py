"""Validate result coverage and update the progress manifest."""

from pathlib import Path
import csv
import json
import re

import numpy as np

from .common import CACHE, CFG, HERE, OUT, audit_split


def rows(name):
    with (OUT/name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    tables=("information_loss_by_stage.csv","fisher_matrix_analysis.csv","latent_local_sensitivity.csv",
            "weak_motion_directions.csv","normalization_ablation.csv","observability_learning.csv",
            "autoencoder_comparison.csv","native_geometry_comparison.csv","native_geometry_local_sensitivity.csv",
            "stationary_bias.csv","temporal_tracking.csv","runtime_memory.csv","decision.csv")
    counts={name:len(rows(name)) for name in tables}
    assert min(counts.values())>0
    old=audit_split()
    assert len(old["splits"]["train"])==96
    assert len(rows("decision.csv"))==9
    data=np.load(CACHE/"development.npz")
    assert data["rates"].shape==(6,21,13824)
    assert len(list(CACHE.glob("native_[0-9][0-9][0-9].npz")))==200
    info=rows("fisher_matrix_analysis.csv")
    axes=("tx","ty","tz","rx","ry","rz")
    for row in info:
        matrix=np.asarray([[float(row[f"information_{a}_{b}"]) for b in axes] for a in axes])
        np.testing.assert_allclose(matrix,matrix.T,atol=1e-10,rtol=1e-8)
        assert np.linalg.eigvalsh(matrix)[0]>-1e-8
    for name,sources in (("observability_learning.csv",("M0","M1","M2","M3","M4")),
                         ("autoencoder_comparison.csv",("AE1","AE2_independent","AE2_expected","AE3")),
                         ("native_geometry_comparison.csv",("D0","D1","D2","D3"))):
        result=rows(name)
        for model in sources:
            assert {int(r["seed"]) for r in result if r["model"]==model}==set(CFG["training_seeds"])
    for path in HERE.glob("*.py"):
        compile(path.read_bytes(),str(path),"exec")
    assert len(list((OUT/"figures").glob("*.png")))==9
    audit=json.loads((OUT/"inference_dependency_audit.json").read_text())
    assert len(audit["observed_workspace_artifacts"])==6
    assert all(row["cpu_gpu_agree"] for row in audit["assays"])
    assert len({r["acquisition"] for r in rows("temporal_tracking.csv")})==5
    for target in re.findall(r"\]\(([^)]+)\)",(HERE/"report.md").read_text(encoding="utf-8")):
        if Path(target).name=="progress.json":
            continue
        assert (HERE/target).exists(),target
    manifest=dict(stage="complete",training_poses=96,diagnostic_nonidentity_brainweb_poses=3,
        distinct_training_seeds=CFG["training_seeds"],artifact_counts=counts,figure_count=9,
        inference_audited=True,checkpoint_count=len(list((OUT/"checkpoints").glob("*.pt"))),
        native_matched_training_validation_test_poses=200,background_check="paired Complex realization")
    (OUT/"progress.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()

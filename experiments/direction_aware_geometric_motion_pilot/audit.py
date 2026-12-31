"""Check output coverage, pose splits, geometry and inference artifacts."""
import json
import re

import numpy as np

from .common import CACHE, CFG, CKPT, HERE, OUT, PILOT1, emit, read, save_json
from .pooling_contract import check_marginals


def finalize_tables():
    stationary=[dict(source="independent_poisson_pair")|r for r in read("geometry_head_validation.csv")
                if r["checkpoint"]!="float64_SE3_vs_scipy_expm"]
    stationary.extend(dict(source="observed_or_simulated_track")|r for r in read("temporal_tracking.csv")
                      if r["acquisition"]=="stationary" and r["policy"] in ("adjacent","adjacent_cumulative"))
    emit("stationary_bias.csv",stationary)
    comparison=[]
    for f in ("direction_objective_ablation.csv","pooling_learning_comparison.csv","learning_curve.csv"):
        comparison.extend(dict(status="evaluated_phantom_holdout",source=f)|r for r in read(f)
                          if r["split"]=="phantom_holdout" and r["family"]=="all" and
                          r["ref_count"]==r["moving_count"]=="300000")
    comparison.append(dict(status="not_run_unseen_brainweb_subject",reason="Only BrainWeb subject 04 is stored in the workspace. Shepp–Logan is a phantom holdout."))
    emit("subject_generalization.csv",comparison)


def main():
    finalize_tables()
    expected=("direction_objective_ablation.csv","direction_confusion.csv","pooling_layout_comparison.csv",
        "fisher_retention.csv","geometry_head_validation.csv","pose_head_comparison.csv","learning_curve.csv",
        "subject_generalization.csv","stationary_bias.csv","temporal_tracking.csv","reference_policy_comparison.csv",
        "runtime_memory.csv","decision.csv","arbitrary_motion_directions.csv","pooling_learning_comparison.csv",
        "osem_ncc_matched.csv")
    totals={f:len(read(f)) for f in expected}
    assert totals["decision.csv"]==11
    for path in HERE.glob("*.py"):
        compile(path.read_bytes(),str(path),"exec")
    assert len(list((OUT/"figures").glob("*.png")))==10
    for f,models in (("direction_objective_ablation.csv",("A0","A1","A2","A3","A4")),
                     ("pose_head_comparison.csv",("A0_C2_frozen","A3_C2_frozen","A0_C4_e2e","A3_C4_e2e")),
                     ("learning_curve.csv",("D256_fixed","D512_fixed","D256_scaled","D512_scaled"))):
        rows=read(f)
        for model in models:
            assert {int(r["seed"]) for r in rows if r["tag"]==model}==set(CFG["seeds"]),model
    with np.load(CACHE/"expanded_256.npz") as a,np.load(CACHE/"expanded_512.npz") as b:
        assert a["poses"].shape[0]==160 and b["poses"].shape[0]==416
        np.testing.assert_array_equal(a["poses"],b["poses"][:160])
        frozen=np.load(PILOT1/"training_cache/transforms.npy")
        unique=np.concatenate((frozen,b["poses"]))
        assert len(unique)==len(np.unique(np.round(unique,9),axis=0))
    selection=json.loads((OUT/"pooling_selection.json").read_text())
    assert not selection["uses_holdout"]
    for name in selection["selected"]:
        check_marginals(name)
    tracks=read("temporal_tracking.csv")
    for scene in ("stationary","complex"):
        assert {str(r["seed"]) for r in tracks if r["acquisition"]==scene}>={"archived","192911","192913"}
    geometric=[r for r in read("geometry_head_validation.csv") if "_C2_" in r["checkpoint"] or
               "_C3_" in r["checkpoint"] or "_C4_" in r["checkpoint"]]
    assert geometric and max(float(r["identical_tre_mm"]) for r in geometric)<1e-6
    assert max(float(r["reverse_matrix_error"]) for r in geometric)<1e-5
    dependency=json.loads((OUT/"inference_dependency_audit.json").read_text())
    assert dependency["assays"] and all(s["cpu_gpu_agree"] for s in dependency["assays"])
    for doc in ("report.md","direction_loss_audit.md"):
        for item in re.findall(r"\]\(([^()]+)\)",(HERE/doc).read_text(encoding="utf-8")):
            if item!="results/progress.json":
                assert (HERE/item).exists(),item
    save_json("progress.json",dict(stage="complete",seed_count=3,train_pose_sizes=[96,256,512],
              tables=totals,figure_count=10,checkpoints=len(list(CKPT.glob("*.pt"))),
              independent_stationary_and_complex_seeds=[192911,192913],inference_audited=True))
    print(json.dumps(totals,indent=2))


if __name__=="__main__":
    main()

"""Fixed 300k confirmation on fresh archived repetitions and axial motion."""
import csv
import json

import cupy as cp
import numpy as np

from simulation_environment.common import write_json
from ..exp01_motion_modeling.run import clock
from ..exp03_conventional_comparison import run as exp3
from ..exp04_accelerated_estimation.gradient import fit
from ..exp04_accelerated_estimation.run import Case, identities, metric, objective, original_initial
from ..exp06_learned_motion_update.run import proposal, step
from .fast_lookup import TiledFusedLikelihood
from .fused_pilot import WideMass
from .likelihood import BACKGROUND, MassModel, interp_optimize, reference_table
from .validate import HERE, SEED, save

POSES=("rx_plus5","combined_1","tz_plus5")
REPEATS=(1,2,3)
METHODS=("exact_sparse","local_fisher_3","tiled_fused_interpolated","tiled_fused_few_step")


def main():
    stage=json.loads((HERE/"tiled_fused_complete.json").read_text())
    for name,status in stage.items():
        if not (status["kernel_pass"] and status["quartic_mass_pass"]):
            continue
        case=Case(name)
        ref=case.refs(0.)[0]["R1"]
        s=case.scanner
        with (exp3.HERE/"results"/"shards"/name/"motion_estimation.csv").open() as f:
            archive={(r["pose"],r["background_fraction"],int(r["repeat"])):r for r in csv.DictReader(f)
                     if r["method"]=="B2_OSEM" and r["reference"]=="R1" and r["target"]=="300000"}
        t=clock()
        _,distribution,_=s.full(ref["image"],distribution=True)
        fisher=proposal(case,ref,distribution,16000)
        fisher_setup=clock()-t+ref["common_s"]
        del distribution
        t=clock()
        table=reference_table(case,ref,True)
        mass=WideMass(MassModel(case,ref,table,np.random.default_rng(SEED+22)),case,ref,record=False)
        table_setup=clock()-t+ref["common_s"]
        for bg in (0.,BACKGROUND):
            for pose in POSES:
                for obs in case.observations(pose,[(300000,i) for i in REPEATS],bg,"test"):
                    t=clock()
                    initial=original_initial(case,ref,obs)["jacobian"]
                    initialization=clock()-t
                    for method in METHODS:
                        t=clock()
                        if method.startswith("tiled"):
                            ob=TiledFusedLikelihood(case,ref,table,mass,obs)
                            x,ok=interp_optimize(ob,initial,method.endswith("_few_step"))
                            setup=table_setup
                            calls=ob.calls
                        elif method=="exact_sparse":
                            ob=objective(case,ref,obs)
                            result=fit(ob,initial,"analytic",budget=85,reuse_initial=True)
                            x,ok=result["x"],result["finite"]
                            setup=ref["common_s"]
                            calls=ob.warp_calls
                        else:
                            ob=objective(case,ref,obs)
                            x=initial.copy()
                            ok=True
                            for _ in range(3):
                                _,g,h,*_=step(case,ref,ob,x,fisher)
                                if g is None:
                                    ok=False
                                    break
                                x=np.clip(x-.75*np.linalg.solve(h,g),-18.,18.)
                            setup=fisher_setup
                            calls=ob.warp_calls
                        elapsed=clock()-t+initialization
                        save("matched_300k_extension",[dict(**identities(obs),method=method,finite=ok,
                             **metric(x if ok else np.full(6,np.nan),obs["gt"],case.points),
                             runtime_s=elapsed,reference_setup_s=setup,calls=calls)])
                    previous=archive[(pose,str(bg),obs["repeat"])]
                    assert int(previous["seed"])==obs["seed"]
                    keys=("translation_error_mm","rotation_geodesic_deg","tre_mm",
                          "error_tx","error_ty","error_tz","error_rx","error_ry","error_rz")
                    save("matched_300k_extension",[dict(**identities(obs),method="archived_osem_registration",
                         finite=previous["finite"],**{k:previous[k] for k in keys},
                         runtime_s=previous["end_to_end_s"],reference_setup_s=previous["reference_common_s"],
                         calls=previous["forward_projection_calls"])])
        print(name,"matched 300k confirmation complete",flush=True)
        del case,ref,table,mass
        cp.get_default_memory_pool().free_all_blocks()
    write_json(HERE/"confirm_complete.json",dict(poses=POSES,repeats=REPEATS,expected_observations=36))


if __name__=="__main__":
    main()

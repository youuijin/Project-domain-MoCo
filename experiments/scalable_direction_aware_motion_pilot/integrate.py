"""Train the Pilot 3 direction objective with the exact antisymmetric SE(3) head."""
import argparse
import torch

from ..contrastive_projection_representation_pilot.learn import Data
from ..direction_aware_geometric_motion_pilot.learn import Rates, train
from .common import CKPT, CONFIG


def train_save(rates, label, seed, steps, trainer=train):
    destination = CKPT / f"{label}_{seed}.pt"
    if destination.exists():
        return
    state = trainer(rates,seed,objective="A3",kind="antisymmetric",control="C2",steps=steps,
                    weight=CONFIG["direction_weight"])
    temp = destination.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(destination)
    print(label, seed, steps, round(state["training_s"], 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    assert torch.cuda.device_count() == 1
    CKPT.mkdir(parents=True, exist_ok=True)
    rates = Rates(Data("cuda:0"), expand=512)
    plans = [("A4_fixed", CONFIG["matched_steps"])]
    if not args.matched_only:
        plans.append(("A4_scaled", CONFIG["scaled_512_steps"]))
    for label, steps in plans:
        for seed in CONFIG["seeds"]:
            train_save(rates, label, seed, steps)


if __name__ == "__main__":
    main()

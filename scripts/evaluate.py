"""
Evaluate a checkpoint saved by scripts/train.py: nRMSE and vRMSE of one-step predictions, and of autoregressive
rollouts of each length in eval.rollout_steps (vRMSE also over each of the eval.vrmse_time_windows of predicted
steps that the rollout contains).
The model and dataset are built from the config stored in the checkpoint; key=value arguments override it.

    python scripts/evaluate.py /path/to/<run_name>.pt                 # test split or held-out trajectories
    python scripts/evaluate.py /path/to/<run_name>.pt --mode rollout "eval.rollout_steps=[6,11,21]"
    python scripts/evaluate.py /path/to/<run_name>.pt --split val dataset.path=/other/copy.hdf5 train.batch_size=32

The scores are printed and written next to the checkpoint, to <run_name>_<split>_metrics.json.
"""
import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import torch
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import ConfigKeyError
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root, for the imports below

from loglo_fno.metrics import evaluate
from loglo_fno.training import build_dataset, build_model, num_initial_states


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--mode", choices=["one_step", "rollout", "both"], default="both")
    parser.add_argument("--split", choices=["val", "test"], default=None,
                        help="default: test if the dataset has a test split, else val")
    parser.add_argument("overrides", nargs="*",
                        help="config overrides, e.g. eval.rollout_steps=[6,11] train.batch_size=32")
    args = parser.parse_intermixed_args()   # parse_args rejects overrides after an option in older Python versions

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint_cfg = OmegaConf.create(checkpoint["config"])
    OmegaConf.set_struct(checkpoint_cfg, True)   # the overrides can only change settings that exist
    try:
        cfg = cast(DictConfig, OmegaConf.merge(checkpoint_cfg, OmegaConf.from_dotlist(args.overrides)))
    except ConfigKeyError as error:
        parser.error(f"the config of the checkpoint has no setting {error.full_key!r}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")  # as in training
    split = args.split or ("test" if cfg.dataset.get("test_split") else "val")

    model = build_model(cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    def evaluate_on(rollout_steps: int | None = None,
                    vrmse_time_windows: Sequence[tuple[int, int]] = ()) -> dict[str, float | int]:
        dataset = build_dataset(cfg, split, rollout_steps)
        if dataset is None:
            raise ValueError(f"{cfg.dataset.name} has no {split} split")
        loader = DataLoader(dataset, batch_size=cfg.train.batch_size, shuffle=False,
                            num_workers=cfg.train.num_workers, pin_memory=True)
        scores = evaluate(model, loader, device, vrmse_time_windows)
        label = "one step" if rollout_steps is None else f"rollout of {rollout_steps} states"
        print(f"{label}, {len(dataset)} samples: " + ", ".join(f"{name} {value:.6g}" for name, value in scores.items()),
              flush=True)
        return {"num_samples": len(dataset), **scores}

    print(f"{args.checkpoint.name} (epoch {checkpoint['epoch']}), {cfg.dataset.name} {split} split", flush=True)
    results = {"checkpoint": str(args.checkpoint), "epoch": checkpoint["epoch"], "split": split}
    if args.mode in ("one_step", "both"):
        results["one_step"] = evaluate_on()
    if args.mode in ("rollout", "both"):
        windows = [tuple(window) for window in OmegaConf.select(cfg, "eval.vrmse_time_windows", default=[])]
        results["rollout"] = {}
        for steps in OmegaConf.select(cfg, "eval.rollout_steps", default=[]):
            # windows are evaluated on the rollouts long enough to contain them
            num_predicted = steps - num_initial_states(cfg)
            for first, last in windows:
                if last > num_predicted:
                    print(f"rollout of {steps} states: vRMSE[{first}:{last}] is skipped, since it exceeds the "
                          f"predicted steps 1..{num_predicted}", flush=True)
            results["rollout"][str(steps)] = evaluate_on(steps, [w for w in windows if w[1] <= num_predicted])

    output = args.checkpoint.with_name(f"{args.checkpoint.stem}_{split}_metrics.json")
    output.write_text(json.dumps(results, indent=2))
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()

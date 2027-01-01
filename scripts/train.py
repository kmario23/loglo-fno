"""
Train LOGLO-FNO on one of the datasets in configs/dataset/, with the settings in configs/train.yaml.

    python scripts/train.py                      # cns_turb2d, the default dataset
    python scripts/train.py dataset=trl3d
    python scripts/train.py dataset=kflow2d optim.lr=1e-3 model.modes=32 wandb.enabled=true
"""
import os
import sys
from pathlib import Path

# Let PyTorch's GPU memory cache grow in place instead of in fixed blocks: near the GPU's memory limit (e.g. kflow2d
# uses ~66 GB of 80 GB), fixed blocks fragment and allocations fail and get retried. Set before torch is imported.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root, for the imports below

from loglo_fno.training import run_training


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    run_training(cfg)


if __name__ == "__main__":
    main()

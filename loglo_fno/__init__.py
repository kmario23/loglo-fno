"""
LOGLO-FNO: local and global Fourier neural operator (arXiv:2504.04260).

model.py          the LOGLO_FNO model (2D and 3D)
warp_spectral.py  Warp kernels for the spectral convs (model.use_warp=true)
datasets.py       one-step and autoregressive datasets: CNS 2D turbulence and Diffusion-Reaction 2D (PDEBench),
                  Kolmogorov flow 2D, Wave-Gauss 2D and CE-RP 2D (Poseidon), turbulent radiative layer 3D (The Well)
losses.py         training losses
metrics.py        nRMSE and vRMSE of one-step predictions and autoregressive rollouts
training.py       one-step and autoregressive training (run through scripts/train.py)
utils.py          seeding, parameter counting, high-frequency input noise, GPU memory tracking
"""

# Setting up the environment

You need Python 3.9 or newer with torch (the CPU version is fine), numpy, scipy, pandas,
matplotlib and pyyaml. Run everything from the project folder, the scripts import each
other by name.

## Nix + direnv (what I use)

`flake.nix` gives a shell with Python 3, numpy, scipy, pandas, matplotlib and pyyaml from
nixpkgs. torch is deliberately not taken from nixpkgs: the build is several GB in
`/nix/store` and it filled up my root disk. Instead the shell creates a `.venv` in the
project folder and pip installs the CPU wheel (about 200 MB) the first time.

```bash
direnv allow        # or: nix develop
python pinn.py
```

Needs flakes enabled and the direnv hook in your shell. The first load downloads nixpkgs
and torch, so give it a few minutes.

## pip

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy scipy pandas matplotlib pyyaml
```

## conda

```bash
conda create -n pinn python=3.11
conda activate pinn
conda install pytorch cpuonly -c pytorch
conda install numpy scipy pandas matplotlib pyyaml
```

## GPU

`pinn.py` uses CUDA if torch finds a GPU. In the flake, change the index url in the
`pip install` line to the CUDA build that matches your driver (see
https://pytorch.org/get-started/locally/). To force the CPU anyway:
`CUDA_VISIBLE_DEVICES="" python pinn.py`.

## Small problems

- No display (ssh, server): `MPLBACKEND=Agg python pinn.py`, the figures just do not open.
- `No module named ...` for one of the project files: you are not in the project folder.
- Disk full on a Nix system: `nix-collect-garbage`, and keep torch out of the Nix store as
  described above.

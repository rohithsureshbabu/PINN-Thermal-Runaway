{
  description = "PINN for battery thermal runaway";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };

        # Small scientific packages come from Nix. PyTorch is deliberately NOT
        # taken from nixpkgs: its closure is several GB and lands in /nix/store.
        # It is installed into a project-local .venv from the CPU wheel instead.
        python = pkgs.python3.withPackages (ps: with ps; [
          numpy
          scipy
          pandas
          matplotlib
          pyyaml
        ]);
      in
      {
        devShells.default = pkgs.mkShell {
          buildInputs = [ python pkgs.git ];

          shellHook = ''
            # pip wheels on NixOS need these shared libraries at runtime
            export LD_LIBRARY_PATH=${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ]}:$LD_LIBRARY_PATH

            # keep the venv and all pip downloads inside the project folder
            export PIP_CACHE_DIR="$PWD/.venv-cache"
            export TMPDIR="$PWD/.venv-cache/tmp"
            mkdir -p "$TMPDIR"

            if [ ! -d .venv ]; then
              python -m venv --system-site-packages .venv
            fi
            source .venv/bin/activate

            if ! python -c "import torch" 2>/dev/null; then
              echo "Installing CPU-only PyTorch into .venv (one-time, ~200 MB)..."
              pip install torch --index-url https://download.pytorch.org/whl/cpu
            fi

            echo "Python: $(python --version) | PyTorch: $(python -c 'import torch; print(torch.__version__)')"
            echo "Run the model with: python pinn.py"
          '';
        };
      }
    );
}

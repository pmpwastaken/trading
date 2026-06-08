{
  description = "Advanced Trading Environment with Image Rendering";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-24.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };

        # Libraries for Plotly, SciPy, and Kaleido rendering
        libPath = with pkgs; lib.makeLibraryPath [
          stdenv.cc.cc.lib
          zlib
          glib
          libGL
          xorg.libX11
          ta-lib
          expat
          nss
          nspr
          fontconfig
        ];
      in {
        devShells.default = pkgs.mkShell {
          buildInputs = with pkgs; [
            python312
            python312Packages.pip
            python312Packages.virtualenv

            # Core trading packages natively in the Flake
            python312Packages.pandas
            python312Packages.scipy
            python312Packages.plotly
            python312Packages.yfinance

            git
            ta-lib     # The C-library (strictly required for Python wrapper)
            gcc
            ruff
          ];

          shellHook = ''
            # 1. SAFE APPEND: Allow host binaries (like Nix) to use system libraries first
            export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:${libPath}"
            # Clean up any leading colon if LD_LIBRARY_PATH was previously empty
            export LD_LIBRARY_PATH="''${LD_LIBRARY_PATH#:}"

            export TA_INCLUDE_PATH="${pkgs.ta-lib}/include"
            export TA_LIBRARY_PATH="${pkgs.ta-lib}/lib"

            # Create the virtualenv with system site packages enabled.
            if [ ! -d ".venv" ]; then
              echo "Creating virtual environment with system packages..."
              python -m venv --system-site-packages .venv
            fi
            source .venv/bin/activate

            # Self-repair ruff binary
            if [ -f ".venv/bin/ruff" ]; then
              ln -sf ${pkgs.ruff}/bin/ruff .venv/bin/ruff
            fi

            echo "📈 Advanced Trading Environment Ready!"
          '';
        };
      });
}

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

        # Added expat, nss, nspr, and fontconfig for Kaleido image rendering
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
            python312Packages.scipy
            git
            ta-lib
            gcc
            ruff
          ];

          shellHook = ''
            export LD_LIBRARY_PATH="${libPath}:$LD_LIBRARY_PATH"
            export TA_INCLUDE_PATH="${pkgs.ta-lib}/include"
            export TA_LIBRARY_PATH="${pkgs.ta-lib}/lib"

            if [ ! -d ".venv" ]; then
              python -m venv .venv
            fi
            source .venv/bin/activate

            if [ -f ".venv/bin/ruff" ]; then
              ln -sf ${pkgs.ruff}/bin/ruff .venv/bin/ruff
            fi
          '';
        };
      });
}

{
  description = "play-probe: deterministic automated game probing and invariant testing";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs?ref=nixos-unstable";
    flake-parts = {
      url = "github:hercules-ci/flake-parts";
      inputs.nixpkgs-lib.follows = "nixpkgs";
    };
    devshell = {
      url = "github:numtide/devshell";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    inputs@{ flake-parts, ... }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      imports = [ inputs.devshell.flakeModule ];
      systems = [ "x86_64-linux" ];

      perSystem =
        { pkgs, ... }:
        let
          rustToolchain =
            (inputs.rust-overlay.lib.mkRustBin { } pkgs).fromRustupToolchainFile
              ./rust-toolchain.toml;
        in
        {
          formatter = pkgs.nixfmt;
          devshells.default.packages = [
            pkgs.ast-grep
            pkgs.nixfmt
            pkgs.stdenv.cc
            rustToolchain
          ];
        };
    };
}

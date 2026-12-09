# play-probe

Deterministic automated game probing, balance campaigns, and invariant checking.

Inspired by Antithesis-style simulation testing (`always` / `sometimes` assertions, seeded deterministic replay) and built to sit cleanly beside `bevy-bombadil` without depending on Bevy.

## Workspace

- `crates/core` (`play-probe-core`): `Environment` trait, seeded PRNG, `always` / `sometimes` assertion tracking, trace recording, and campaign runner.
- `crates/policies` (`play-probe-policies`): `Policy` trait with `RandomPolicy`, `CoverageGuidedPolicy`, `MctsPolicy`, and `DecisionModelPolicy`.

## Checks

```sh
nix develop -c cargo test --workspace
nix develop -c cargo fmt --all --check
nix develop -c cargo clippy --workspace --all-targets -- -D warnings
```

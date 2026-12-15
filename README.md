# play-probe

Deterministic automated game probing, balance campaigns, and invariant checking.

Inspired by Antithesis-style simulation testing (`always` / `sometimes` assertions, seeded deterministic replay) and built to sit cleanly beside `bevy-bombadil` without depending on Bevy.

## Workspace

- `crates/core` (`play-probe-core`): `Environment` trait, seeded PRNG, `always` / `sometimes` assertion tracking, trace recording, and campaign runner.
- `crates/policies` (`play-probe-policies`): `RandomPolicy`, normalized UCT `MctsPolicy`, and `ActionPrior` / PUCT `GuidedMctsPolicy`.
- `crates/jev` (`play-probe-jev`): opt-in TypeSafe System One (Jev) policy, PUCT prior with `state_hash` caching, and optional `async` concurrent campaign runner.

## Policy training

Use `play_probe_policies::evolution::Evolution::train` with an optional starting
weight array and a deterministic fitness function. Higher scores win. Each
candidate should play the same training seeds, with fresh state per episode.
The optimizer retains the top quarter, adds a fresh random candidate, and
mutates survivors. The first history entry is the best initial candidate.

Use weights as policy parameters or pass them to `evolution::choose` to rank
one feature row per legal action. Supply only observations available at decision
time. Save the final weights with the adapter's feature schema and test on
separate seeds after training. See `crates/policies/tests/properties.rs` for a
small example that produces the same result with one or three workers.

For progressively harder scenarios, pass an ordered sequence of tasks to
`Evolution::curriculum`. Each stage uses a new deterministic population and
retests the previous champion on the new objective. The checkpoint callback
receives the task and its generation history. Keep each stage's weights if
later tasks might trade earlier abilities for new ones.

For a mastery gate, use `Evolution::adaptive` for each task. The evaluator
receives `Split::Training(generation)` or `Split::Validation` and returns
fitness and a behavior key. Rotate the training samples each generation and
use a fixed, disjoint validation set. Training nominates one candidate per
behavior. Validation selects the archive and determines when to stop. Advance
only when `mastered` is true. Keep a third test set out of this loop.

For a frozen challenger, feed each matched pair of higher-is-better integer
scores to `play_probe_core::PairedScores::record`. Use independent seeds,
not the ones used for tuning. `improves_at_five_percent` requires positive
net gain and a one-sided exact sign test on up to 120 non-tied pairs. Larger
samples return `None`. Keep a separate audit set for reporting.

## Checks

```sh
nix develop -c cargo test --workspace
nix develop -c cargo fmt --all --check
nix develop -c cargo clippy --workspace --all-targets -- -D warnings
```

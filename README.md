# play-probe

Deterministic automated game probing, balance campaigns, and invariant checking.

Inspired by Antithesis-style simulation testing (`always` / `sometimes` assertions, seeded deterministic replay) and built to sit cleanly beside `bevy-bombadil` without depending on Bevy.

## Workspace

- `crates/play-probe` (`play-probe`): public facade re-exporting core and policies, optional headless `bevy` adapter (`--features bevy`), and shared `cli` runner + `play-probe` wrapper binary (`--features cli`).
- `crates/core` (`play-probe-core`): `Environment` trait, seeded PRNG, `always` / `sometimes` assertion tracking, trace recording, and campaign runner (no Bevy dependency).
- `crates/policies` (`play-probe-policies`): `RandomPolicy`, normalized UCT `MctsPolicy`, and `ActionPrior` / PUCT `GuidedMctsPolicy`.
- `crates/jev` (`play-probe-jev`): opt-in TypeSafe System One (Jev) policy, PUCT prior with menu-aware caching, and optional `async` concurrent campaign runner.

## Quickstart (Bevy + CLI)

Implement `play_probe::bevy::BevyGame` in a game-owned probe target and call `play_probe::cli::run_bevy_cli` from `main()` (see [crates/play-probe/examples/closed_door.rs](crates/play-probe/examples/closed_door.rs) for a complete ~60-line adapter).

Run a seeded campaign against the standalone example:

```sh
cargo run -p play-probe --features bevy,cli --example closed_door -- \
  run --seed 0 --episodes 16 --max-steps 32 --out /tmp/closed-door-run
```

Replay and minimize a failing trace (preserves the original trace and writes `<trace>.minimized.json`):

```sh
cargo run -p play-probe --features bevy,cli --example closed_door -- \
  replay /tmp/closed-door-run/traces/seed-1.json --minimize
```

Run Antithesis-style parallel archive-and-branch exploration on a multi-stage key-door-boss dungeon (no GPU or RL required), warm-start across commits with `--corpus` and `--duration`, enable snapshot-accelerated guided lookahead (`--lookahead`), gate regressions with `diff`, batch-replay a regression directory, query episodes offline, and localize failing decisions with `--blame`:

```sh
cargo run -p play-probe --features bevy,cli --example key_door_dungeon -- \
  explore --seed 0 --episodes 8 --max-steps 80 --branches 192 --branch-steps 32 \
  --wave-size 16 --max-hold 8 --lookahead 4 --lookahead-horizon 2 --lookahead-pct 30 \
  --fault-bits 0x3 --workers 4 --out /tmp/dungeon-explore

cargo run -p play-probe --features bevy,cli --example key_door_dungeon -- \
  explore --corpus /tmp/dungeon-explore --duration 5s --workers 4 --out /tmp/dungeon-next

cargo run -p play-probe --features cli --bin play-probe -- \
  diff --root /tmp/dungeon-next --baseline /tmp/dungeon-explore

cargo run -p play-probe --features bevy,cli --example key_door_dungeon -- \
  replay /tmp/dungeon-explore/traces

cargo run -p play-probe --features cli --bin play-probe -- \
  query --root /tmp/dungeon-explore --has adjacent_to_live_boss --without never_bypass_live_boss

cargo run -p play-probe --features bevy,cli --example key_door_dungeon -- \
  inspect /tmp/dungeon-explore/traces/seed-6.json --at 57 --try-action 4 --blame
```

Adapters can optionally implement five zero-boilerplate hooks on `Environment` / `BevyGame`:
- `coverage_cell` for domain-specific archive buckets (room ID, phase, quantized position) — otherwise `explore` automatically keys cells by reached `sometimes` milestones and quantized score.
- `reset` / `reset_app` to reuse an already-constructed Bevy `App` across branches and corpus replays without rebuilding plugins and schedules.
- `BevySnapshotGame` / `Snapshot` (with `run_bevy_snapshot_cli` / `run_snapshot_cli`) for O(1) in-memory rewinds instead of replaying long prefixes from tick zero, accelerating archive branching, `--lookahead` rollouts, multi-stage `--minimize`/`--triage` shrinking, and counterfactual `--blame`.
- `action_family` for automatic Swarm action-family masking, scheduled alongside sticky hold lengths and lookahead horizons by a wave-level UCB1 strategy bandit.
- `build_with_faults` / `from_seed_with_faults`, `fault_catalog` (`FaultSpec::static_fault` / `FaultSpec::dynamic_fault`), and `set_fault_mask` (with `--fault-bits all|dynamic|<names>|0x...` and `--dynamic-fault-bits`) for named deterministic fault injection and mid-run nemesis chaos schedules. Paired with numeric/boolean guidance (`always_lt`/`lte`/`gt`/`gte`, `sometimes_lt`/`lte`/`gt`/`gte`, `sometimes_all`, `always_some`, `maximize`, `minimize`), temporal liveness and monotonicity assertions (`always_within`, `never_stuck`, `never_reverts`, `always_non_decreasing`), automatic bug-signature bucketing and `--triage` (fault-mask stripping, chunk deletion, canonical action simplification, and `--blame`), non-failing `assertions.event(...)` telemetry, and named failure-cause correlation clues (`fault:<name>`) in `summary.json` and the dashboard.

Or invoke any configured Cargo target through the thin `play-probe` wrapper:

```sh
cargo run -p play-probe --features cli --bin play-probe -- \
  --package play-probe --features bevy,cli --example closed_door \
  run --seed 0 --episodes 16 --out /tmp/closed-door-run
```

### CI exit codes

| Code | Meaning |
| --- | --- |
| `0` | All assertions passed (or a previously failing trace now passes after a fix) |
| `1` | One or more `always` assertions failed (or a failing trace reproduced) |
| `2` | Replay diverged from the recorded trace (illegal action or state hash mismatch) |
| `3` | Runner or input error (bad arguments, unreadable/incompatible trace, I/O error) |

## Swarm campaigns

Implement `play_probe_core::swarm::Families` for the adapter. Return a u64
bitset of required families for each action. Zero keeps an action mandatory,
so tag a legal fallback (such as wait) with zero in every nonterminal menu.
With no fallback a completely filtered menu produces `NoActions`. The wrapper
never re-enables a forbidden action. Use stable family bits across states.

In `run_campaign_parallel_with` start each episode with
`Swarm::new(start(seed), seed, schedule)`. Serialize the schedule with the
trace and keep the family mapping. `Mix::Half` samples each family at 50%,
`Meta` samples a common inclusion probability before sampling the families,
`Fixed(bits)` reproduces a specific subset and `All` is the control. An optional
nonzero period resamples every N policy decisions. Sampling is independent
of policy RNG. The state hash remains the underlying simulation hash.

Use random, MCTS, guided MCTS or Jev directly on the wrapper. Search requires
a cloneable environment. Use `MenuPolicy(policy)` for a learned or heuristic
policy that scores only the supplied menu, or `MenuPolicy(prior)` inside guided
search. Do not wrap the search itself, which would bypass rollout restrictions.
Jev cache keys include the environment type, instructions, state hash and
ordered action labels. Give distinct actions distinct labels and share a cache
only within one model. Replay recorded actions rather than rerunning inference.

## Discovery

Record fixed-mask episodes with `discovery::Archive::record` in seed order.
Save the full traces separately alongside the archive, keyed by seed and mask.
Use one archive per policy and scenario. Each marker counts episodes rather
than ticks and keeps the earliest observed decision, breaking ties by seed
and mask. The index points to the complete outcome, failure names and trace.
Call `allocate(families, seed, slot)` with a consecutive slot number to reserve
one in four slots for fresh masks. Other slots mutate a witness for a marker
sampled inversely to its frequency. Freeze the archive during parallel batches.

Use `contrast` on matched episodes differing in one family to count markers
seen only with that family enabled or disabled. These counts are descriptive.
Before spending an inference request, use `verified_prefix` with the archived
schedule and a deterministic constructor. It checks the original actions and
final hash before rebuilding the decision state. Record the alternative actions
and simulate the continuation, rather than treating a recommendation as proof.

To search a simulator that cannot be cloned, pass a deterministic prefix
constructor to `MctsPolicy::select_from`. Supply only alternative root actions
and a rollout score, then evaluate the selected action to the episode limit
using the original policy. Count simulator rebuilds as part of the cost.
For failures with a specific signature, `minimize_failure` tries bounded
subsequence deletions. The callback must reject illegal actions and different
failure signatures. The result is the shortest reproduction found within
the budget, not a proof of minimality.

## Hierarchical decisions

Use `play_probe_policies::Hierarchy::new(interval, plan, act)` to select a
strategy on the first decision and hold it for a nonzero number of decisions.
The planner receives the environment, legal menu and RNG. The executor gets
the strategy and those same inputs refreshed at each step. The runner clears
the held strategy at episode boundaries. Keep any other planner state local
to the episode. Use a separate planner RNG if planning must not perturb a
stochastic executor. For optional live planning, `JevPolicy::strategy` accepts
a state and strategy labels and shares the policy request budget. Handle
exhaustion and service errors explicitly. Log strategy changes and actions
so replay does not require the model.

## Selecting strategies and investigation methods

Use `evolution::Decision<F, K>` for a matched observation and K measured
utilities. `Selector::fit` evolves a linear head per option over those rows.
The first feature must be a positive intercept. Pass F × K as the flat weight
count. Store the learned matrix with the ordered feature and option names.
At inference, `select` only takes live features. Keep related decisions on
the same side of a seed split. If a second selector routes to the first,
train that router on different seeds from those used to fit the first model.
Use a third group to compare both against fixed choices. Account for work in
utility when alternatives include search rather than just one execution.

For a state-dependent sequence, run the selector again at each hierarchy
boundary on the resulting state. Evaluate the whole continuation, not the
sum of independent intervention scores. For optional teaching, simulate the
teacher and incumbent from the same state with identical continuation rules.
`Decision::verified_preference` returns an additional pairwise row only for
a strict improvement, leaving untested options neutral. Keep the proposal,
scores and replay for auditing. Never teach from evaluation seeds.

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

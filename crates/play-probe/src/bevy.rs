//! Optional Bevy integration for `play-probe`.
//!
//! Keeps each Bevy [`App`] on its owning thread, uses the game's own schedule
//! and command path, and never infers game rules or hashes arbitrary ECS state.

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::marker::PhantomData;

use bevy::app::App;
use bevy::ecs::world::World;
use play_probe_core::{
    Assertions, CampaignConfig, CampaignReport, Environment, Outcome, Policy, PropertyKind, Trace,
    replay_trace, run_campaign, shrink_trace,
};

/// Game-supplied hooks that connect a headless Bevy [`App`] to `play-probe`.
pub trait BevyGame: Sized {
    type Action: Clone + Debug;

    /// Build a fresh, seeded headless Bevy [`App`] on the current thread.
    fn build_app(seed: u64) -> App;

    /// Append the legal actions for the current world state into `out`.
    fn legal_actions(world: &World, out: &mut Vec<Self::Action>);

    /// Submit `action` through the game's normal command/input path.
    fn submit_action(world: &mut World, action: &Self::Action);

    /// Advance the simulation by one decision step.
    ///
    /// Defaults to `app.update()`. Override to step a fixed schedule directly
    /// (for example, `app.world_mut().run_schedule(FixedUpdate)`).
    fn step_app(app: &mut App) {
        app.update();
    }

    /// Return `true` when the episode has ended.
    fn is_terminal(world: &World) -> bool;

    /// Check `always` invariants and `sometimes` reachability on the current world.
    fn check(world: &World, assertions: &mut Assertions);

    /// Optional scalar score for search policies and campaign reporting.
    fn score(_world: &World) -> f64 {
        0.0
    }

    /// Optional explicit state hash for replay verification.
    ///
    /// Defaults to `0`. Supply a deterministic hash of your simulation state
    /// when you want replay verification to detect divergence.
    fn state_hash(_world: &World) -> u64 {
        0
    }

    /// Optional terminal outcome classification.
    fn outcome(_world: &World) -> Outcome {
        Outcome::Terminal
    }

    /// Optional per-episode metrics.
    fn metrics(_world: &World) -> BTreeMap<String, f64> {
        BTreeMap::new()
    }

    /// Optional human-readable end reason.
    fn end_reason(_world: &World) -> Option<String> {
        None
    }
}

/// [`Environment`] adapter that owns a single headless Bevy [`App`] on the
/// current thread.
pub struct BevyEnv<G: BevyGame> {
    app: App,
    _marker: PhantomData<G>,
}

impl<G: BevyGame> BevyEnv<G> {
    pub fn world(&self) -> &World {
        self.app.world()
    }

    pub fn world_mut(&mut self) -> &mut World {
        self.app.world_mut()
    }

    pub fn app(&self) -> &App {
        &self.app
    }

    pub fn app_mut(&mut self) -> &mut App {
        &mut self.app
    }
}

impl<G: BevyGame> Environment for BevyEnv<G> {
    type Action = G::Action;

    fn from_seed(seed: u64) -> Self {
        Self {
            app: G::build_app(seed),
            _marker: PhantomData,
        }
    }

    fn legal_actions(&self, out: &mut Vec<Self::Action>) {
        G::legal_actions(self.app.world(), out);
    }

    fn step(&mut self, action: &Self::Action) {
        G::submit_action(self.app.world_mut(), action);
        G::step_app(&mut self.app);
    }

    fn is_terminal(&self) -> bool {
        G::is_terminal(self.app.world())
    }

    fn score(&self) -> f64 {
        G::score(self.app.world())
    }

    fn state_hash(&self) -> u64 {
        G::state_hash(self.app.world())
    }

    fn outcome(&self) -> Outcome {
        G::outcome(self.app.world())
    }

    fn metrics(&self) -> BTreeMap<String, f64> {
        G::metrics(self.app.world())
    }

    fn end_reason(&self) -> Option<String> {
        G::end_reason(self.app.world())
    }
}

/// Result of replaying a recorded action trace against a [`BevyGame`].
#[derive(Clone, Debug)]
pub struct ReplayResult<A> {
    pub trace: Trace<A>,
    pub failed: bool,
    pub final_hash: u64,
}

/// Thin runner that wires a [`BevyGame`] into `play-probe-core`'s campaign,
/// replay, and shrinking functions.
pub struct BevyProbe<G: BevyGame> {
    config: CampaignConfig,
    _marker: PhantomData<G>,
}

impl<G: BevyGame> BevyProbe<G> {
    pub fn new(config: CampaignConfig) -> Self {
        Self {
            config,
            _marker: PhantomData,
        }
    }

    pub fn run<P: Policy<BevyEnv<G>>>(&self, policy: &mut P) -> CampaignReport<G::Action> {
        run_campaign::<BevyEnv<G>, P, _>(&self.config, policy, |env, assertions| {
            G::check(env.world(), assertions);
        })
    }

    pub fn replay(seed: u64, actions: &[G::Action]) -> ReplayResult<G::Action> {
        let mut env = BevyEnv::<G>::from_seed(seed);
        let mut assertions = Assertions::default();
        let mut executed = Vec::with_capacity(actions.len());

        let has_always_failure = |a: &Assertions| {
            a.properties()
                .values()
                .any(|s| s.kind == PropertyKind::Always && s.failed_count > 0)
        };

        G::check(env.world(), &mut assertions);
        for action in actions {
            if env.is_terminal() {
                break;
            }
            env.step(action);
            executed.push(action.clone());
            assertions.at_step(executed.len());
            G::check(env.world(), &mut assertions);
            if has_always_failure(&assertions) {
                break;
            }
        }

        let failed = has_always_failure(&assertions);
        let steps = executed.len();
        ReplayResult {
            trace: Trace {
                seed,
                actions: executed,
                terminal_score: env.score(),
                steps,
            },
            failed,
            final_hash: env.state_hash(),
        }
    }

    pub fn shrink(trace: &Trace<G::Action>, max_attempts: usize) -> Trace<G::Action> {
        let mut check = |env: &BevyEnv<G>, assertions: &mut Assertions| {
            G::check(env.world(), assertions);
        };
        shrink_trace::<BevyEnv<G>, _>(trace, max_attempts, &mut check)
    }

    /// Replays using `play_probe_core::replay_trace` directly.
    pub fn replay_core(seed: u64, actions: &[G::Action]) -> (Trace<G::Action>, bool) {
        let mut check = |env: &BevyEnv<G>, assertions: &mut Assertions| {
            G::check(env.world(), assertions);
        };
        replay_trace::<BevyEnv<G>, _>(seed, actions, &mut check)
    }
}

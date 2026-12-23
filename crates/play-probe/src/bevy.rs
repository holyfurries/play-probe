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
    Assertions, CampaignConfig, CampaignReport, Environment, Outcome, Policy, ReplayOutcome, Trace,
    replay_checked, replay_trace, run_campaign, shrink_trace,
};

/// Game-supplied hooks that connect a headless Bevy [`App`] to `play-probe`.
///
/// Implement this on a unit struct for stateless adapters, or on a struct
/// holding per-episode adapter state (such as a cached state hash or counters
/// that should not live inside the game's Bevy `World`).
pub trait BevyGame: Sized {
    type Action: Clone + Debug;

    /// Build a fresh adapter state and seeded headless Bevy [`App`] on the current thread.
    fn build(seed: u64) -> (Self, App);

    /// Append the legal actions for the current world state into `out`.
    fn legal_actions(&self, world: &World, out: &mut Vec<Self::Action>);

    /// Submit `action` through the game's normal command/input path.
    ///
    /// Called by the default [`BevyGame::step`] implementation.
    fn submit_action(&mut self, _world: &mut World, _action: &Self::Action) {}

    /// Advance the simulation by one decision step.
    ///
    /// Called by the default [`BevyGame::step`] implementation. Defaults to
    /// `app.update()`. Override to step a fixed schedule directly (for example,
    /// `app.world_mut().run_schedule(FixedUpdate)`).
    fn step_app(&mut self, app: &mut App) {
        app.update();
    }

    /// Execute one decision step (submit action, advance simulation, and update
    /// any adapter-side state such as a cached simulation hash).
    ///
    /// Override this when a decision spans multiple fixed ticks or needs
    /// `&mut App` / `&mut World` after stepping.
    fn step(&mut self, app: &mut App, action: &Self::Action) {
        self.submit_action(app.world_mut(), action);
        self.step_app(app);
    }

    /// Return `true` when the episode has ended.
    fn is_terminal(&self, world: &World) -> bool;

    /// Check `always` invariants and `sometimes` reachability on the current world.
    fn check(&self, world: &World, assertions: &mut Assertions);

    /// Optional scalar score for search policies and campaign reporting.
    fn score(&self, _world: &World) -> f64 {
        0.0
    }

    /// Optional explicit state hash for replay verification.
    ///
    /// Defaults to `0`. Supply a deterministic hash of your simulation state
    /// when you want replay verification to detect divergence.
    fn state_hash(&self, _world: &World) -> u64 {
        0
    }

    /// Optional terminal outcome classification.
    fn outcome(&self, _world: &World) -> Outcome {
        Outcome::Terminal
    }

    /// Optional per-episode metrics.
    fn metrics(&self, _world: &World) -> BTreeMap<String, f64> {
        BTreeMap::new()
    }

    /// Optional human-readable end reason.
    fn end_reason(&self, _world: &World) -> Option<String> {
        None
    }

    /// Optional coarse state cell for coverage-guided archive exploration
    /// (for example: room ID, boss phase, or quantized spatial bucket).
    fn coverage_cell(&self, _world: &World) -> Option<u64> {
        None
    }
}

/// [`Environment`] adapter that owns a single headless Bevy [`App`] and its
/// per-episode adapter state on the current thread.
pub struct BevyEnv<G: BevyGame> {
    game: G,
    app: App,
}

impl<G: BevyGame> BevyEnv<G> {
    pub fn game(&self) -> &G {
        &self.game
    }

    pub fn game_mut(&mut self) -> &mut G {
        &mut self.game
    }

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

    pub fn check(&self, assertions: &mut Assertions) {
        self.game.check(self.app.world(), assertions);
    }
}

impl<G: BevyGame> Environment for BevyEnv<G> {
    type Action = G::Action;

    fn from_seed(seed: u64) -> Self {
        let (game, app) = G::build(seed);
        Self { game, app }
    }

    fn legal_actions(&self, out: &mut Vec<Self::Action>) {
        self.game.legal_actions(self.app.world(), out);
    }

    fn step(&mut self, action: &Self::Action) {
        self.game.step(&mut self.app, action);
    }

    fn is_terminal(&self) -> bool {
        self.game.is_terminal(self.app.world())
    }

    fn score(&self) -> f64 {
        self.game.score(self.app.world())
    }

    fn state_hash(&self) -> u64 {
        self.game.state_hash(self.app.world())
    }

    fn outcome(&self) -> Outcome {
        self.game.outcome(self.app.world())
    }

    fn metrics(&self) -> BTreeMap<String, f64> {
        self.game.metrics(self.app.world())
    }

    fn end_reason(&self) -> Option<String> {
        self.game.end_reason(self.app.world())
    }

    fn coverage_cell(&self) -> Option<u64> {
        self.game.coverage_cell(self.app.world())
    }
}

/// Optional learning extension for a [`BevyGame`].
///
/// Implement this on your game adapter alongside [`BevyGame`] so
/// `BevyEnv<Self>` automatically implements [`crate::learn::LearnEnv`].
pub trait BevyLearnGame: BevyGame
where
    Self::Action: PartialEq,
{
    fn obs_dim() -> usize;
    fn action_count() -> usize;
    fn action_from_id(id: usize) -> Option<Self::Action>;
    fn observe(&self, world: &World, out: &mut [f32]);

    fn step_reward(&self, world: &World, prev_score: f64) -> f32 {
        (self.score(world) - prev_score) as f32
    }
}

impl<G: BevyLearnGame> crate::learn::LearnEnv for BevyEnv<G>
where
    G::Action: PartialEq,
{
    fn obs_dim() -> usize {
        G::obs_dim()
    }

    fn action_count() -> usize {
        G::action_count()
    }

    fn action_from_id(id: usize) -> Option<Self::Action> {
        G::action_from_id(id)
    }

    fn observe(&self, out: &mut [f32]) {
        self.game.observe(self.app.world(), out);
    }

    fn step_reward(&self, prev_score: f64) -> f32 {
        self.game.step_reward(self.app.world(), prev_score)
    }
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
            env.check(assertions);
        })
    }

    pub fn replay(seed: u64, actions: &[G::Action]) -> ReplayOutcome<G::Action>
    where
        G::Action: PartialEq,
    {
        let mut check = |env: &BevyEnv<G>, assertions: &mut Assertions| {
            env.check(assertions);
        };
        replay_checked::<BevyEnv<G>, _>(seed, actions, &mut check)
    }

    pub fn shrink(trace: &Trace<G::Action>, max_attempts: usize) -> Trace<G::Action> {
        let mut check = |env: &BevyEnv<G>, assertions: &mut Assertions| {
            env.check(assertions);
        };
        shrink_trace::<BevyEnv<G>, _>(trace, max_attempts, &mut check)
    }

    /// Replays using `play_probe_core::replay_trace` directly.
    pub fn replay_core(seed: u64, actions: &[G::Action]) -> (Trace<G::Action>, bool) {
        let mut check = |env: &BevyEnv<G>, assertions: &mut Assertions| {
            env.check(assertions);
        };
        replay_trace::<BevyEnv<G>, _>(seed, actions, &mut check)
    }
}

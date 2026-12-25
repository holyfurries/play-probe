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
    Assertions, CampaignConfig, CampaignReport, Environment, FaultSpec, Outcome, Policy,
    ReplayOutcome, Trace, replay_checked, replay_trace, run_campaign, shrink_trace,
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

    /// Optional fault-injection constructor. Zero means normal fault-free execution.
    fn build_with_faults(seed: u64, _fault_mask: u64) -> (Self, App) {
        Self::build(seed)
    }

    /// Optional catalog of named deterministic fault-injection bits exposed by this adapter.
    fn fault_catalog() -> Vec<FaultSpec> {
        Vec::new()
    }

    /// Optional mid-episode fault-mask update (Antithesis-style nemesis injection).
    /// Return `true` if `fault_mask` was applied live, or `false` (default) if faults are static.
    fn set_fault_mask(&mut self, _world: &mut World, _fault_mask: u64) -> bool {
        false
    }

    /// Optional in-place reset for reusing an already-built headless Bevy `App`
    /// across episodes or exploration branches without rebuilding plugins and
    /// schedules. Return `true` if `app` was reset in place, or `false` (default)
    /// to fall back to [`BevyGame::build_with_faults`].
    fn reset_app(&mut self, _app: &mut App, _seed: u64, _fault_mask: u64) -> bool {
        false
    }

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

    /// Optional Swarm action-family bitset for `action`. Zero marks a mandatory
    /// action that is never masked out during exploration.
    fn action_family(&self, _world: &World, _action: &Self::Action) -> u64 {
        0
    }

    /// Optional parsimony / effort cost for `action` (`0` = simplest / idle).
    /// Lookahead, witness selection, and shrinking prefer lower-cost actions on ties.
    fn action_cost(&self, _world: &World, _action: &Self::Action) -> u32 {
        0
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

    fn from_seed_with_faults(seed: u64, fault_mask: u64) -> Self {
        let (game, app) = G::build_with_faults(seed, fault_mask);
        Self { game, app }
    }

    fn fault_catalog() -> Vec<FaultSpec> {
        G::fault_catalog()
    }

    fn set_fault_mask(&mut self, fault_mask: u64) -> bool {
        self.game.set_fault_mask(self.app.world_mut(), fault_mask)
    }

    fn reset(&mut self, seed: u64, fault_mask: u64) {
        if !self.game.reset_app(&mut self.app, seed, fault_mask) {
            *self = Self::from_seed_with_faults(seed, fault_mask);
        }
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

    fn action_family(&self, action: &Self::Action) -> u64 {
        self.game.action_family(self.app.world(), action)
    }

    fn action_cost(&self, action: &Self::Action) -> u32 {
        self.game.action_cost(self.app.world(), action)
    }
}

/// Optional fast in-memory snapshot/restore extension for a [`BevyGame`].
///
/// Implement this alongside [`BevyGame`] so `BevyEnv<Self>` automatically
/// implements [`play_probe_core::Snapshot`], letting `explore` rewind to
/// archived cells in O(1) without rebuilding the Bevy `App` or replaying
/// long action prefixes from tick 0.
pub trait BevySnapshotGame: BevyGame {
    type Snapshot: Clone + Send + 'static;

    fn save_snapshot(&self, world: &World) -> Self::Snapshot;
    fn restore_snapshot(&mut self, world: &mut World, snapshot: &Self::Snapshot);
}

impl<G: BevySnapshotGame> play_probe_core::Snapshot for BevyEnv<G> {
    type State = G::Snapshot;

    fn save_snapshot(&self) -> Self::State {
        self.game.save_snapshot(self.app.world())
    }

    fn restore_snapshot(&mut self, state: &Self::State) {
        self.game.restore_snapshot(self.app.world_mut(), state);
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

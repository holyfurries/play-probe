//! Public facade for `play-probe`.
//!
//! Re-exports `play-probe-core` and `play-probe-policies`, and provides an
//! optional `bevy` integration behind the `bevy` feature flag.

pub use play_probe_core as core;
pub use play_probe_policies as policies;

pub use play_probe_core::{
    AbComparison, Assertions, CampaignConfig, CampaignReport, DivergenceReport, Environment,
    Episode, EventStats, FaultChange, FaultSpec, GuidanceDirection, GuidanceStats,
    MinimizedFailure, Outcome, PairedScores, Policy, PropertyKind, PropertyStats, ReplayOutcome,
    SeedRng, SimplifiedWitness, Snapshot, TemporalState, Trace, WitnessGoal,
    apply_fault_changes_at_step, compare_campaigns, find_divergence_decision,
    find_divergence_decision_snapshotted, find_divergence_decision_with_schedule,
    minimize_failing_trace, minimize_failing_trace_snapshotted, minimize_failure, replay_checked,
    replay_checked_with_faults, replay_checked_with_schedule, replay_trace, run_campaign,
    run_campaign_parallel, run_campaign_parallel_with, shrink_trace, simplify_witness,
    simplify_witness_snapshotted,
};
pub use play_probe_policies::explore::{
    ArchiveCell, CellKey, CorpusStats, CorpusTrace, DiscoveredMacro, ExploreConfig, ExploreError,
    ExploreReport, GuidanceWitness, MilestoneWitness, StrategyArmStats, StrategyKind, explore,
    explore_snapshotted, explore_snapshotted_with, explore_snapshotted_with_corpus, explore_with,
    explore_with_corpus, verify_reset_equivalence, verify_snapshot_roundtrip,
};
pub use play_probe_policies::{
    ActionPrior, GuidedMctsPolicy, Hierarchy, MctsPolicy, RandomPolicy, SearchProfile,
    StickyRandomPolicy,
};

pub mod learn;

#[cfg(feature = "bevy")]
pub mod bevy;

#[cfg(feature = "cli")]
pub mod cli;

#[cfg(feature = "dashboard")]
pub mod dashboard;

#[cfg(feature = "jev")]
pub use play_probe_jev as jev;

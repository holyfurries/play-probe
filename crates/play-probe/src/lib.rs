//! Public facade for `play-probe`.
//!
//! Re-exports `play-probe-core` and `play-probe-policies`, and provides an
//! optional `bevy` integration behind the `bevy` feature flag.

pub use play_probe_core as core;
pub use play_probe_policies as policies;

pub use play_probe_core::{
    AbComparison, Assertions, CampaignConfig, CampaignReport, Environment, Episode, Outcome,
    PairedScores, Policy, PropertyKind, PropertyStats, ReplayOutcome, SeedRng, Trace,
    compare_campaigns, minimize_failure, replay_checked, replay_trace, run_campaign,
    run_campaign_parallel, run_campaign_parallel_with, shrink_trace,
};
pub use play_probe_policies::explore::{
    ArchiveCell, CellKey, ExploreConfig, ExploreError, ExploreReport, MilestoneWitness, explore,
    explore_with,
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

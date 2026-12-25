//! Shared CLI runner and versioned artifact serialization for game-owned
//! `play-probe` executables.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use play_probe_core::{
    Assertions, CampaignConfig, DivergenceReport, Environment, Episode, FaultChange,
    GuidanceDirection, MinimizedFailure, Outcome, PropertyKind, SimplifiedWitness, Snapshot,
    WitnessGoal, apply_fault_changes_at_step, find_divergence_decision_snapshotted,
    find_divergence_decision_with_schedule, minimize_failing_trace,
    minimize_failing_trace_snapshotted, replay_checked_with_schedule, run_campaign_parallel_with,
    simplify_witness, simplify_witness_snapshotted,
};
use play_probe_policies::explore::{
    CorpusTrace, ExploreConfig, ExploreError, ExploreReport, GuidanceWitness, StrategyArmStats,
    explore_snapshotted_with_corpus, explore_with_corpus,
};
use play_probe_policies::{RandomPolicy, StickyRandomPolicy};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: u32 = 1;

const MAX_FRONTIER_TRACE_FILES: usize = 16;
const MAX_CORRELATION_CLUES: usize = 8;

/// Documented CI exit codes.
pub mod exit_code {
    /// All assertions passed (or a previously failing trace now passes).
    pub const PASS: i32 = 0;
    /// One or more `always` assertions failed (or a failing trace reproduced).
    pub const ASSERTION_FAILED: i32 = 1;
    /// Replay diverged from the recorded trace (illegal action or state hash mismatch).
    pub const REPLAY_DIVERGENCE: i32 = 2;
    /// Runner or input error (bad arguments, unreadable/incompatible trace, I/O error).
    pub const RUNNER_ERROR: i32 = 3;
}

/// Metadata identifying the game and adapter that produced a campaign or trace.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdapterMeta {
    pub game_name: String,
    pub game_version: String,
    pub adapter_version: String,
}

impl AdapterMeta {
    pub fn new(game_name: impl Into<String>, game_version: impl Into<String>) -> Self {
        Self {
            game_name: game_name.into(),
            game_version: game_version.into(),
            adapter_version: "1".to_owned(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub schema_version: u32,
    pub game_name: String,
    pub game_version: String,
    pub adapter_version: String,
    #[serde(default)]
    pub mode: String,
    pub seed_start: u64,
    pub seed_count: u64,
    pub max_steps_per_episode: usize,
}

fn default_one() -> usize {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlameSummary {
    pub failing_step: usize,
    pub critical_step: Option<usize>,
    #[serde(default)]
    pub recorded_action: Option<String>,
    #[serde(default)]
    pub safe_alternative: Option<String>,
    pub safe_alternatives_count: usize,
    pub total_legal_actions: usize,
    pub steps_scanned: usize,
}

/// Serializable fault descriptor persisted in `summary.json` for offline query/dashboard tools.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaultInfo {
    pub bit: u8,
    pub name: String,
    #[serde(default)]
    pub dynamic: bool,
}

/// Build the sorted fault catalog metadata exposed by `E::fault_catalog()`.
pub fn fault_catalog_info<E: Environment>() -> Vec<FaultInfo> {
    let mut out: Vec<FaultInfo> = E::fault_catalog()
        .into_iter()
        .filter(|spec| spec.bit < 64)
        .map(|spec| FaultInfo {
            bit: spec.bit,
            name: spec.name.to_owned(),
            dynamic: spec.dynamic,
        })
        .collect();
    out.sort_by_key(|info| info.bit);
    out.dedup_by_key(|info| info.bit);
    out
}

/// Parse a CLI fault specification into a bitmask.
///
/// Accepts decimal (`6`), hex (`0x3f`), `all`, `dynamic`, or comma-separated
/// fault names / `bit_N` / `fault:<name>` tokens resolved against `catalog`.
pub fn parse_fault_spec_mask(input: &str, catalog: &[FaultInfo]) -> Result<u64, String> {
    let trimmed = input.trim();
    if trimmed.is_empty() || trimmed == "0" {
        return Ok(0);
    }
    if let Ok(raw) = parse_u64_radix(trimmed) {
        return Ok(raw);
    }
    let mut mask = 0_u64;
    for part in trimmed.split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        if let Ok(raw) = parse_u64_radix(token) {
            mask |= raw;
            continue;
        }
        let lower = token.to_ascii_lowercase();
        let norm = lower.strip_prefix("fault:").unwrap_or(&lower);
        if norm == "none" {
            continue;
        }
        if norm == "all" {
            if catalog.is_empty() {
                return Err(
                    "fault spec \"all\" requires an adapter fault_catalog (or pass a hex mask like 0x3f)"
                        .to_owned(),
                );
            }
            for info in catalog {
                if info.bit < 64 {
                    mask |= 1_u64 << info.bit;
                }
            }
            continue;
        }
        if norm == "dynamic" {
            for info in catalog {
                if info.dynamic && info.bit < 64 {
                    mask |= 1_u64 << info.bit;
                }
            }
            continue;
        }
        if let Some(bit_str) = norm.strip_prefix("bit_")
            && let Ok(bit) = bit_str.parse::<u8>()
            && bit < 64
        {
            mask |= 1_u64 << bit;
            continue;
        }
        if let Some(info) = catalog.iter().find(|f| f.name.eq_ignore_ascii_case(norm)) {
            if info.bit < 64 {
                mask |= 1_u64 << info.bit;
            }
            continue;
        }
        let available: Vec<&str> = catalog.iter().map(|f| f.name.as_str()).collect();
        if available.is_empty() {
            return Err(format!(
                "unknown fault token {token:?} (expected decimal, 0x... hex, or bit_N)"
            ));
        }
        return Err(format!(
            "unknown fault token {token:?} (available: {}, all, dynamic, bit_N, or 0x...)",
            available.join(", ")
        ));
    }
    Ok(mask)
}

/// Format a fault bitmask with human-readable catalog names when available.
pub fn format_fault_mask(mask: u64, catalog: &[FaultInfo]) -> String {
    if mask == 0 {
        return "0".to_owned();
    }
    if catalog.is_empty() {
        return format!("{mask:#x}");
    }
    let mut names = Vec::new();
    let mut matched_any = false;
    for bit in 0..64_u8 {
        if (mask & (1_u64 << bit)) == 0 {
            continue;
        }
        if let Some(info) = catalog.iter().find(|f| f.bit == bit) {
            names.push(info.name.clone());
            matched_any = true;
        } else {
            names.push(format!("bit_{bit}"));
        }
    }
    if matched_any {
        format!("{mask:#x} ({})", names.join(", "))
    } else {
        format!("{mask:#x}")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FindingSummary {
    pub seed: u64,
    #[serde(default)]
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub first_failing_step: usize,
    pub failed_assertions: Vec<String>,
    pub final_hash: u64,
    pub trace_file: String,
    #[serde(default = "default_one")]
    pub occurrences: usize,
    #[serde(default = "default_one")]
    pub affected_seeds: usize,
    #[serde(default)]
    pub minimized_steps: Option<usize>,
    #[serde(default)]
    pub minimized_fault_mask: Option<u64>,
    #[serde(default)]
    pub simplified_actions: Option<usize>,
    #[serde(default)]
    pub minimized_trace_file: Option<String>,
    #[serde(default)]
    pub blame: Option<BlameSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WitnessSummary {
    pub marker: String,
    pub seed: u64,
    #[serde(default)]
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub step: usize,
    pub score: f64,
    pub final_hash: u64,
    pub trace_file: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellSummary {
    pub cell_id: String,
    pub seed: u64,
    #[serde(default)]
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub step: usize,
    pub score: f64,
    pub visits: u64,
    pub selections: u64,
    pub discoveries: u64,
    pub failures_from_here: u64,
    pub reached: Vec<String>,
    pub trace_file: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MacroSummary {
    pub actions: Vec<String>,
    #[serde(default)]
    pub source_cell: Option<u64>,
    #[serde(default)]
    pub composed: bool,
    pub discoveries: u64,
    pub uses: u64,
    pub reward_sum: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExplorationSummary {
    pub waves_run: usize,
    pub branches_run: usize,
    pub total_steps: u64,
    pub replayed_steps: u64,
    #[serde(default)]
    pub snapshot_restores: u64,
    #[serde(default)]
    pub lookahead_probes: u64,
    #[serde(default)]
    pub nemesis_injections: u64,
    #[serde(default)]
    pub macros_discovered: usize,
    #[serde(default)]
    pub macros_composed: usize,
    #[serde(default)]
    pub macro_invocations: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_macros: Vec<MacroSummary>,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default)]
    pub corpus_traces: usize,
    #[serde(default)]
    pub corpus_cells_seeded: usize,
    #[serde(default)]
    pub corpus_macros_seeded: usize,
    #[serde(default)]
    pub corpus_truncated: usize,
    #[serde(default)]
    pub strategy_stats: Vec<StrategyArmStats>,
    pub cells_discovered: usize,
    pub frontier: Vec<CellSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GuidanceSummary {
    pub name: String,
    pub direction: GuidanceDirection,
    pub best: f64,
    #[serde(default)]
    pub target: Option<f64>,
    #[serde(default)]
    pub margin: Option<f64>,
    pub samples: u64,
    pub runs_hit: usize,
    #[serde(default)]
    pub best_seed: Option<u64>,
    #[serde(default)]
    pub best_fault_mask: u64,
    #[serde(default)]
    pub best_step: Option<usize>,
    #[serde(default)]
    pub trace_file: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PropertySummary {
    pub name: String,
    pub kind: PropertyKind,
    pub satisfied: bool,
    pub passed_count: u64,
    pub failed_count: u64,
    pub seeds_hit: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EventSummary {
    pub name: String,
    pub count: u64,
    pub runs_hit: usize,
    pub first_step: usize,
    pub last_step: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorrelationClue {
    pub tag: String,
    pub both: usize,
    pub failure_only: usize,
    pub tag_only: usize,
    /// Fraction of failing runs that also exhibited `tag` (`0.0..=1.0`).
    pub recall: f64,
    /// Relative risk: `P(failure | tag) / P(failure)`.
    pub lift: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FailureCorrelation {
    pub failure: String,
    pub failing_runs: usize,
    pub total_runs: usize,
    pub fault_free_failures: usize,
    pub fault_injected_failures: usize,
    pub clues: Vec<CorrelationClue>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeSummary {
    pub seed: u64,
    #[serde(default)]
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub outcome: Outcome,
    #[serde(default)]
    pub reason: Option<String>,
    pub steps: usize,
    pub score: f64,
    pub reached: Vec<String>,
    #[serde(default)]
    pub first_hits: BTreeMap<String, usize>,
    #[serde(default)]
    pub events: BTreeMap<String, usize>,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
    pub failures: Vec<String>,
}

impl EpisodeSummary {
    /// Union of the starting `fault_mask` and every mid-episode fault transition.
    pub fn effective_fault_mask(&self) -> u64 {
        self.fault_schedule
            .iter()
            .fold(self.fault_mask, |acc, change| acc | change.fault_mask)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Summary {
    pub schema_version: u32,
    #[serde(default)]
    pub mode: String,
    pub passed: bool,
    pub episodes_run: u64,
    pub failed_episodes: usize,
    pub timed_out_episodes: usize,
    pub no_action_episodes: usize,
    #[serde(default)]
    pub wins: usize,
    #[serde(default)]
    pub losses: usize,
    #[serde(default)]
    pub score_min: f64,
    #[serde(default)]
    pub score_mean: f64,
    #[serde(default)]
    pub score_max: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub faults: Vec<FaultInfo>,
    #[serde(default)]
    pub properties: Vec<PropertySummary>,
    #[serde(default)]
    pub guidance: Vec<GuidanceSummary>,
    #[serde(default)]
    pub events: Vec<EventSummary>,
    #[serde(default)]
    pub correlations: Vec<FailureCorrelation>,
    #[serde(default)]
    pub action_counts: Vec<(String, usize)>,
    #[serde(default)]
    pub action_seed_counts: BTreeMap<String, usize>,
    #[serde(default)]
    pub episodes: Vec<EpisodeSummary>,
    pub findings: Vec<FindingSummary>,
    #[serde(default)]
    pub witnesses: Vec<WitnessSummary>,
    #[serde(default)]
    pub exploration: Option<ExplorationSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedTrace<A> {
    pub schema_version: u32,
    pub game_name: String,
    pub game_version: String,
    pub adapter_version: String,
    pub seed: u64,
    #[serde(default)]
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub first_failing_step: Option<usize>,
    pub failed_assertions: Vec<String>,
    pub final_hash: u64,
    pub actions: Vec<A>,
}

/// Filter parameters for querying a saved campaign's `summary.json`.
#[derive(Clone, Debug, Default)]
pub struct QueryFilter {
    pub has: Option<String>,
    pub without: Option<String>,
    pub outcome: Option<String>,
    pub reason: Option<String>,
    pub faults: FaultFilter,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FaultFilter {
    #[default]
    Any,
    None,
    Active,
}

impl QueryFilter {
    pub fn matches(&self, ep: &EpisodeSummary) -> bool {
        self.matches_with_faults(ep, &[])
    }

    pub fn matches_with_faults(&self, ep: &EpisodeSummary, faults: &[FaultInfo]) -> bool {
        if let Some(ref tag) = self.has
            && !tag.is_empty()
            && !episode_has_tag_with_faults(ep, tag, faults)
        {
            return false;
        }
        if let Some(ref tag) = self.without
            && !tag.is_empty()
            && episode_has_tag_with_faults(ep, tag, faults)
        {
            return false;
        }
        if let Some(ref outcome) = self.outcome
            && !outcome.is_empty()
            && !format!("{:?}", ep.outcome).eq_ignore_ascii_case(outcome)
        {
            return false;
        }
        if let Some(ref reason) = self.reason
            && !reason.is_empty()
        {
            let actual = ep.reason.as_deref().unwrap_or("");
            if !actual
                .to_ascii_lowercase()
                .contains(&reason.to_ascii_lowercase())
            {
                return false;
            }
        }
        let eff = ep.effective_fault_mask();
        match self.faults {
            FaultFilter::Any => true,
            FaultFilter::None => eff == 0 && ep.fault_schedule.is_empty(),
            FaultFilter::Active => eff != 0 || !ep.fault_schedule.is_empty(),
        }
    }
}

/// Returns true if an episode contains `tag` as a reached `sometimes` property,
/// a diagnostic `event`, a failed `always` assertion, or a `fault:bit_N` flag.
pub fn episode_has_tag(ep: &EpisodeSummary, tag: &str) -> bool {
    episode_has_tag_with_faults(ep, tag, &[])
}

/// Returns true if an episode matches `tag`, resolving named `fault:<name>`
/// tags via `faults` across both starting and mid-episode fault schedules.
pub fn episode_has_tag_with_faults(ep: &EpisodeSummary, tag: &str, faults: &[FaultInfo]) -> bool {
    if ep.reached.iter().any(|name| name == tag)
        || ep.events.contains_key(tag)
        || ep.failures.iter().any(|name| name == tag)
    {
        return true;
    }
    let eff = ep.effective_fault_mask();
    if tag == "fault:any" {
        return eff != 0 || !ep.fault_schedule.is_empty();
    }
    if tag == "fault:none" {
        return eff == 0 && ep.fault_schedule.is_empty();
    }
    if tag == "fault:dynamic" {
        return !ep.fault_schedule.is_empty();
    }
    if let Some(bit_str) = tag.strip_prefix("fault:bit_")
        && let Ok(bit) = bit_str.parse::<u32>()
        && bit < 64
    {
        return (eff & (1_u64 << bit)) != 0;
    }
    if let Some(name) = tag.strip_prefix("fault:")
        && let Some(info) = faults.iter().find(|f| f.name.eq_ignore_ascii_case(name))
        && info.bit < 64
    {
        return (eff & (1_u64 << info.bit)) != 0;
    }
    false
}

/// Query a saved campaign directory (`summary.json`) offline and print matching
/// episodes and co-occurrence counts.
pub fn run_query_dir(root: &Path, filter: &QueryFilter, limit: usize) -> i32 {
    let raw = match fs::read_to_string(root.join("summary.json")) {
        Ok(raw) => raw,
        Err(err) => {
            eprintln!(
                "runner error: failed to read {}/summary.json: {err}",
                root.display()
            );
            return exit_code::RUNNER_ERROR;
        }
    };
    let summary: Summary = match serde_json::from_str(&raw) {
        Ok(summary) => summary,
        Err(err) => {
            eprintln!("runner error: invalid summary.json: {err}");
            return exit_code::RUNNER_ERROR;
        }
    };

    let matched: Vec<&EpisodeSummary> = summary
        .episodes
        .iter()
        .filter(|ep| filter.matches_with_faults(ep, &summary.faults))
        .collect();
    let total = summary.episodes.len();
    let pct = if total > 0 {
        (matched.len() as f64) * 100.0 / (total as f64)
    } else {
        0.0
    };
    println!(
        "QUERY: {}/{} runs matched ({:.1}%) in {}",
        matched.len(),
        total,
        pct,
        root.display()
    );
    for ep in matched.iter().take(limit) {
        let fault_label = format_fault_mask(ep.effective_fault_mask(), &summary.faults);
        println!(
            "  seed={} faults={} outcome={:?} steps={} score={:.2} reached={:?} events={:?} failures={:?}",
            ep.seed,
            fault_label,
            ep.outcome,
            ep.steps,
            ep.score,
            ep.reached,
            ep.events,
            ep.failures,
        );
    }
    if !summary.correlations.is_empty() {
        println!("CORRELATIONS:");
        for corr in &summary.correlations {
            println!(
                "  failure={} ({}/{} runs; fault_free={}, fault_injected={})",
                corr.failure,
                corr.failing_runs,
                corr.total_runs,
                corr.fault_free_failures,
                corr.fault_injected_failures
            );
            for clue in corr.clues.iter().take(4) {
                println!(
                    "    tag={} recall={:.0}% lift={:.2}x (both={}, fail_only={}, tag_only={})",
                    clue.tag,
                    clue.recall * 100.0,
                    clue.lift,
                    clue.both,
                    clue.failure_only,
                    clue.tag_only
                );
            }
        }
    }
    exit_code::PASS
}

/// Regression-gate options for [`compare_summaries`] and [`run_diff_dirs`].
#[derive(Clone, Copy, Debug, Default)]
pub struct DiffOptions {
    pub allow_sometimes_regression: bool,
    pub max_margin_regression: Option<f64>,
}

/// Single regression detected between a baseline and current campaign summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffRegression {
    pub kind: String,
    pub name: String,
    pub detail: String,
}

/// Headless A/B regression report between two campaign summaries.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiffReport {
    pub passed: bool,
    pub regressions: Vec<DiffRegression>,
    pub improvements: Vec<String>,
}

/// Compare `current` against `baseline` for invariant regressions, lost `sometimes`
/// reachability coverage, and optional safety-margin / guidance peak regressions.
pub fn compare_summaries(baseline: &Summary, current: &Summary, opts: DiffOptions) -> DiffReport {
    let mut regressions = Vec::new();
    let mut improvements = Vec::new();

    let base_props: BTreeMap<&str, &PropertySummary> = baseline
        .properties
        .iter()
        .map(|p| (p.name.as_str(), p))
        .collect();
    let cur_props: BTreeMap<&str, &PropertySummary> = current
        .properties
        .iter()
        .map(|p| (p.name.as_str(), p))
        .collect();

    let all_props: BTreeSet<&str> = base_props.keys().chain(cur_props.keys()).copied().collect();
    for name in all_props {
        match (base_props.get(name), cur_props.get(name)) {
            (Some(b), Some(c)) => match c.kind {
                PropertyKind::Always => {
                    if b.satisfied && !c.satisfied {
                        regressions.push(DiffRegression {
                            kind: "always".to_owned(),
                            name: name.to_owned(),
                            detail: format!("PASS -> FAIL ({} failing check(s))", c.failed_count),
                        });
                    } else if !b.satisfied && c.satisfied {
                        improvements.push(format!("always {name}: FAIL -> PASS"));
                    }
                }
                PropertyKind::Sometimes => {
                    if b.satisfied && !c.satisfied && !opts.allow_sometimes_regression {
                        regressions.push(DiffRegression {
                            kind: "sometimes".to_owned(),
                            name: name.to_owned(),
                            detail: format!("HIT -> UNHIT ({} runs -> 0 runs)", b.seeds_hit),
                        });
                    } else if !b.satisfied && c.satisfied {
                        improvements.push(format!(
                            "sometimes {name}: UNHIT -> HIT ({} runs)",
                            c.seeds_hit
                        ));
                    }
                }
            },
            (None, Some(c)) => {
                if c.kind == PropertyKind::Always && !c.satisfied {
                    regressions.push(DiffRegression {
                        kind: "always".to_owned(),
                        name: name.to_owned(),
                        detail: format!("NEW FAIL ({} failing check(s))", c.failed_count),
                    });
                } else if c.kind == PropertyKind::Sometimes && c.satisfied {
                    improvements.push(format!("sometimes {name}: NEW HIT ({} runs)", c.seeds_hit));
                }
            }
            (Some(_), None) | (None, None) => {}
        }
    }

    let base_guidance: BTreeMap<&str, &GuidanceSummary> = baseline
        .guidance
        .iter()
        .map(|g| (g.name.as_str(), g))
        .collect();
    let cur_guidance: BTreeMap<&str, &GuidanceSummary> = current
        .guidance
        .iter()
        .map(|g| (g.name.as_str(), g))
        .collect();

    for (name, cg) in &cur_guidance {
        let Some(bg) = base_guidance.get(name) else {
            continue;
        };
        if bg.direction != cg.direction {
            continue;
        }
        let gain = cg.direction.improvement(bg.best, cg.best);
        let is_always_inv = cur_props
            .get(name)
            .is_some_and(|p| p.kind == PropertyKind::Always);

        if let Some(tol) = opts.max_margin_regression {
            if is_always_inv && gain > tol {
                regressions.push(DiffRegression {
                    kind: "safety_margin".to_owned(),
                    name: (*name).to_owned(),
                    detail: format!(
                        "{:.2} -> {:.2} (closer to limit by {:.2}, tol {:.2})",
                        bg.best, cg.best, gain, tol
                    ),
                });
            } else if !is_always_inv && -gain > tol {
                regressions.push(DiffRegression {
                    kind: "guidance".to_owned(),
                    name: (*name).to_owned(),
                    detail: format!(
                        "{:.2} -> {:.2} ({:+.2}, tol {:.2})",
                        bg.best, cg.best, gain, tol
                    ),
                });
            }
        }
        if !is_always_inv && gain > f64::EPSILON {
            improvements.push(format!(
                "guidance {name}: {:.2} -> {:.2} ({gain:+.2})",
                bg.best, cg.best
            ));
        } else if is_always_inv && gain < -f64::EPSILON {
            improvements.push(format!(
                "safety_margin {name}: {:.2} -> {:.2} (more headroom by {:.2})",
                bg.best, cg.best, -gain
            ));
        }
    }

    DiffReport {
        passed: regressions.is_empty(),
        regressions,
        improvements,
    }
}

/// Compare two saved campaign directories offline and return CI exit code
/// `PASS` (0) or `ASSERTION_FAILED` (1) when regression gates trigger.
pub fn run_diff_dirs(root: &Path, baseline: &Path, opts: DiffOptions) -> i32 {
    let read_summary = |dir: &Path| -> Result<Summary, i32> {
        let raw = match fs::read_to_string(dir.join("summary.json")) {
            Ok(raw) => raw,
            Err(err) => {
                eprintln!(
                    "runner error: failed to read {}/summary.json: {err}",
                    dir.display()
                );
                return Err(exit_code::RUNNER_ERROR);
            }
        };
        serde_json::from_str(&raw).map_err(|err| {
            eprintln!(
                "runner error: invalid {}/summary.json: {err}",
                dir.display()
            );
            exit_code::RUNNER_ERROR
        })
    };

    let cur = match read_summary(root) {
        Ok(s) => s,
        Err(code) => return code,
    };
    let base = match read_summary(baseline) {
        Ok(s) => s,
        Err(code) => return code,
    };

    let report = compare_summaries(&base, &cur, opts);
    if report.passed {
        println!(
            "DIFF PASS: 0 regressions, {} improvement(s) ({} vs baseline {})",
            report.improvements.len(),
            root.display(),
            baseline.display()
        );
        for imp in report.improvements.iter().take(8) {
            println!("  + {imp}");
        }
        exit_code::PASS
    } else {
        eprintln!(
            "DIFF FAIL: {} regression(s), {} improvement(s) ({} vs baseline {})",
            report.regressions.len(),
            report.improvements.len(),
            root.display(),
            baseline.display()
        );
        for reg in &report.regressions {
            eprintln!("  - [{}] {}: {}", reg.kind, reg.name, reg.detail);
        }
        for imp in report.improvements.iter().take(6) {
            println!("  + {imp}");
        }
        exit_code::ASSERTION_FAILED
    }
}

fn parse_duration_ms(input: &str) -> Result<u64, String> {
    let trimmed = input.trim().to_ascii_lowercase();
    let (digits, mult) = if let Some(s) = trimmed.strip_suffix("ms") {
        (s, 1_u64)
    } else if let Some(s) = trimmed.strip_suffix('s') {
        (s, 1_000_u64)
    } else if let Some(s) = trimmed.strip_suffix('m') {
        (s, 60_000_u64)
    } else if let Some(s) = trimmed.strip_suffix('h') {
        (s, 3_600_000_u64)
    } else {
        (trimmed.as_str(), 1_000_u64)
    };
    let val: u64 = digits
        .trim()
        .parse()
        .map_err(|err| format!("invalid duration {input:?}: {err}"))?;
    if val == 0 {
        return Err("duration must be positive".to_owned());
    }
    val.checked_mul(mult)
        .ok_or_else(|| format!("duration overflow for {input:?}"))
}

fn parse_u64_radix(input: &str) -> Result<u64, String> {
    let trimmed = input.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).map_err(|err| format!("invalid hex u64 {input:?}: {err}"))
    } else {
        trimmed
            .parse::<u64>()
            .map_err(|err| format!("invalid u64 {input:?}: {err}"))
    }
}

#[derive(Parser, Debug)]
#[command(name = "play-probe", about = "Deterministic automated game probing")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run a bounded seeded campaign (1 episode per seed).
    Run {
        /// Starting seed.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Number of episodes (seeds) to run.
        #[arg(long, default_value_t = 32)]
        episodes: u64,
        /// Maximum decision steps per episode.
        #[arg(long, default_value_t = 64)]
        max_steps: usize,
        /// Output directory for manifest, summary, and traces.
        #[arg(long, default_value = "play-probe-out")]
        out: PathBuf,
        /// Number of parallel worker threads (1 runs serially).
        #[arg(long, default_value_t = 1)]
        workers: usize,
        /// Maximum sticky action hold steps (1 = uniform random).
        #[arg(long, default_value_t = 1)]
        sticky: usize,
        /// Fixed fault-injection mask (decimal, `0x...` hex, `all`, or comma-separated fault names).
        #[arg(long, default_value = "0")]
        fault_mask: String,
        /// Optional trained PolicyCheckpoint JSON to evaluate instead of random exploration.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        /// Automatically shrink and counterfactual-blame each unique finding after the run.
        #[arg(long)]
        triage: bool,
    },
    /// Run Antithesis-style parallel archive-and-branch exploration.
    Explore {
        /// Starting seed for fresh roots.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Number of distinct seeds in the root seed pool.
        #[arg(long, default_value_t = 16)]
        episodes: u64,
        /// Maximum total steps per trace (prefix + suffix).
        #[arg(long, default_value_t = 128)]
        max_steps: usize,
        /// Total exploration branches across all waves (defaults to 128, or 1_000_000 when `--duration` is set).
        #[arg(long)]
        branches: Option<usize>,
        /// New steps explored per branch after restoring a prefix.
        #[arg(long, default_value_t = 48)]
        branch_steps: usize,
        /// Branches run per parallel wave before merging into the archive.
        #[arg(long, default_value_t = 16)]
        wave_size: usize,
        /// Maximum non-terminal frontier cells retained in the archive.
        #[arg(long, default_value_t = 256)]
        max_cells: usize,
        /// Periodic step interval for archiving frontier states.
        #[arg(long, default_value_t = 4)]
        checkpoint_interval: usize,
        /// Upper bound on sticky action burst length (1 = pure random).
        #[arg(long, default_value_t = 8)]
        max_hold: usize,
        /// Disable Swarm action-family masking even if the adapter tags action families.
        #[arg(long)]
        no_swarm: bool,
        /// Fault flags to sample across roots (decimal, `0x...` hex, `all`, or comma-separated fault names).
        #[arg(long, default_value = "0")]
        fault_bits: String,
        /// Dynamic fault flags eligible for mid-run nemesis injection (defaults to dynamic bits in `--fault-bits`).
        #[arg(long)]
        dynamic_fault_bits: Option<String>,
        /// Disable in-memory snapshot fast-path on `Snapshot` targets (forces prefix replay).
        #[arg(long)]
        no_snapshots: bool,
        /// Candidate actions probed per decision on lookahead branches (0 disables lookahead).
        #[arg(long, default_value_t = 0)]
        lookahead: usize,
        /// Action-hold horizon in steps for each lookahead probe.
        #[arg(long, default_value_t = 1)]
        lookahead_horizon: usize,
        /// Percentage of exploration branches using guided lookahead (`0..=100`).
        #[arg(long, default_value_t = 25)]
        lookahead_pct: u8,
        /// Optional wall-clock time budget checked cleanly between waves (e.g. `500ms`, `30s`, `2m`).
        #[arg(long, value_parser = parse_duration_ms)]
        duration: Option<u64>,
        /// Stop after corpus ingestion or the first wave that triggers an `always` failure.
        #[arg(long)]
        stop_on_fail: bool,
        /// Automatically shrink and counterfactual-blame each unique finding after exploration.
        #[arg(long)]
        triage: bool,
        /// Warm-start the archive from a prior campaign directory, trace directory, or trace file (repeatable).
        #[arg(long)]
        corpus: Vec<PathBuf>,
        /// Output directory for manifest, summary, findings, and witnesses.
        #[arg(long, default_value = "play-probe-out")]
        out: PathBuf,
        /// Number of parallel worker threads (output is worker-count independent).
        #[arg(long, default_value_t = 1)]
        workers: usize,
    },
    /// Replay a saved action trace file or every `.json` trace in a directory.
    Replay {
        /// Path to a saved trace JSON file or directory of traces.
        trace: PathBuf,
        /// Shrink reproducing failures and save `<trace>.minimized.json`.
        #[arg(long)]
        minimize: bool,
        /// Maximum shrinking attempts when `--minimize` is set.
        #[arg(long, default_value_t = 64)]
        max_minimize_attempts: usize,
        /// Localize the latest decision ("point of no return") where an alternative avoided failure.
        #[arg(long)]
        blame: bool,
        /// Maximum steps scanned backwards when `--blame` is set.
        #[arg(long, default_value_t = 16)]
        blame_lookback: usize,
    },
    /// Simplify a passing witness trace (trim tail, delete redundant chunks, and replace
    /// non-essential actions with the lowest-cost canonical verb) while preserving milestones.
    Simplify {
        /// Path to a saved passing trace JSON file.
        trace: PathBuf,
        /// Output path for the simplified trace JSON (defaults to `<trace>.simplified.json`).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Maximum simplification probe attempts.
        #[arg(long, default_value_t = 96)]
        attempts: usize,
        /// Specific `sometimes` milestone(s) to preserve (defaults to every milestone hit by the trace).
        #[arg(long = "marker")]
        markers: Vec<String>,
        /// Also preserve at least the original trace's final `env.score()`.
        #[arg(long)]
        preserve_score: bool,
        /// Disable snapshot fast-path during simplification (forces prefix replay).
        #[arg(long)]
        no_snapshots: bool,
    },
    /// Time-travel to a step in a saved trace, inspect state, and optionally test counterfactual actions.
    Inspect {
        /// Path to a saved trace JSON file.
        trace: PathBuf,
        /// Step to rewind to (`0..=trace.actions.len()`). Defaults to the trace end.
        #[arg(long)]
        at: Option<usize>,
        /// Counterfactual legal-action index to apply from `--at` (repeatable).
        #[arg(long = "try-action")]
        try_actions: Vec<usize>,
        /// Automatically localize the critical "point of no return" decision for a failing trace.
        #[arg(long)]
        blame: bool,
        /// Maximum steps scanned backwards when `--blame` is set.
        #[arg(long, default_value_t = 16)]
        blame_lookback: usize,
    },
    /// Compare a saved campaign against a baseline and fail on invariant, coverage, or margin regressions.
    Diff {
        /// Current campaign output directory containing `summary.json`.
        #[arg(long, default_value = "play-probe-out")]
        root: PathBuf,
        /// Baseline campaign output directory containing `summary.json`.
        #[arg(long)]
        baseline: PathBuf,
        /// Allow previously hit `sometimes` properties to go unhit without failing the gate.
        #[arg(long)]
        allow_sometimes_regression: bool,
        /// Fail if any safety margin or guidance peak regresses beyond this tolerance.
        #[arg(long)]
        max_margin_regression: Option<f64>,
    },
    /// Query a saved campaign's `summary.json` for co-occurring markers, events, faults, and outcomes.
    Query {
        /// Campaign output directory containing `summary.json`.
        #[arg(long, default_value = "play-probe-out")]
        root: PathBuf,
        /// Require this marker, event, failure, or `fault:bit_N` tag.
        #[arg(long)]
        has: Option<String>,
        /// Exclude runs that contain this marker, event, failure, or `fault:bit_N` tag.
        #[arg(long)]
        without: Option<String>,
        /// Filter by episode outcome (`Win`, `Loss`, `Timeout`, `Terminal`, `NoActions`).
        #[arg(long)]
        outcome: Option<String>,
        /// Filter by substring in `end_reason`.
        #[arg(long)]
        reason: Option<String>,
        /// Filter by fault status: `any`, `none`, or `active`.
        #[arg(long, default_value = "any")]
        faults: String,
        /// Maximum matching runs to print.
        #[arg(long, default_value_t = 16)]
        limit: usize,
    },
}

/// Entry point for a game-owned probe executable.
pub fn run_cli<E, F>(meta: AdapterMeta, check: F) -> ExitCode
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let code = run_cli_from(std::env::args_os(), meta, check);
    ExitCode::from(code as u8)
}

#[cfg(feature = "bevy")]
pub fn run_bevy_cli<G>(meta: AdapterMeta) -> ExitCode
where
    G: crate::bevy::BevyGame,
    G::Action: Serialize + DeserializeOwned + PartialEq + Send,
{
    run_cli::<crate::bevy::BevyEnv<G>, _>(meta, |env, assertions| {
        env.check(assertions);
    })
}

/// Entry point for a game-owned probe executable whose environment implements
/// [`Snapshot`], enabling O(1) snapshot-accelerated `explore` rewinds.
pub fn run_snapshot_cli<E, F>(meta: AdapterMeta, check: F) -> ExitCode
where
    E: Snapshot,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let code = run_snapshot_cli_from(std::env::args_os(), meta, check);
    ExitCode::from(code as u8)
}

#[cfg(feature = "bevy")]
pub fn run_bevy_snapshot_cli<G>(meta: AdapterMeta) -> ExitCode
where
    G: crate::bevy::BevySnapshotGame,
    G::Action: Serialize + DeserializeOwned + PartialEq + Send,
{
    run_snapshot_cli::<crate::bevy::BevyEnv<G>, _>(meta, |env, assertions| {
        env.check(assertions);
    })
}

/// Entry point for a game-owned probe executable whose environment also
/// implements [`crate::learn::LearnEnv`], enabling `run --checkpoint <ckpt.json>`.
pub fn run_learn_cli<E, F>(meta: AdapterMeta, check: F) -> ExitCode
where
    E: crate::learn::LearnEnv,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let code = run_learn_cli_from(std::env::args_os(), meta, check);
    ExitCode::from(code as u8)
}

trait TriageOps<E: Environment> {
    fn minimize<F>(
        &self,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        max_attempts: usize,
        check: &mut F,
    ) -> Option<MinimizedFailure<E::Action>>
    where
        E::Action: PartialEq,
        F: FnMut(&E, &mut Assertions);

    fn blame<F>(
        &self,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        max_lookback: usize,
        check: &mut F,
    ) -> Option<DivergenceReport<E::Action>>
    where
        E::Action: PartialEq,
        F: FnMut(&E, &mut Assertions);

    #[allow(clippy::too_many_arguments)]
    fn simplify_witness<F>(
        &self,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        goal: &WitnessGoal,
        max_attempts: usize,
        check: &mut F,
    ) -> Option<SimplifiedWitness<E::Action>>
    where
        E::Action: PartialEq,
        F: FnMut(&E, &mut Assertions);
}

struct NoSnapTriage;

impl<E: Environment> TriageOps<E> for NoSnapTriage {
    fn minimize<F>(
        &self,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        max_attempts: usize,
        check: &mut F,
    ) -> Option<MinimizedFailure<E::Action>>
    where
        E::Action: PartialEq,
        F: FnMut(&E, &mut Assertions),
    {
        minimize_failing_trace::<E, F>(
            seed,
            fault_mask,
            fault_schedule,
            actions,
            max_attempts,
            check,
        )
    }

    fn blame<F>(
        &self,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        max_lookback: usize,
        check: &mut F,
    ) -> Option<DivergenceReport<E::Action>>
    where
        E::Action: PartialEq,
        F: FnMut(&E, &mut Assertions),
    {
        find_divergence_decision_with_schedule::<E, F>(
            seed,
            fault_mask,
            fault_schedule,
            actions,
            max_lookback,
            check,
        )
    }

    fn simplify_witness<F>(
        &self,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        goal: &WitnessGoal,
        max_attempts: usize,
        check: &mut F,
    ) -> Option<SimplifiedWitness<E::Action>>
    where
        E::Action: PartialEq,
        F: FnMut(&E, &mut Assertions),
    {
        simplify_witness::<E, F>(
            seed,
            fault_mask,
            fault_schedule,
            actions,
            goal,
            max_attempts,
            check,
        )
    }
}

struct SnapTriage;

impl<E: Snapshot> TriageOps<E> for SnapTriage {
    fn minimize<F>(
        &self,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        max_attempts: usize,
        check: &mut F,
    ) -> Option<MinimizedFailure<E::Action>>
    where
        E::Action: PartialEq,
        F: FnMut(&E, &mut Assertions),
    {
        minimize_failing_trace_snapshotted::<E, F>(
            seed,
            fault_mask,
            fault_schedule,
            actions,
            max_attempts,
            check,
        )
    }

    fn blame<F>(
        &self,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        max_lookback: usize,
        check: &mut F,
    ) -> Option<DivergenceReport<E::Action>>
    where
        E::Action: PartialEq,
        F: FnMut(&E, &mut Assertions),
    {
        find_divergence_decision_snapshotted::<E, F>(
            seed,
            fault_mask,
            fault_schedule,
            actions,
            max_lookback,
            check,
        )
    }

    fn simplify_witness<F>(
        &self,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        goal: &WitnessGoal,
        max_attempts: usize,
        check: &mut F,
    ) -> Option<SimplifiedWitness<E::Action>>
    where
        E::Action: PartialEq,
        F: FnMut(&E, &mut Assertions),
    {
        simplify_witness_snapshotted::<E, F>(
            seed,
            fault_mask,
            fault_schedule,
            actions,
            goal,
            max_attempts,
            check,
        )
    }
}

fn resolve_fault_bits_pair(
    fault_bits_spec: &str,
    dynamic_spec: Option<&str>,
    catalog: &[FaultInfo],
) -> Result<(u64, u64), i32> {
    let fault_bits = match parse_fault_spec_mask(fault_bits_spec, catalog) {
        Ok(mask) => mask,
        Err(err) => {
            eprintln!("runner error: invalid --fault-bits: {err}");
            return Err(exit_code::RUNNER_ERROR);
        }
    };
    let dynamic_bits = match dynamic_spec {
        Some(spec) => match parse_fault_spec_mask(spec, catalog) {
            Ok(mask) => mask,
            Err(err) => {
                eprintln!("runner error: invalid --dynamic-fault-bits: {err}");
                return Err(exit_code::RUNNER_ERROR);
            }
        },
        None => {
            let catalog_dynamic = catalog.iter().fold(0_u64, |acc, info| {
                if info.dynamic && info.bit < 64 {
                    acc | (1_u64 << info.bit)
                } else {
                    acc
                }
            });
            fault_bits & catalog_dynamic
        }
    };
    Ok((fault_bits, dynamic_bits))
}

/// Testable entry point for `Snapshot` targets (enables O(1) snapshot rewinds in `explore`,
/// snapshot-accelerated triage/shrinking, and snapshot-accelerated counterfactual blame).
pub fn run_snapshot_cli_from<E, F>(
    args: impl IntoIterator<Item = OsString>,
    meta: AdapterMeta,
    check: F,
) -> i32
where
    E: Snapshot,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(err) => {
            let _ = err.print();
            return if err.use_stderr() {
                exit_code::RUNNER_ERROR
            } else {
                exit_code::PASS
            };
        }
    };

    let catalog = fault_catalog_info::<E>();
    match cli.command {
        Command::Explore {
            seed,
            episodes,
            max_steps,
            branches,
            branch_steps,
            wave_size,
            max_cells,
            checkpoint_interval,
            max_hold,
            no_swarm,
            fault_bits,
            dynamic_fault_bits,
            no_snapshots,
            lookahead,
            lookahead_horizon,
            lookahead_pct,
            duration,
            stop_on_fail,
            triage,
            corpus,
            out,
            workers,
        } => {
            let (fault_bits_mask, dynamic_bits_mask) =
                match resolve_fault_bits_pair(&fault_bits, dynamic_fault_bits.as_deref(), &catalog)
                {
                    Ok(pair) => pair,
                    Err(code) => return code,
                };
            let config = match parse_explore_config(
                seed,
                episodes,
                max_steps,
                branches,
                branch_steps,
                wave_size,
                max_cells,
                checkpoint_interval,
                max_hold,
                !no_swarm,
                fault_bits_mask,
                dynamic_bits_mask,
                lookahead,
                lookahead_horizon,
                lookahead_pct,
                duration,
                stop_on_fail,
                workers,
            ) {
                Ok(cfg) => cfg,
                Err(code) => return code,
            };
            let corpus_traces = match load_corpus_traces::<E::Action>(&meta, &corpus) {
                Ok(traces) => traces,
                Err(code) => return code,
            };
            if no_snapshots {
                execute_explore::<E, NoSnapTriage, F>(
                    &meta,
                    &config,
                    &corpus_traces,
                    &out,
                    triage,
                    &NoSnapTriage,
                    &check,
                )
            } else {
                execute_explore_snapshotted::<E, F>(
                    &meta,
                    &config,
                    &corpus_traces,
                    &out,
                    triage,
                    &check,
                )
            }
        }
        other => dispatch_common::<E, SnapTriage, F>(other, &meta, &SnapTriage, &check),
    }
}

/// Testable entry point for `LearnEnv` targets (supports `run --checkpoint`).
pub fn run_learn_cli_from<E, F>(
    args: impl IntoIterator<Item = OsString>,
    meta: AdapterMeta,
    check: F,
) -> i32
where
    E: crate::learn::LearnEnv,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(err) => {
            let _ = err.print();
            return if err.use_stderr() {
                exit_code::RUNNER_ERROR
            } else {
                exit_code::PASS
            };
        }
    };

    let catalog = fault_catalog_info::<E>();
    match cli.command {
        Command::Run {
            seed,
            episodes,
            max_steps,
            out,
            workers,
            sticky: _,
            fault_mask,
            checkpoint: Some(ckpt_path),
            triage,
        } => {
            let fault_mask = match parse_fault_spec_mask(&fault_mask, &catalog) {
                Ok(mask) => mask,
                Err(err) => {
                    eprintln!("runner error: invalid --fault-mask: {err}");
                    return exit_code::RUNNER_ERROR;
                }
            };
            let raw = match fs::read_to_string(&ckpt_path) {
                Ok(raw) => raw,
                Err(err) => {
                    eprintln!(
                        "runner error: failed to read checkpoint {}: {err}",
                        ckpt_path.display()
                    );
                    return exit_code::RUNNER_ERROR;
                }
            };
            let ckpt: crate::learn::PolicyCheckpoint = match serde_json::from_str(&raw) {
                Ok(c) => c,
                Err(err) => {
                    eprintln!(
                        "runner error: invalid checkpoint {}: {err}",
                        ckpt_path.display()
                    );
                    return exit_code::RUNNER_ERROR;
                }
            };
            let abi = crate::learn::AbiSpec::for_env::<E>(&meta.game_name, &meta.adapter_version);
            if let Err(err) = ckpt.validate(&abi) {
                eprintln!("runner error: {err}");
                return exit_code::RUNNER_ERROR;
            }
            let config = CampaignConfig {
                seed_start: seed,
                seed_count: episodes,
                max_steps_per_episode: max_steps,
            };
            let mut report = run_campaign_parallel_with::<E, crate::learn::PolicyCheckpoint>(
                &config,
                workers,
                |s| E::from_seed_with_faults(s, fault_mask),
                || ckpt.clone(),
                |env, assertions| check(env, assertions),
            );
            for ep in &mut report.episodes {
                ep.fault_mask = fault_mask;
            }
            finalize_run::<E, NoSnapTriage, F>(
                &meta,
                &config,
                &out,
                report,
                triage,
                &NoSnapTriage,
                &check,
            )
        }
        other => dispatch_common::<E, NoSnapTriage, F>(other, &meta, &NoSnapTriage, &check),
    }
}

/// Testable entry point that accepts explicit CLI arguments and returns an exit code.
pub fn run_cli_from<E, F>(
    args: impl IntoIterator<Item = OsString>,
    meta: AdapterMeta,
    check: F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(err) => {
            let _ = err.print();
            return if err.use_stderr() {
                exit_code::RUNNER_ERROR
            } else {
                exit_code::PASS
            };
        }
    };

    dispatch_common::<E, NoSnapTriage, F>(cli.command, &meta, &NoSnapTriage, &check)
}

#[allow(clippy::too_many_arguments)]
fn parse_explore_config(
    seed: u64,
    episodes: u64,
    max_steps: usize,
    branches: Option<usize>,
    branch_steps: usize,
    wave_size: usize,
    max_cells: usize,
    checkpoint_interval: usize,
    max_hold: usize,
    swarm: bool,
    fault_bits: u64,
    dynamic_fault_bits: u64,
    lookahead_samples: usize,
    lookahead_horizon: usize,
    lookahead_percent: u8,
    max_duration_ms: Option<u64>,
    stop_on_fail: bool,
    workers: usize,
) -> Result<ExploreConfig, i32> {
    let resolved_branches = branches.unwrap_or(if max_duration_ms.is_some() {
        1_000_000
    } else {
        128
    });
    if episodes == 0
        || max_steps == 0
        || resolved_branches == 0
        || branch_steps == 0
        || wave_size == 0
        || max_cells == 0
        || checkpoint_interval == 0
        || max_hold == 0
        || lookahead_horizon == 0
        || lookahead_percent > 100
        || workers == 0
    {
        eprintln!(
            "runner error: explore numeric budgets must be positive and --lookahead-pct must be <= 100"
        );
        return Err(exit_code::RUNNER_ERROR);
    }
    Ok(ExploreConfig {
        seed_start: seed,
        seed_count: episodes,
        max_steps_per_episode: max_steps,
        branches: resolved_branches,
        branch_steps,
        wave_size,
        max_cells,
        checkpoint_interval,
        max_hold_steps: max_hold,
        swarm,
        fault_bits,
        dynamic_fault_bits,
        lookahead_samples,
        lookahead_horizon,
        lookahead_percent,
        max_duration_ms,
        stop_on_fail,
        workers,
    })
}

fn dispatch_common<E, T, F>(command: Command, meta: &AdapterMeta, triage_ops: &T, check: &F) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    T: TriageOps<E>,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let catalog = fault_catalog_info::<E>();
    match command {
        Command::Run {
            checkpoint: Some(_),
            ..
        } => {
            eprintln!("runner error: --checkpoint requires `run_learn_cli` (LearnEnv)");
            exit_code::RUNNER_ERROR
        }
        Command::Run {
            seed,
            episodes,
            max_steps,
            out,
            workers,
            sticky,
            fault_mask,
            checkpoint: None,
            triage,
        } => {
            let fault_mask = match parse_fault_spec_mask(&fault_mask, &catalog) {
                Ok(mask) => mask,
                Err(err) => {
                    eprintln!("runner error: invalid --fault-mask: {err}");
                    return exit_code::RUNNER_ERROR;
                }
            };
            execute_run::<E, T, F>(
                meta, seed, episodes, max_steps, workers, sticky, fault_mask, &out, triage,
                triage_ops, check,
            )
        }
        Command::Explore {
            seed,
            episodes,
            max_steps,
            branches,
            branch_steps,
            wave_size,
            max_cells,
            checkpoint_interval,
            max_hold,
            no_swarm,
            fault_bits,
            dynamic_fault_bits,
            no_snapshots: _,
            lookahead,
            lookahead_horizon,
            lookahead_pct,
            duration,
            stop_on_fail,
            triage,
            corpus,
            out,
            workers,
        } => {
            let (fault_bits_mask, dynamic_bits_mask) =
                match resolve_fault_bits_pair(&fault_bits, dynamic_fault_bits.as_deref(), &catalog)
                {
                    Ok(pair) => pair,
                    Err(code) => return code,
                };
            let config = match parse_explore_config(
                seed,
                episodes,
                max_steps,
                branches,
                branch_steps,
                wave_size,
                max_cells,
                checkpoint_interval,
                max_hold,
                !no_swarm,
                fault_bits_mask,
                dynamic_bits_mask,
                lookahead,
                lookahead_horizon,
                lookahead_pct,
                duration,
                stop_on_fail,
                workers,
            ) {
                Ok(cfg) => cfg,
                Err(code) => return code,
            };
            let corpus_traces = match load_corpus_traces::<E::Action>(meta, &corpus) {
                Ok(traces) => traces,
                Err(code) => return code,
            };
            execute_explore::<E, T, F>(
                meta,
                &config,
                &corpus_traces,
                &out,
                triage,
                triage_ops,
                check,
            )
        }
        Command::Replay {
            trace,
            minimize,
            max_minimize_attempts,
            blame,
            blame_lookback,
        } => execute_replay::<E, T, F>(
            meta,
            &trace,
            minimize,
            max_minimize_attempts,
            blame,
            blame_lookback,
            triage_ops,
            check,
        ),
        Command::Simplify {
            trace,
            out,
            attempts,
            markers,
            preserve_score,
            no_snapshots,
        } => {
            if no_snapshots {
                execute_simplify::<E, NoSnapTriage, F>(
                    meta,
                    &trace,
                    out.as_deref(),
                    attempts,
                    markers,
                    preserve_score,
                    &NoSnapTriage,
                    check,
                )
            } else {
                execute_simplify::<E, T, F>(
                    meta,
                    &trace,
                    out.as_deref(),
                    attempts,
                    markers,
                    preserve_score,
                    triage_ops,
                    check,
                )
            }
        }
        Command::Inspect {
            trace,
            at,
            try_actions,
            blame,
            blame_lookback,
        } => execute_inspect::<E, T, F>(
            meta,
            &trace,
            at,
            &try_actions,
            blame,
            blame_lookback,
            triage_ops,
            check,
        ),
        Command::Diff {
            root,
            baseline,
            allow_sometimes_regression,
            max_margin_regression,
        } => run_diff_dirs(
            &root,
            &baseline,
            DiffOptions {
                allow_sometimes_regression,
                max_margin_regression,
            },
        ),
        Command::Query {
            root,
            has,
            without,
            outcome,
            reason,
            faults,
            limit,
        } => {
            let fault_filter = match faults.to_ascii_lowercase().as_str() {
                "any" => FaultFilter::Any,
                "none" => FaultFilter::None,
                "active" => FaultFilter::Active,
                _ => {
                    eprintln!("runner error: --faults must be any, none, or active");
                    return exit_code::RUNNER_ERROR;
                }
            };
            let filter = QueryFilter {
                has,
                without,
                outcome,
                reason,
                faults: fault_filter,
            };
            run_query_dir(&root, &filter, limit)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_run<E, T, F>(
    meta: &AdapterMeta,
    seed: u64,
    episodes: u64,
    max_steps: usize,
    workers: usize,
    sticky: usize,
    fault_mask: u64,
    out_dir: &Path,
    triage: bool,
    triage_ops: &T,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    T: TriageOps<E>,
    F: Fn(&E, &mut Assertions) + Sync,
{
    if sticky == 0 {
        eprintln!("runner error: --sticky must be at least 1");
        return exit_code::RUNNER_ERROR;
    }
    let config = CampaignConfig {
        seed_start: seed,
        seed_count: episodes,
        max_steps_per_episode: max_steps,
    };
    let mut report = if sticky == 1 {
        run_campaign_parallel_with::<E, RandomPolicy>(
            &config,
            workers,
            |s| E::from_seed_with_faults(s, fault_mask),
            || RandomPolicy,
            |env, assertions| check(env, assertions),
        )
    } else {
        run_campaign_parallel_with::<E, StickyRandomPolicy<E::Action>>(
            &config,
            workers,
            |s| E::from_seed_with_faults(s, fault_mask),
            || StickyRandomPolicy::new(sticky),
            |env, assertions| check(env, assertions),
        )
    };
    for ep in &mut report.episodes {
        ep.fault_mask = fault_mask;
    }
    finalize_run::<E, T, F>(meta, &config, out_dir, report, triage, triage_ops, check)
}

fn collect_trace_files(path: &Path) -> Result<Vec<PathBuf>, i32> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        eprintln!(
            "runner error: trace path does not exist: {}",
            path.display()
        );
        return Err(exit_code::RUNNER_ERROR);
    }
    let scan_dir = if path.join("traces").is_dir() && path.join("summary.json").is_file() {
        path.join("traces")
    } else {
        path.to_path_buf()
    };
    let entries = match fs::read_dir(&scan_dir) {
        Ok(entries) => entries,
        Err(err) => {
            eprintln!(
                "runner error: failed to read directory {}: {err}",
                scan_dir.display()
            );
            return Err(exit_code::RUNNER_ERROR);
        }
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(err) => {
                eprintln!(
                    "runner error: failed reading entry in {}: {err}",
                    scan_dir.display()
                );
                return Err(exit_code::RUNNER_ERROR);
            }
        };
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.ends_with(".json") || name == "manifest.json" || name == "summary.json" {
            continue;
        }
        files.push(p);
    }
    files.sort();
    Ok(files)
}

fn load_corpus_traces<A: DeserializeOwned>(
    meta: &AdapterMeta,
    paths: &[PathBuf],
) -> Result<Vec<CorpusTrace<A>>, i32> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let mut all_files = Vec::new();
    for path in paths {
        all_files.extend(collect_trace_files(path)?);
    }
    all_files.sort();
    all_files.dedup();

    let mut traces = Vec::with_capacity(all_files.len());
    for file in all_files {
        let saved: SavedTrace<A> = load_saved_trace(meta, &file)?;
        traces.push(CorpusTrace {
            seed: saved.seed,
            fault_mask: saved.fault_mask,
            fault_schedule: saved.fault_schedule,
            actions: saved.actions,
        });
    }
    Ok(traces)
}

fn execute_explore<E, T, F>(
    meta: &AdapterMeta,
    config: &ExploreConfig,
    corpus: &[CorpusTrace<E::Action>],
    out_dir: &Path,
    triage: bool,
    triage_ops: &T,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    T: TriageOps<E>,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let report =
        match explore_with_corpus::<E, _>(config, corpus, |env, assertions| check(env, assertions))
        {
            Ok(report) => report,
            Err(err) => {
                eprintln!("DIVERGENCE: {err}");
                return exit_code::REPLAY_DIVERGENCE;
            }
        };
    finalize_explore::<E, T, F>(meta, config, out_dir, report, triage, triage_ops, check)
}

fn execute_explore_snapshotted<E, F>(
    meta: &AdapterMeta,
    config: &ExploreConfig,
    corpus: &[CorpusTrace<E::Action>],
    out_dir: &Path,
    triage: bool,
    check: &F,
) -> i32
where
    E: Snapshot,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let report = match explore_snapshotted_with_corpus::<E, _>(config, corpus, |env, assertions| {
        check(env, assertions)
    }) {
        Ok(report) => report,
        Err(
            err @ (ExploreError::IllegalPrefixAction { .. }
            | ExploreError::PrefixDiverged { .. }
            | ExploreError::SnapshotDiverged { .. }),
        ) => {
            eprintln!("DIVERGENCE: {err}");
            return exit_code::REPLAY_DIVERGENCE;
        }
    };
    finalize_explore::<E, SnapTriage, F>(meta, config, out_dir, report, triage, &SnapTriage, check)
}

struct ArtifactBundle<'a, A> {
    mode: &'static str,
    episodes_run: u64,
    score_min: f64,
    score_mean: f64,
    score_max: f64,
    assertions: &'a Assertions,
    episodes: &'a [Episode<A>],
    witnesses: Vec<WitnessSummary>,
    guidance_witnesses: BTreeMap<String, (GuidanceWitness<A>, String)>,
    exploration: Option<ExplorationSummary>,
    triage: bool,
}

fn prepare_output_dir(out_dir: &Path, manifest: &Manifest) -> Result<(), i32> {
    let traces_dir = out_dir.join("traces");
    if let Err(err) = fs::create_dir_all(&traces_dir) {
        eprintln!(
            "runner error: failed to create {}: {err}",
            traces_dir.display()
        );
        return Err(exit_code::RUNNER_ERROR);
    }
    if let Err(err) = write_json(&out_dir.join("manifest.json"), manifest) {
        eprintln!("runner error: failed to write manifest.json: {err}");
        return Err(exit_code::RUNNER_ERROR);
    }
    Ok(())
}

fn write_summary_and_report<E, T, F>(
    meta: &AdapterMeta,
    out_dir: &Path,
    bundle: ArtifactBundle<'_, E::Action>,
    triage_ops: &T,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    T: TriageOps<E>,
    F: Fn(&E, &mut Assertions),
{
    let faults = fault_catalog_info::<E>();
    let findings = match save_findings::<E, T, F>(
        meta,
        out_dir,
        bundle.episodes,
        bundle.triage,
        triage_ops,
        check,
    ) {
        Ok(findings) => findings,
        Err(code) => return code,
    };
    let (action_counts, action_seed_counts) = summarize_actions(bundle.episodes);
    let properties = summarize_properties(bundle.assertions, bundle.episodes);
    let guidance = summarize_guidance(
        bundle.assertions,
        bundle.episodes,
        &bundle.guidance_witnesses,
    );
    let events = summarize_events(bundle.assertions, bundle.episodes);
    let episodes = summarize_episodes(bundle.episodes);
    let correlations = compute_failure_correlations_with_faults(&episodes, &faults);
    let count = |outcome| {
        bundle
            .episodes
            .iter()
            .filter(|e| e.outcome == outcome)
            .count()
    };
    let timed_out = count(Outcome::Timeout);
    let no_actions = count(Outcome::NoActions);
    let wins = count(Outcome::Win);
    let losses = count(Outcome::Loss);
    let failed_episodes = bundle
        .episodes
        .iter()
        .filter(|e| !e.failures.is_empty())
        .count();
    let passed = findings.is_empty() && bundle.assertions.is_passing();

    let summary = Summary {
        schema_version: SCHEMA_VERSION,
        mode: bundle.mode.to_owned(),
        passed,
        episodes_run: bundle.episodes_run,
        failed_episodes,
        timed_out_episodes: timed_out,
        no_action_episodes: no_actions,
        wins,
        losses,
        score_min: bundle.score_min,
        score_mean: bundle.score_mean,
        score_max: bundle.score_max,
        faults: faults.clone(),
        properties,
        guidance: guidance.clone(),
        events,
        correlations: correlations.clone(),
        action_counts,
        action_seed_counts,
        episodes,
        findings: findings.clone(),
        witnesses: bundle.witnesses,
        exploration: bundle.exploration.clone(),
    };
    if let Err(err) = write_json(&out_dir.join("summary.json"), &summary) {
        eprintln!("runner error: failed to write summary.json: {err}");
        return exit_code::RUNNER_ERROR;
    }

    print_run_result(
        out_dir,
        bundle.episodes_run,
        timed_out,
        no_actions,
        &faults,
        &findings,
        &guidance,
        &correlations,
        bundle.exploration.as_ref(),
    )
}

fn finalize_run<E, T, F>(
    meta: &AdapterMeta,
    config: &CampaignConfig,
    out_dir: &Path,
    report: play_probe_core::CampaignReport<E::Action>,
    triage: bool,
    triage_ops: &T,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    T: TriageOps<E>,
    F: Fn(&E, &mut Assertions),
{
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        game_name: meta.game_name.clone(),
        game_version: meta.game_version.clone(),
        adapter_version: meta.adapter_version.clone(),
        mode: "run".to_owned(),
        seed_start: config.seed_start,
        seed_count: config.seed_count,
        max_steps_per_episode: config.max_steps_per_episode,
    };
    if let Err(code) = prepare_output_dir(out_dir, &manifest) {
        return code;
    }
    let witnesses = match save_run_witnesses::<E, F>(meta, out_dir, &report.episodes, check) {
        Ok(witnesses) => witnesses,
        Err(code) => return code,
    };

    write_summary_and_report::<E, T, F>(
        meta,
        out_dir,
        ArtifactBundle {
            mode: "run",
            episodes_run: report.episodes_run,
            score_min: report.score_min,
            score_mean: report.score_mean,
            score_max: report.score_max,
            assertions: &report.assertions,
            episodes: &report.episodes,
            witnesses,
            guidance_witnesses: BTreeMap::new(),
            exploration: None,
            triage,
        },
        triage_ops,
        check,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_explore<E, T, F>(
    meta: &AdapterMeta,
    config: &ExploreConfig,
    out_dir: &Path,
    report: ExploreReport<E::Action>,
    triage: bool,
    triage_ops: &T,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    T: TriageOps<E>,
    F: Fn(&E, &mut Assertions),
{
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        game_name: meta.game_name.clone(),
        game_version: meta.game_version.clone(),
        adapter_version: meta.adapter_version.clone(),
        mode: "explore".to_owned(),
        seed_start: config.seed_start,
        seed_count: config.seed_count,
        max_steps_per_episode: config.max_steps_per_episode,
    };
    if let Err(code) = prepare_output_dir(out_dir, &manifest) {
        return code;
    }

    let mut witnesses = Vec::with_capacity(report.milestone_witnesses.len());
    for witness in report.milestone_witnesses.values() {
        let slug = sanitize_filename(&witness.marker);
        let trace_rel = format!("traces/witness-{slug}.json");
        let saved = SavedTrace {
            schema_version: SCHEMA_VERSION,
            game_name: meta.game_name.clone(),
            game_version: meta.game_version.clone(),
            adapter_version: meta.adapter_version.clone(),
            seed: witness.seed,
            fault_mask: witness.fault_mask,
            fault_schedule: witness.fault_schedule.clone(),
            first_failing_step: None,
            failed_assertions: Vec::new(),
            final_hash: witness.state_hash,
            actions: witness.actions.clone(),
        };
        if let Err(err) = write_json(&out_dir.join(&trace_rel), &saved) {
            eprintln!("runner error: failed to write {trace_rel}: {err}");
            return exit_code::RUNNER_ERROR;
        }
        witnesses.push(WitnessSummary {
            marker: witness.marker.clone(),
            seed: witness.seed,
            fault_mask: witness.fault_mask,
            fault_schedule: witness.fault_schedule.clone(),
            step: witness.step,
            score: witness.score,
            final_hash: witness.state_hash,
            trace_file: trace_rel,
        });
    }

    let mut saved_guidance_witnesses = BTreeMap::new();
    for (name, gw) in report.guidance_witnesses {
        let slug = sanitize_filename(&name);
        let trace_rel = format!("traces/guidance-{slug}.json");
        let saved = SavedTrace {
            schema_version: SCHEMA_VERSION,
            game_name: meta.game_name.clone(),
            game_version: meta.game_version.clone(),
            adapter_version: meta.adapter_version.clone(),
            seed: gw.seed,
            fault_mask: gw.fault_mask,
            fault_schedule: gw.fault_schedule.clone(),
            first_failing_step: None,
            failed_assertions: Vec::new(),
            final_hash: gw.state_hash,
            actions: gw.actions.clone(),
        };
        if let Err(err) = write_json(&out_dir.join(&trace_rel), &saved) {
            eprintln!("runner error: failed to write {trace_rel}: {err}");
            return exit_code::RUNNER_ERROR;
        }
        saved_guidance_witnesses.insert(name, (gw, trace_rel));
    }

    let mut frontier = Vec::with_capacity(report.cells.len());
    for (idx, cell) in report.cells.iter().enumerate() {
        let cell_id_hex = format!("{:016x}", cell.cell_id);
        let trace_file = if idx < MAX_FRONTIER_TRACE_FILES {
            let trace_rel = format!("traces/cell-{cell_id_hex}.json");
            let saved = SavedTrace {
                schema_version: SCHEMA_VERSION,
                game_name: meta.game_name.clone(),
                game_version: meta.game_version.clone(),
                adapter_version: meta.adapter_version.clone(),
                seed: cell.seed,
                fault_mask: cell.fault_mask,
                fault_schedule: cell.fault_schedule.clone(),
                first_failing_step: None,
                failed_assertions: Vec::new(),
                final_hash: cell.state_hash,
                actions: cell.actions.clone(),
            };
            if let Err(err) = write_json(&out_dir.join(&trace_rel), &saved) {
                eprintln!("runner error: failed to write {trace_rel}: {err}");
                return exit_code::RUNNER_ERROR;
            }
            Some(trace_rel)
        } else {
            None
        };
        frontier.push(CellSummary {
            cell_id: cell_id_hex,
            seed: cell.seed,
            fault_mask: cell.fault_mask,
            fault_schedule: cell.fault_schedule.clone(),
            step: cell.step,
            score: cell.score,
            visits: cell.visits,
            selections: cell.selections,
            discoveries: cell.discoveries,
            failures_from_here: cell.failures_from_here,
            reached: cell.reached.clone(),
            trace_file,
        });
    }

    let top_macros = report
        .discovered_macros
        .iter()
        .map(|m| MacroSummary {
            actions: m.actions.iter().map(|a| format!("{a:?}")).collect(),
            source_cell: m.source_cell,
            composed: m.composed,
            discoveries: m.discoveries,
            uses: m.uses,
            reward_sum: m.reward_sum,
        })
        .collect();

    let exploration = ExplorationSummary {
        waves_run: report.waves_run,
        branches_run: report.branches_run,
        total_steps: report.total_steps,
        replayed_steps: report.replayed_steps,
        snapshot_restores: report.snapshot_restores,
        lookahead_probes: report.lookahead_probes,
        nemesis_injections: report.nemesis_injections,
        macros_discovered: report.macros_discovered,
        macros_composed: report.macros_composed,
        macro_invocations: report.macro_invocations,
        top_macros,
        elapsed_ms: report.elapsed_ms,
        corpus_traces: report.corpus.traces_loaded,
        corpus_cells_seeded: report.corpus.cells_seeded,
        corpus_macros_seeded: report.corpus.macros_seeded,
        corpus_truncated: report.corpus.truncated_traces,
        strategy_stats: report.strategy_stats,
        cells_discovered: report.cells.len(),
        frontier,
    };

    write_summary_and_report::<E, T, F>(
        meta,
        out_dir,
        ArtifactBundle {
            mode: "explore",
            episodes_run: report.branches_run as u64,
            score_min: report.score_min,
            score_mean: report.score_mean,
            score_max: report.score_max,
            assertions: &report.assertions,
            episodes: &report.episodes,
            witnesses,
            guidance_witnesses: saved_guidance_witnesses,
            exploration: Some(exploration),
            triage,
        },
        triage_ops,
        check,
    )
}

fn save_findings<E, T, F>(
    meta: &AdapterMeta,
    out_dir: &Path,
    episodes: &[Episode<E::Action>],
    triage: bool,
    triage_ops: &T,
    check: &F,
) -> Result<Vec<FindingSummary>, i32>
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    T: TriageOps<E>,
    F: Fn(&E, &mut Assertions),
{
    struct Bucket<A> {
        seed: u64,
        fault_mask: u64,
        fault_schedule: Vec<FaultChange>,
        outcome: play_probe_core::ReplayOutcome<A>,
        occurrences: usize,
        seeds: BTreeSet<u64>,
    }

    let mut by_signature: BTreeMap<Vec<String>, Bucket<E::Action>> = BTreeMap::new();
    let mut check_mut = |env: &E, assertions: &mut Assertions| check(env, assertions);

    for ep in episodes {
        if ep.failures.is_empty() {
            continue;
        }
        let outcome = replay_checked_with_schedule::<E, _>(
            ep.trace.seed,
            ep.fault_mask,
            &ep.fault_schedule,
            &ep.trace.actions,
            &mut check_mut,
        );
        if !outcome.failed() {
            continue;
        }
        let sig = outcome.failed_assertions.clone();
        let step = outcome.first_failing_step.unwrap_or(outcome.trace.steps);
        let eff_mask = ep.effective_fault_mask();
        let rank = (
            eff_mask != 0,
            eff_mask.count_ones(),
            ep.fault_schedule.len(),
            step,
            ep.trace.seed,
            ep.fault_mask,
        );
        match by_signature.get_mut(&sig) {
            None => {
                let mut seeds = BTreeSet::new();
                seeds.insert(ep.trace.seed);
                by_signature.insert(
                    sig,
                    Bucket {
                        seed: ep.trace.seed,
                        fault_mask: ep.fault_mask,
                        fault_schedule: ep
                            .fault_schedule
                            .iter()
                            .copied()
                            .filter(|c| c.step < outcome.trace.actions.len())
                            .collect(),
                        outcome,
                        occurrences: 1,
                        seeds,
                    },
                );
            }
            Some(bucket) => {
                bucket.occurrences += 1;
                bucket.seeds.insert(ep.trace.seed);
                let old_step = bucket
                    .outcome
                    .first_failing_step
                    .unwrap_or(bucket.outcome.trace.steps);
                let old_eff = bucket
                    .fault_schedule
                    .iter()
                    .fold(bucket.fault_mask, |acc, c| acc | c.fault_mask);
                let old_rank = (
                    old_eff != 0,
                    old_eff.count_ones(),
                    bucket.fault_schedule.len(),
                    old_step,
                    bucket.seed,
                    bucket.fault_mask,
                );
                if rank < old_rank {
                    bucket.seed = ep.trace.seed;
                    bucket.fault_mask = ep.fault_mask;
                    bucket.fault_schedule = ep
                        .fault_schedule
                        .iter()
                        .copied()
                        .filter(|c| c.step < outcome.trace.actions.len())
                        .collect();
                    bucket.outcome = outcome;
                }
            }
        }
    }

    let mut used_slugs: BTreeMap<String, usize> = BTreeMap::new();
    let mut findings = Vec::with_capacity(by_signature.len());
    for (_, bucket) in by_signature {
        let Bucket {
            seed,
            fault_mask,
            fault_schedule,
            outcome,
            occurrences,
            seeds,
        } = bucket;
        let base_slug = sanitize_filename(&outcome.failed_assertions.join("-"));
        let slug_count = used_slugs.entry(base_slug.clone()).or_insert(0);
        let trace_rel = if *slug_count == 0 {
            format!("traces/finding-{base_slug}.json")
        } else {
            format!("traces/finding-{base_slug}-{}.json", *slug_count)
        };
        *slug_count += 1;

        let trace_path = out_dir.join(&trace_rel);
        let saved = SavedTrace {
            schema_version: SCHEMA_VERSION,
            game_name: meta.game_name.clone(),
            game_version: meta.game_version.clone(),
            adapter_version: meta.adapter_version.clone(),
            seed,
            fault_mask,
            fault_schedule: fault_schedule.clone(),
            first_failing_step: outcome.first_failing_step,
            failed_assertions: outcome.failed_assertions.clone(),
            final_hash: outcome.final_hash,
            actions: outcome.trace.actions.clone(),
        };
        if let Err(err) = write_json(&trace_path, &saved) {
            eprintln!(
                "runner error: failed to write {}: {err}",
                trace_path.display()
            );
            return Err(exit_code::RUNNER_ERROR);
        }

        let mut minimized_steps = None;
        let mut minimized_fault_mask = None;
        let mut simplified_actions = None;
        let mut minimized_trace_file = None;
        let mut blame = None;
        if triage {
            let mut blame_mask = fault_mask;
            let mut blame_schedule = fault_schedule.clone();
            let mut blame_actions = outcome.trace.actions.clone();
            if let Some(min) = triage_ops.minimize(
                seed,
                fault_mask,
                &fault_schedule,
                &outcome.trace.actions,
                64,
                &mut check_mut,
            ) {
                let improved = min.trace.steps < outcome.trace.steps
                    || min.fault_mask.count_ones() < fault_mask.count_ones()
                    || min.fault_schedule.len() < fault_schedule.len()
                    || min.simplified_actions > 0;
                if improved {
                    let min_path = minimized_path(&trace_path);
                    let min_rel = format!(
                        "traces/{}",
                        min_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("finding.minimized.json")
                    );
                    let min_saved = SavedTrace {
                        schema_version: SCHEMA_VERSION,
                        game_name: meta.game_name.clone(),
                        game_version: meta.game_version.clone(),
                        adapter_version: meta.adapter_version.clone(),
                        seed,
                        fault_mask: min.fault_mask,
                        fault_schedule: min.fault_schedule.clone(),
                        first_failing_step: Some(min.first_failing_step),
                        failed_assertions: min.failed_assertions,
                        final_hash: min.final_hash,
                        actions: min.trace.actions.clone(),
                    };
                    if let Err(err) = write_json(&min_path, &min_saved) {
                        eprintln!(
                            "runner error: failed to write {}: {err}",
                            min_path.display()
                        );
                        return Err(exit_code::RUNNER_ERROR);
                    }
                    minimized_steps = Some(min.trace.steps);
                    if min.fault_mask != fault_mask {
                        minimized_fault_mask = Some(min.fault_mask);
                    }
                    if min.simplified_actions > 0 {
                        simplified_actions = Some(min.simplified_actions);
                    }
                    minimized_trace_file = Some(min_rel);
                    blame_mask = min.fault_mask;
                    blame_schedule = min.fault_schedule;
                    blame_actions = min.trace.actions;
                }
            }
            if let Some(div) = triage_ops.blame(
                seed,
                blame_mask,
                &blame_schedule,
                &blame_actions,
                16,
                &mut check_mut,
            ) {
                blame = Some(BlameSummary {
                    failing_step: div.failing_step,
                    critical_step: div.critical_step,
                    recorded_action: div.recorded_action.map(|a| format!("{a:?}")),
                    safe_alternative: div.safe_alternative.map(|a| format!("{a:?}")),
                    safe_alternatives_count: div.safe_alternatives_count,
                    total_legal_actions: div.total_legal_actions,
                    steps_scanned: div.steps_scanned,
                });
            }
        }

        findings.push(FindingSummary {
            seed,
            fault_mask,
            fault_schedule,
            first_failing_step: outcome.first_failing_step.unwrap_or(outcome.trace.steps),
            failed_assertions: outcome.failed_assertions,
            final_hash: outcome.final_hash,
            trace_file: trace_rel,
            occurrences,
            affected_seeds: seeds.len(),
            minimized_steps,
            minimized_fault_mask,
            simplified_actions,
            minimized_trace_file,
            blame,
        });
    }
    Ok(findings)
}

fn save_run_witnesses<E, F>(
    meta: &AdapterMeta,
    out_dir: &Path,
    episodes: &[Episode<E::Action>],
    check: &F,
) -> Result<Vec<WitnessSummary>, i32>
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: Fn(&E, &mut Assertions),
{
    struct Candidate<'a, A> {
        has_failure: bool,
        fault_mask: u64,
        step: usize,
        seed: u64,
        prefix: &'a [A],
    }

    let mut shortest: BTreeMap<String, Candidate<'_, E::Action>> = BTreeMap::new();
    for ep in episodes {
        let has_failure = !ep.failures.is_empty();
        for (marker, &step) in &ep.first_hits {
            let prefix = &ep.trace.actions[..step.min(ep.trace.actions.len())];
            match shortest.get(marker) {
                Some(old)
                    if (old.has_failure, old.fault_mask != 0, old.step, old.seed)
                        <= (has_failure, ep.fault_mask != 0, step, ep.trace.seed) => {}
                _ => {
                    shortest.insert(
                        marker.clone(),
                        Candidate {
                            has_failure,
                            fault_mask: ep.fault_mask,
                            step,
                            seed: ep.trace.seed,
                            prefix,
                        },
                    );
                }
            }
        }
    }

    let mut witnesses = Vec::with_capacity(shortest.len());
    for (
        marker,
        Candidate {
            fault_mask,
            step,
            seed,
            prefix,
            ..
        },
    ) in shortest
    {
        let mut env = E::from_seed_with_faults(seed, fault_mask);
        let mut assertions = Assertions::default();
        assertions.at_step(0);
        check(&env, &mut assertions);
        let mut first_failing_step = (!always_failures(&assertions).is_empty()).then_some(0);
        for (idx, action) in prefix.iter().enumerate() {
            if env.is_terminal() {
                break;
            }
            env.step(action);
            assertions.at_step(idx + 1);
            check(&env, &mut assertions);
            if first_failing_step.is_none() && !always_failures(&assertions).is_empty() {
                first_failing_step = Some(idx + 1);
            }
        }
        let failed_assertions = always_failures(&assertions);
        let final_hash = env.state_hash();
        let score = env.score();

        let slug = sanitize_filename(&marker);
        let trace_rel = format!("traces/witness-{slug}.json");
        let saved = SavedTrace {
            schema_version: SCHEMA_VERSION,
            game_name: meta.game_name.clone(),
            game_version: meta.game_version.clone(),
            adapter_version: meta.adapter_version.clone(),
            seed,
            fault_mask,
            fault_schedule: Vec::new(),
            first_failing_step,
            failed_assertions,
            final_hash,
            actions: prefix.to_vec(),
        };
        if let Err(err) = write_json(&out_dir.join(&trace_rel), &saved) {
            eprintln!("runner error: failed to write {trace_rel}: {err}");
            return Err(exit_code::RUNNER_ERROR);
        }
        witnesses.push(WitnessSummary {
            marker,
            seed,
            fault_mask,
            fault_schedule: Vec::new(),
            step,
            score,
            final_hash,
            trace_file: trace_rel,
        });
    }
    Ok(witnesses)
}

fn summarize_properties<A>(
    assertions: &Assertions,
    episodes: &[Episode<A>],
) -> Vec<PropertySummary> {
    assertions
        .properties()
        .iter()
        .map(|(name, stats)| {
            let seeds_hit = if stats.kind == PropertyKind::Sometimes {
                episodes
                    .iter()
                    .filter(|e| e.reached.iter().any(|n| n == name))
                    .count()
            } else {
                episodes
                    .iter()
                    .filter(|e| !e.failures.contains(name))
                    .count()
            };
            PropertySummary {
                name: name.clone(),
                kind: stats.kind,
                satisfied: stats.is_satisfied(),
                passed_count: stats.passed_count,
                failed_count: stats.failed_count,
                seeds_hit,
            }
        })
        .collect()
}

fn summarize_guidance<A>(
    assertions: &Assertions,
    episodes: &[Episode<A>],
    witnesses: &BTreeMap<String, (GuidanceWitness<A>, String)>,
) -> Vec<GuidanceSummary> {
    assertions
        .guidance()
        .iter()
        .map(|(name, stats)| {
            let runs_hit = episodes
                .iter()
                .filter(|ep| ep.guidance.contains_key(name))
                .count();
            let (best_seed, best_fault_mask, best_step, trace_file) = if let Some((gw, trace_rel)) =
                witnesses.get(name)
            {
                (
                    Some(gw.seed),
                    gw.fault_mask,
                    Some(gw.step),
                    Some(trace_rel.clone()),
                )
            } else {
                let best_ep = episodes
                    .iter()
                    .filter_map(|ep| ep.guidance.get(name).map(|g| (ep, g)))
                    .fold(
                        None,
                        |acc: Option<(&Episode<A>, &play_probe_core::GuidanceStats)>, (ep, g)| {
                            match acc {
                                None => Some((ep, g)),
                                Some((old_ep, old_g)) => {
                                    if stats.direction.is_better(g.best, old_g.best)
                                        || (!stats.direction.is_better(old_g.best, g.best)
                                            && (ep.fault_mask != 0, g.best_step, ep.trace.seed)
                                                < (
                                                    old_ep.fault_mask != 0,
                                                    old_g.best_step,
                                                    old_ep.trace.seed,
                                                ))
                                    {
                                        Some((ep, g))
                                    } else {
                                        Some((old_ep, old_g))
                                    }
                                }
                            }
                        },
                    );
                match best_ep {
                    Some((ep, g)) => (Some(ep.trace.seed), ep.fault_mask, Some(g.best_step), None),
                    None => (None, 0, Some(stats.best_step), None),
                }
            };
            GuidanceSummary {
                name: name.clone(),
                direction: stats.direction,
                best: stats.best,
                target: stats.target,
                margin: stats.margin_to_target(),
                samples: stats.samples,
                runs_hit,
                best_seed,
                best_fault_mask,
                best_step,
                trace_file,
            }
        })
        .collect()
}

fn summarize_events<A>(assertions: &Assertions, episodes: &[Episode<A>]) -> Vec<EventSummary> {
    assertions
        .events()
        .iter()
        .map(|(name, stats)| {
            let runs_hit = episodes
                .iter()
                .filter(|ep| ep.events.contains_key(name))
                .count();
            EventSummary {
                name: name.clone(),
                count: stats.count,
                runs_hit,
                first_step: stats.first_step,
                last_step: stats.last_step,
            }
        })
        .collect()
}

fn summarize_actions<A: std::fmt::Debug>(
    episodes: &[Episode<A>],
) -> (Vec<(String, usize)>, BTreeMap<String, usize>) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut action_seed_counts: BTreeMap<String, usize> = BTreeMap::new();
    for ep in episodes {
        let mut seen_in_ep = BTreeSet::new();
        for act in &ep.trace.actions {
            let label = format!("{act:?}");
            let key = label.split('(').next().unwrap_or(&label).to_owned();
            *counts.entry(key.clone()).or_default() += 1;
            seen_in_ep.insert(key);
        }
        for key in seen_in_ep {
            *action_seed_counts.entry(key).or_default() += 1;
        }
    }
    let mut action_counts: Vec<(String, usize)> = counts.into_iter().collect();
    action_counts.sort_by_key(|a| std::cmp::Reverse(a.1));
    (action_counts, action_seed_counts)
}

fn summarize_episodes<A>(episodes: &[Episode<A>]) -> Vec<EpisodeSummary> {
    episodes
        .iter()
        .map(|ep| EpisodeSummary {
            seed: ep.trace.seed,
            fault_mask: ep.fault_mask,
            fault_schedule: ep.fault_schedule.clone(),
            outcome: ep.outcome,
            reason: ep.reason.clone(),
            steps: ep.trace.steps,
            score: ep.trace.terminal_score,
            reached: ep.reached.clone(),
            first_hits: ep.first_hits.clone(),
            events: ep.events.clone(),
            metrics: ep.metrics.clone(),
            failures: ep.failures.clone(),
        })
        .collect()
}

/// Compute statistical co-occurrence clues between each observed `always`
/// failure and all markers, diagnostic events, and fault bits across runs.
pub fn compute_failure_correlations(episodes: &[EpisodeSummary]) -> Vec<FailureCorrelation> {
    compute_failure_correlations_with_faults(episodes, &[])
}

/// Fault-catalog-aware correlation analysis emitting named `fault:<name>` tags
/// (plus `fault:dynamic` when mid-episode nemesis schedules ran).
pub fn compute_failure_correlations_with_faults(
    episodes: &[EpisodeSummary],
    faults: &[FaultInfo],
) -> Vec<FailureCorrelation> {
    let total_runs = episodes.len();
    if total_runs == 0 {
        return Vec::new();
    }

    let mut failure_names = BTreeSet::new();
    let mut candidate_tags = BTreeSet::new();
    let mut any_faults = false;
    let mut any_dynamic = false;
    let mut union_fault_bits = 0_u64;

    for ep in episodes {
        for f in &ep.failures {
            failure_names.insert(f.clone());
        }
        for m in &ep.reached {
            candidate_tags.insert(m.clone());
        }
        for ev in ep.events.keys() {
            candidate_tags.insert(ev.clone());
        }
        let eff = ep.effective_fault_mask();
        if eff != 0 || !ep.fault_schedule.is_empty() {
            any_faults = true;
            union_fault_bits |= eff;
        }
        if !ep.fault_schedule.is_empty() {
            any_dynamic = true;
        }
    }
    if any_faults {
        candidate_tags.insert("fault:any".to_owned());
        candidate_tags.insert("fault:none".to_owned());
        if any_dynamic {
            candidate_tags.insert("fault:dynamic".to_owned());
        }
        for bit in 0..64_u8 {
            if (union_fault_bits & (1_u64 << bit)) != 0 {
                if let Some(info) = faults.iter().find(|f| f.bit == bit) {
                    candidate_tags.insert(format!("fault:{}", info.name));
                } else {
                    candidate_tags.insert(format!("fault:bit_{bit}"));
                }
            }
        }
    }

    let mut out = Vec::with_capacity(failure_names.len());
    for failure in failure_names {
        let mut failing_runs = 0_usize;
        let mut fault_free_failures = 0_usize;
        let mut fault_injected_failures = 0_usize;
        for ep in episodes {
            if ep.failures.iter().any(|f| f == &failure) {
                failing_runs += 1;
                if ep.effective_fault_mask() == 0 && ep.fault_schedule.is_empty() {
                    fault_free_failures += 1;
                } else {
                    fault_injected_failures += 1;
                }
            }
        }
        if failing_runs == 0 {
            continue;
        }

        let base_rate = (failing_runs as f64) / (total_runs as f64);
        let mut clues = Vec::new();
        for tag in &candidate_tags {
            if tag == &failure {
                continue;
            }
            let mut both = 0_usize;
            let mut failure_only = 0_usize;
            let mut tag_only = 0_usize;
            for ep in episodes {
                let has_f = ep.failures.iter().any(|f| f == &failure);
                let has_t = episode_has_tag_with_faults(ep, tag, faults);
                match (has_f, has_t) {
                    (true, true) => both += 1,
                    (true, false) => failure_only += 1,
                    (false, true) => tag_only += 1,
                    (false, false) => {}
                }
            }
            if both == 0 {
                continue;
            }
            let recall = (both as f64) / (failing_runs as f64);
            let p_fail_given_tag = (both as f64) / ((both + tag_only) as f64);
            let lift = if base_rate > 0.0 {
                p_fail_given_tag / base_rate
            } else {
                0.0
            };
            clues.push(CorrelationClue {
                tag: tag.clone(),
                both,
                failure_only,
                tag_only,
                recall,
                lift,
            });
        }
        clues.sort_by(|a, b| {
            b.lift
                .total_cmp(&a.lift)
                .then_with(|| b.recall.total_cmp(&a.recall))
                .then_with(|| b.both.cmp(&a.both))
                .then_with(|| a.tag.cmp(&b.tag))
        });
        clues.truncate(MAX_CORRELATION_CLUES);

        out.push(FailureCorrelation {
            failure,
            failing_runs,
            total_runs,
            fault_free_failures,
            fault_injected_failures,
            clues,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn print_run_result(
    out_dir: &Path,
    episodes_run: u64,
    timed_out: usize,
    no_actions: usize,
    faults: &[FaultInfo],
    findings: &[FindingSummary],
    guidance: &[GuidanceSummary],
    correlations: &[FailureCorrelation],
    exploration: Option<&ExplorationSummary>,
) -> i32 {
    if let Some(exp) = exploration {
        let mut extras = Vec::new();
        if exp.lookahead_probes > 0 {
            extras.push(format!("{} lookahead probes", exp.lookahead_probes));
        }
        if exp.nemesis_injections > 0 {
            extras.push(format!("{} nemesis faults", exp.nemesis_injections));
        }
        if exp.macros_discovered > 0 {
            if exp.macros_composed > 0 {
                extras.push(format!(
                    "{} macros ({} composed, {} uses)",
                    exp.macros_discovered, exp.macros_composed, exp.macro_invocations
                ));
            } else {
                extras.push(format!(
                    "{} macros ({} uses)",
                    exp.macros_discovered, exp.macro_invocations
                ));
            }
        }
        if extras.is_empty() {
            println!(
                "EXPLORE: {} waves, {} branches, {} cells ({} new steps, {} replayed, {} snapshot restores, {}ms)",
                exp.waves_run,
                exp.branches_run,
                exp.cells_discovered,
                exp.total_steps,
                exp.replayed_steps,
                exp.snapshot_restores,
                exp.elapsed_ms
            );
        } else {
            println!(
                "EXPLORE: {} waves, {} branches, {} cells ({} new steps, {} replayed, {} snapshot restores, {}, {}ms)",
                exp.waves_run,
                exp.branches_run,
                exp.cells_discovered,
                exp.total_steps,
                exp.replayed_steps,
                exp.snapshot_restores,
                extras.join(", "),
                exp.elapsed_ms
            );
        }
        if exp.corpus_traces > 0 {
            println!(
                "CORPUS: loaded {} trace(s), seeded {} cell(s), {} macro(s) ({} truncated)",
                exp.corpus_traces,
                exp.corpus_cells_seeded,
                exp.corpus_macros_seeded,
                exp.corpus_truncated
            );
        }
    }
    if !guidance.is_empty() {
        let items: Vec<String> = guidance
            .iter()
            .take(6)
            .map(|g| match (g.target, g.margin) {
                (Some(target), Some(margin)) => {
                    format!("{}={:.2}/{:.2} ({:+.2})", g.name, g.best, target, margin)
                }
                _ => format!("{}={:.2}", g.name, g.best),
            })
            .collect();
        println!("GUIDANCE: {}", items.join(", "));
    }
    if let Some(first) = findings.first() {
        let trace_path = out_dir.join(&first.trace_file);
        let eff_faults = first
            .fault_schedule
            .iter()
            .fold(first.fault_mask, |acc, c| acc | c.fault_mask);
        let fault_label = format_fault_mask(eff_faults, faults);
        eprintln!(
            "FAIL: {} (seed {}, faults {}, first failing step {}, {} hit(s) across {} seed(s), {} unique bug(s) in {} run(s))",
            first.failed_assertions.join(", "),
            first.seed,
            fault_label,
            first.first_failing_step,
            first.occurrences,
            first.affected_seeds,
            findings.len(),
            episodes_run,
        );
        if let (Some(min_steps), Some(min_rel)) =
            (first.minimized_steps, first.minimized_trace_file.as_deref())
        {
            let mut details = vec![format!(
                "{} -> {} steps",
                first.first_failing_step, min_steps
            )];
            if let Some(min_fm) = first.minimized_fault_mask {
                details.push(format!(
                    "faults {} -> {}",
                    format_fault_mask(first.fault_mask, faults),
                    format_fault_mask(min_fm, faults)
                ));
            }
            if let Some(simp) = first.simplified_actions {
                details.push(format!("{simp} action(s) simplified"));
            }
            eprintln!(
                "Minimized: {} ({})",
                details.join(", "),
                out_dir.join(min_rel).display()
            );
        }
        if let Some(ref b) = first.blame
            && let Some(step) = b.critical_step
        {
            let lead = b.failing_step.saturating_sub(step + 1);
            eprintln!(
                "Blame: point of no return at step {step} ({lead} step(s) before failure): recorded {} vs safe {} ({}/{})",
                b.recorded_action.as_deref().unwrap_or("?"),
                b.safe_alternative.as_deref().unwrap_or("?"),
                b.safe_alternatives_count,
                b.total_legal_actions
            );
        }
        if let Some(corr) = correlations.first()
            && !corr.clues.is_empty()
        {
            let top: Vec<String> = corr
                .clues
                .iter()
                .take(3)
                .map(|c| {
                    format!(
                        "{} ({:.0}% recall, {:.2}x lift)",
                        c.tag,
                        c.recall * 100.0,
                        c.lift
                    )
                })
                .collect();
            eprintln!("Clues: {}", top.join(", "));
        }
        eprintln!("Replay: play-probe replay {}", trace_path.display());
        exit_code::ASSERTION_FAILED
    } else {
        println!(
            "PASS: {} episodes run (timeouts: {}, no-actions: {})",
            episodes_run, timed_out, no_actions
        );
        exit_code::PASS
    }
}

fn load_saved_trace<A: DeserializeOwned>(
    meta: &AdapterMeta,
    trace_path: &Path,
) -> Result<SavedTrace<A>, i32> {
    let raw = match fs::read_to_string(trace_path) {
        Ok(raw) => raw,
        Err(err) => {
            eprintln!(
                "runner error: failed to read {}: {err}",
                trace_path.display()
            );
            return Err(exit_code::RUNNER_ERROR);
        }
    };
    let saved: SavedTrace<A> = match serde_json::from_str(&raw) {
        Ok(saved) => saved,
        Err(err) => {
            eprintln!(
                "runner error: incompatible trace {}: {err}",
                trace_path.display()
            );
            return Err(exit_code::RUNNER_ERROR);
        }
    };
    if saved.schema_version != SCHEMA_VERSION {
        eprintln!(
            "runner error: unsupported trace schema_version {} (expected {})",
            saved.schema_version, SCHEMA_VERSION
        );
        return Err(exit_code::RUNNER_ERROR);
    }
    if saved.game_name != meta.game_name {
        eprintln!(
            "runner error: trace is for game {:?}, not {:?}",
            saved.game_name, meta.game_name
        );
        return Err(exit_code::RUNNER_ERROR);
    }
    Ok(saved)
}

#[allow(clippy::too_many_arguments)]
fn execute_replay<E, T, F>(
    meta: &AdapterMeta,
    trace_path: &Path,
    minimize: bool,
    max_minimize_attempts: usize,
    blame: bool,
    blame_lookback: usize,
    triage_ops: &T,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    T: TriageOps<E>,
    F: Fn(&E, &mut Assertions),
{
    if trace_path.is_dir() {
        let files = match collect_trace_files(trace_path) {
            Ok(files) => files,
            Err(code) => return code,
        };
        if files.is_empty() {
            eprintln!(
                "runner error: no trace .json files found in {}",
                trace_path.display()
            );
            return exit_code::RUNNER_ERROR;
        }
        let mut passed = 0_usize;
        let mut failed = 0_usize;
        let mut diverged = 0_usize;
        let mut errors = 0_usize;
        for file in &files {
            match execute_replay_single::<E, T, F>(
                meta,
                file,
                minimize,
                max_minimize_attempts,
                blame,
                blame_lookback,
                triage_ops,
                check,
            ) {
                exit_code::PASS => passed += 1,
                exit_code::ASSERTION_FAILED => failed += 1,
                exit_code::REPLAY_DIVERGENCE => diverged += 1,
                _ => errors += 1,
            }
        }
        println!(
            "BATCH REPLAY: {} trace(s) ({} pass, {} fail, {} diverged, {} error)",
            files.len(),
            passed,
            failed,
            diverged,
            errors
        );
        return if errors > 0 {
            exit_code::RUNNER_ERROR
        } else if diverged > 0 {
            exit_code::REPLAY_DIVERGENCE
        } else if failed > 0 {
            exit_code::ASSERTION_FAILED
        } else {
            exit_code::PASS
        };
    }

    execute_replay_single::<E, T, F>(
        meta,
        trace_path,
        minimize,
        max_minimize_attempts,
        blame,
        blame_lookback,
        triage_ops,
        check,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_replay_single<E, T, F>(
    meta: &AdapterMeta,
    trace_path: &Path,
    minimize: bool,
    max_minimize_attempts: usize,
    blame: bool,
    blame_lookback: usize,
    triage_ops: &T,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    T: TriageOps<E>,
    F: Fn(&E, &mut Assertions),
{
    let saved: SavedTrace<E::Action> = match load_saved_trace(meta, trace_path) {
        Ok(saved) => saved,
        Err(code) => return code,
    };
    let catalog = fault_catalog_info::<E>();

    let mut check_mut = |env: &E, assertions: &mut Assertions| check(env, assertions);
    let outcome = replay_checked_with_schedule::<E, _>(
        saved.seed,
        saved.fault_mask,
        &saved.fault_schedule,
        &saved.actions,
        &mut check_mut,
    );
    if let Some(bad_step) = outcome.illegal_action_at_step {
        eprintln!(
            "DIVERGENCE: recorded action at step {bad_step} is not legal in seed {}",
            saved.seed
        );
        return exit_code::REPLAY_DIVERGENCE;
    }

    if outcome.failed() {
        if saved.final_hash != 0 && outcome.final_hash != saved.final_hash {
            eprintln!(
                "DIVERGENCE: failure reproduced on seed {}, but final hash {:#018x} != recorded {:#018x}",
                saved.seed, outcome.final_hash, saved.final_hash
            );
            return exit_code::REPLAY_DIVERGENCE;
        }
        let fault_label = format_fault_mask(saved.fault_mask, &catalog);
        eprintln!(
            "REPRODUCED: {} (seed {}, faults {}, step {}, hash {:#018x})",
            outcome.failed_assertions.join(", "),
            saved.seed,
            fault_label,
            outcome.first_failing_step.unwrap_or(outcome.trace.steps),
            outcome.final_hash
        );
        let mut blame_mask = saved.fault_mask;
        let mut blame_schedule = saved.fault_schedule.clone();
        let mut blame_actions = saved.actions.clone();
        if minimize {
            let base = outcome.trace.clone();
            if let Some(min) = triage_ops.minimize(
                saved.seed,
                saved.fault_mask,
                &saved.fault_schedule,
                &saved.actions,
                max_minimize_attempts,
                &mut check_mut,
            ) {
                let min_trace = SavedTrace {
                    schema_version: SCHEMA_VERSION,
                    game_name: meta.game_name.clone(),
                    game_version: meta.game_version.clone(),
                    adapter_version: meta.adapter_version.clone(),
                    seed: saved.seed,
                    fault_mask: min.fault_mask,
                    fault_schedule: min.fault_schedule.clone(),
                    first_failing_step: Some(min.first_failing_step),
                    failed_assertions: min.failed_assertions,
                    final_hash: min.final_hash,
                    actions: min.trace.actions.clone(),
                };
                let min_path = minimized_path(trace_path);
                if let Err(err) = write_json(&min_path, &min_trace) {
                    eprintln!(
                        "runner error: failed to write {}: {err}",
                        min_path.display()
                    );
                    return exit_code::RUNNER_ERROR;
                }
                let mut details = vec![format!("{} -> {} steps", base.steps, min.trace.steps)];
                if min.fault_mask != saved.fault_mask {
                    details.push(format!(
                        "faults {} -> {}",
                        format_fault_mask(saved.fault_mask, &catalog),
                        format_fault_mask(min.fault_mask, &catalog)
                    ));
                }
                if min.simplified_actions > 0 {
                    details.push(format!("{} action(s) simplified", min.simplified_actions));
                }
                eprintln!("Minimized: {} ({})", details.join(", "), min_path.display());
                blame_mask = min.fault_mask;
                blame_schedule = min.fault_schedule;
                blame_actions = min.trace.actions;
            }
        }
        if blame
            && let Some(div) = triage_ops.blame(
                saved.seed,
                blame_mask,
                &blame_schedule,
                &blame_actions,
                blame_lookback,
                &mut check_mut,
            )
        {
            print_divergence_report(&div);
        }
        return exit_code::ASSERTION_FAILED;
    }

    if saved.failed_assertions.is_empty()
        && saved.final_hash != 0
        && outcome.final_hash != saved.final_hash
    {
        eprintln!(
            "DIVERGENCE: seed {} final hash {:#018x} != recorded {:#018x}",
            saved.seed, outcome.final_hash, saved.final_hash
        );
        return exit_code::REPLAY_DIVERGENCE;
    }

    println!(
        "PASS: trace for seed {} (faults {}, {} steps) passed all assertions",
        saved.seed,
        format_fault_mask(saved.fault_mask, &catalog),
        outcome.trace.steps
    );
    exit_code::PASS
}

fn simplified_path(trace_path: &Path) -> PathBuf {
    let stem = trace_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("trace");
    trace_path.with_file_name(format!("{stem}.simplified.json"))
}

#[allow(clippy::too_many_arguments)]
fn execute_simplify<E, T, F>(
    meta: &AdapterMeta,
    trace_path: &Path,
    out_path: Option<&Path>,
    max_attempts: usize,
    markers: Vec<String>,
    preserve_score: bool,
    triage_ops: &T,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    T: TriageOps<E>,
    F: Fn(&E, &mut Assertions),
{
    let saved: SavedTrace<E::Action> = match load_saved_trace(meta, trace_path) {
        Ok(saved) => saved,
        Err(code) => return code,
    };
    let mut check_mut = |env: &E, assertions: &mut Assertions| check(env, assertions);
    let base = replay_checked_with_schedule::<E, _>(
        saved.seed,
        saved.fault_mask,
        &saved.fault_schedule,
        &saved.actions,
        &mut check_mut,
    );
    if let Some(bad_step) = base.illegal_action_at_step {
        eprintln!(
            "DIVERGENCE: recorded action at step {bad_step} is not legal in seed {}",
            saved.seed
        );
        return exit_code::REPLAY_DIVERGENCE;
    }
    if base.failed() {
        eprintln!(
            "runner error: {} fails `always` assertions ({}); use `replay --minimize` for failures",
            trace_path.display(),
            base.failed_assertions.join(", ")
        );
        return exit_code::ASSERTION_FAILED;
    }
    if saved.final_hash != 0 && base.final_hash != saved.final_hash {
        eprintln!(
            "DIVERGENCE: seed {} final hash {:#018x} != recorded {:#018x}",
            saved.seed, base.final_hash, saved.final_hash
        );
        return exit_code::REPLAY_DIVERGENCE;
    }

    let goal = WitnessGoal {
        required_milestones: markers,
        guidance_floor: None,
        min_score: preserve_score.then_some(base.trace.terminal_score),
        preserve_outcome: true,
    };
    let Some(simplified) = triage_ops.simplify_witness(
        saved.seed,
        saved.fault_mask,
        &saved.fault_schedule,
        &saved.actions,
        &goal,
        max_attempts,
        &mut check_mut,
    ) else {
        eprintln!(
            "runner error: trace {} did not satisfy simplification goal",
            trace_path.display()
        );
        return exit_code::RUNNER_ERROR;
    };

    let dest = out_path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| simplified_path(trace_path));
    let out_trace = SavedTrace {
        schema_version: SCHEMA_VERSION,
        game_name: meta.game_name.clone(),
        game_version: meta.game_version.clone(),
        adapter_version: meta.adapter_version.clone(),
        seed: simplified.seed,
        fault_mask: simplified.fault_mask,
        fault_schedule: simplified.fault_schedule,
        first_failing_step: None,
        failed_assertions: Vec::new(),
        final_hash: simplified.final_hash,
        actions: simplified.actions,
    };
    if let Err(err) = write_json(&dest, &out_trace) {
        eprintln!("runner error: failed to write {}: {err}", dest.display());
        return exit_code::RUNNER_ERROR;
    }
    println!(
        "SIMPLIFIED: {} (steps {} -> {}, action_cost {} -> {}, simplified {} action(s), hash {:#018x})",
        dest.display(),
        simplified.original_steps,
        simplified.simplified_steps,
        simplified.original_action_cost,
        simplified.simplified_action_cost,
        simplified.actions_simplified,
        simplified.final_hash
    );
    exit_code::PASS
}

#[allow(clippy::too_many_arguments)]
fn execute_inspect<E, T, F>(
    meta: &AdapterMeta,
    trace_path: &Path,
    at: Option<usize>,
    try_actions: &[usize],
    blame: bool,
    blame_lookback: usize,
    triage_ops: &T,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    T: TriageOps<E>,
    F: Fn(&E, &mut Assertions),
{
    let saved: SavedTrace<E::Action> = match load_saved_trace(meta, trace_path) {
        Ok(saved) => saved,
        Err(code) => return code,
    };
    let catalog = fault_catalog_info::<E>();

    let target_step = at.unwrap_or(saved.actions.len());
    if target_step > saved.actions.len() {
        eprintln!(
            "runner error: --at {target_step} exceeds trace length {}",
            saved.actions.len()
        );
        return exit_code::RUNNER_ERROR;
    }

    let mut env = E::from_seed_with_faults(saved.seed, saved.fault_mask);
    let mut assertions = Assertions::default();
    let mut legal = Vec::new();
    assertions.at_step(0);
    check(&env, &mut assertions);

    for (idx, action) in saved.actions.iter().take(target_step).enumerate() {
        if env.is_terminal() {
            eprintln!(
                "DIVERGENCE: environment became terminal before recorded step {}",
                idx + 1
            );
            return exit_code::REPLAY_DIVERGENCE;
        }
        if !apply_fault_changes_at_step(&mut env, &saved.fault_schedule, idx) {
            eprintln!(
                "DIVERGENCE: scheduled fault change at step {idx} rejected in seed {}",
                saved.seed
            );
            return exit_code::REPLAY_DIVERGENCE;
        }
        legal.clear();
        env.legal_actions(&mut legal);
        if !legal.contains(action) {
            eprintln!(
                "DIVERGENCE: recorded action at step {} is not legal in seed {}",
                idx + 1,
                saved.seed
            );
            return exit_code::REPLAY_DIVERGENCE;
        }
        env.step(action);
        assertions.at_step(idx + 1);
        check(&env, &mut assertions);
    }

    if target_step == saved.actions.len()
        && saved.final_hash != 0
        && env.state_hash() != saved.final_hash
    {
        eprintln!(
            "DIVERGENCE: seed {} final hash {:#018x} != recorded {:#018x}",
            saved.seed,
            env.state_hash(),
            saved.final_hash
        );
        return exit_code::REPLAY_DIVERGENCE;
    }

    legal.clear();
    if !env.is_terminal() {
        env.legal_actions(&mut legal);
    }

    let before_score = env.score();
    let before_hash = env.state_hash();
    let before_metrics = env.metrics();
    let before_reached: BTreeSet<String> = assertions.first_hits().keys().cloned().collect();
    let before_events: BTreeSet<String> = assertions.events().keys().cloned().collect();
    let before_failures = always_failures(&assertions);
    let active_faults = saved
        .fault_schedule
        .iter()
        .rfind(|c| c.step < target_step)
        .map_or(saved.fault_mask, |c| c.fault_mask);

    println!(
        "INSPECT: {} seed={} faults={} step={}/{} terminal={} outcome={:?} score={:.3} hash={:#018x}",
        saved.game_name,
        saved.seed,
        format_fault_mask(active_faults, &catalog),
        target_step,
        saved.actions.len(),
        env.is_terminal(),
        env.outcome(),
        before_score,
        before_hash,
    );
    if !saved.fault_schedule.is_empty() {
        let sched: Vec<String> = saved
            .fault_schedule
            .iter()
            .map(|c| format!("@{}->{}", c.step, format_fault_mask(c.fault_mask, &catalog)))
            .collect();
        println!("  fault_schedule: {}", sched.join(", "));
    }
    if let Some(cell) = env.coverage_cell() {
        println!("  coverage_cell: {cell:#018x}");
    }
    if let Some(reason) = env.end_reason() {
        println!("  end_reason: {reason}");
    }
    if !before_metrics.is_empty() {
        println!("  metrics: {before_metrics:?}");
    }
    if !assertions.first_hits().is_empty() {
        println!("  reached: {:?}", assertions.first_hits());
    }
    if !assertions.events().is_empty() {
        let evs: BTreeMap<&str, usize> = assertions
            .events()
            .iter()
            .map(|(k, v)| (k.as_str(), v.first_step))
            .collect();
        println!("  events: {evs:?}");
    }
    if !assertions.guidance().is_empty() {
        let gvals: Vec<String> = assertions
            .guidance()
            .iter()
            .map(|(k, v)| format!("{k}={:.2} (best {:.2}@{})", v.latest, v.best, v.best_step))
            .collect();
        println!("  guidance: {}", gvals.join(", "));
    }
    if !before_failures.is_empty() {
        println!("  failed_always: {}", before_failures.join(", "));
    }
    if let Some(recorded_next) = saved.actions.get(target_step) {
        println!("  recorded_next: {recorded_next:?}");
    }
    println!("  legal_actions ({}):", legal.len());
    for (idx, act) in legal.iter().enumerate() {
        let fam = env.action_family(act);
        if fam != 0 {
            println!("    [{idx}] {act:?} (family {fam:#x})");
        } else {
            println!("    [{idx}] {act:?}");
        }
    }

    if !try_actions.is_empty() {
        let mut applied = Vec::with_capacity(try_actions.len());
        let mut cur_step = target_step;
        for &action_index in try_actions {
            if env.is_terminal() {
                eprintln!(
                    "runner error: counterfactual stopped at step {cur_step} because state is terminal"
                );
                return exit_code::RUNNER_ERROR;
            }
            legal.clear();
            env.legal_actions(&mut legal);
            let Some(chosen) = legal.get(action_index).cloned() else {
                eprintln!(
                    "runner error: --try-action {action_index} out of range (0..{}) at step {cur_step}",
                    legal.len()
                );
                return exit_code::RUNNER_ERROR;
            };
            env.step(&chosen);
            cur_step += 1;
            assertions.at_step(cur_step);
            check(&env, &mut assertions);
            applied.push(chosen);
        }

        let after_score = env.score();
        let after_hash = env.state_hash();
        let after_metrics = env.metrics();
        let after_failures = always_failures(&assertions);
        let new_reached: Vec<String> = assertions
            .first_hits()
            .keys()
            .filter(|name| !before_reached.contains(*name))
            .cloned()
            .collect();
        let new_events: Vec<String> = assertions
            .events()
            .keys()
            .filter(|name| !before_events.contains(*name))
            .cloned()
            .collect();
        let new_failures: Vec<String> = after_failures
            .iter()
            .filter(|name| !before_failures.contains(*name))
            .cloned()
            .collect();

        println!(
            "COUNTERFACTUAL (+{} step(s): {:?}):",
            applied.len(),
            applied
        );
        println!(
            "  terminal={} outcome={:?} score={:.3} -> {:.3} ({:+.3}) hash={:#018x} -> {:#018x}",
            env.is_terminal(),
            env.outcome(),
            before_score,
            after_score,
            after_score - before_score,
            before_hash,
            after_hash,
        );
        if !new_reached.is_empty() {
            println!("  new_reached: {}", new_reached.join(", "));
        }
        if !new_events.is_empty() {
            println!("  new_events: {}", new_events.join(", "));
        }
        if !new_failures.is_empty() {
            println!("  new_failures: {}", new_failures.join(", "));
        }
        if after_metrics != before_metrics {
            println!("  metrics: {after_metrics:?}");
        }
    }

    if blame {
        let mut check_mut = |e: &E, a: &mut Assertions| check(e, a);
        if let Some(div) = triage_ops.blame(
            saved.seed,
            saved.fault_mask,
            &saved.fault_schedule,
            &saved.actions,
            blame_lookback,
            &mut check_mut,
        ) {
            print_divergence_report(&div);
        } else {
            println!("BLAME: trace does not reproduce an always assertion failure");
        }
    }

    if !always_failures(&assertions).is_empty() {
        exit_code::ASSERTION_FAILED
    } else {
        exit_code::PASS
    }
}

fn print_divergence_report<A: std::fmt::Debug>(div: &play_probe_core::DivergenceReport<A>) {
    if let Some(step) = div.critical_step {
        let lead = div.failing_step.saturating_sub(step + 1);
        println!(
            "BLAME: point of no return at step {step} ({lead} step(s) before failure @ step {}): recorded {:?}, safe alternative {:?} ({}/{} legal actions avoided failure)",
            div.failing_step,
            div.recorded_action,
            div.safe_alternative,
            div.safe_alternatives_count,
            div.total_legal_actions
        );
    } else {
        println!(
            "BLAME: no single-decision alternative avoided failure within {} step(s) before step {}",
            div.steps_scanned, div.failing_step
        );
    }
}

fn always_failures(assertions: &Assertions) -> Vec<String> {
    assertions
        .properties()
        .iter()
        .filter(|(_, stats)| stats.kind == PropertyKind::Always && stats.failed_count > 0)
        .map(|(name, _)| name.clone())
        .collect()
}

fn sanitize_filename(name: &str) -> String {
    let mut out: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        out.push_str("marker");
    }
    out
}

fn minimized_path(original: &Path) -> PathBuf {
    let stem = original
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("trace");
    original.with_file_name(format!("{stem}.minimized.json"))
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> std::io::Result<()> {
    let data = serde_json::to_string_pretty(value)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    fs::write(path, data)
}

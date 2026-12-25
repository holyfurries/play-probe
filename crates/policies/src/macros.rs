//! Domain-agnostic breakthrough macro harvesting and online N-gram Selection
//! Technique (NST) for archive-and-branch exploration.
//!
//! All tables are updated deterministically between waves in `branch_index`
//! order and read immutably by workers during a wave, preserving strict
//! worker-count independence and prefix-vs-snapshot equivalence.

use std::collections::BTreeMap;
use std::fmt::{self, Debug, Write as _};

use play_probe_core::SeedRng;
use serde::{Deserialize, Serialize};

/// Shortest multi-verb sequence harvested as a reusable macro.
pub const MIN_MACRO_LEN: usize = 2;
/// Longest multi-verb sequence harvested directly from a single breakthrough.
pub const MAX_MACRO_LEN: usize = 4;
/// Longest multi-verb sequence produced by hierarchical BPE frontier composition.
pub const MAX_COMPOSED_MACRO_LEN: usize = 8;
/// Upper bound on retained macros per exploration campaign.
pub const MAX_MACROS: usize = 128;
/// Upper bound on retained N-gram statistics across orders and context buckets.
pub const MAX_NGRAM_ENTRIES: usize = 4096;
/// Distinct source `coverage_cell` tags remembered per macro for context affinity.
const MAX_SOURCE_CELLS: usize = 4;
/// Iterative BPE merge rounds per frontier composition pass.
const BPE_ROUNDS: usize = 4;
/// Maximum archived frontier paths scanned per BPE composition pass.
const BPE_MAX_PATHS: usize = 64;
/// Maximum suffix actions scanned per frontier path during BPE composition.
const BPE_PATH_TAIL: usize = 64;
/// Minimum non-overlapping occurrences required to merge a BPE token pair.
const BPE_MIN_PAIR_OCCURRENCES: usize = 3;
/// Minimum distinct frontier paths containing a pair before merging.
const BPE_MIN_PAIR_PATHS: usize = 2;
/// Exploration epsilon (percent) for NST action sampling.
const NST_EPSILON_PCT: usize = 15;
/// Local credit window (steps before a breakthrough) boosted in NST updates.
const NST_CREDIT_WINDOW: usize = 8;

const TAG_UNIGRAM: u64 = 1;
const TAG_BIGRAM: u64 = 2;
const TAG_TRIGRAM: u64 = 3;
const TAG_CELL_UNIGRAM: u64 = 4;
const TAG_CELL_BIGRAM: u64 = 5;

struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

impl fmt::Write for Fnv1a64 {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.write_bytes(s.as_bytes());
        Ok(())
    }
}

/// Deterministic zero-allocation 64-bit fingerprint for any `Debug` action.
pub fn action_fingerprint<A: Debug>(action: &A) -> u64 {
    let mut h = Fnv1a64::new();
    let _ = write!(&mut h, "{action:?}");
    h.finish()
}

/// Deterministic 64-bit fingerprint for a sequence of actions.
pub fn sequence_fingerprint<A: Debug>(actions: &[A]) -> u64 {
    let mut h = Fnv1a64::new();
    for action in actions {
        h.write_bytes(&action_fingerprint(action).to_le_bytes());
        h.write_bytes(&[0xff]);
    }
    h.finish()
}

fn mix_key(tag: u64, parts: &[u64]) -> u64 {
    let mut h = Fnv1a64::new();
    h.write_bytes(&tag.to_le_bytes());
    for &part in parts {
        h.write_bytes(&part.to_le_bytes());
    }
    h.finish()
}

/// Public summary of a multi-step action macro discovered during exploration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscoveredMacro<A> {
    pub actions: Vec<A>,
    #[serde(default)]
    pub source_cell: Option<u64>,
    #[serde(default)]
    pub composed: bool,
    pub discoveries: u64,
    pub uses: u64,
    pub reward_sum: f64,
}

#[derive(Clone, Debug)]
struct MacroEntry<A> {
    actions: Vec<A>,
    fingerprint: u64,
    source_cells: Vec<u64>,
    composed: bool,
    discoveries: u64,
    uses: u64,
    reward_sum: f64,
}

impl<A> MacroEntry<A> {
    fn mean_quality(&self) -> f64 {
        (self.reward_sum + 0.5) / ((self.uses + self.discoveries) as f64 + 1.0)
    }

    fn sort_key(&self) -> (f64, u64, u64, u64) {
        (
            self.mean_quality(),
            self.discoveries,
            self.uses,
            self.fingerprint,
        )
    }
}

/// Bounded, deterministic library of multi-verb combos harvested from wave breakthroughs.
#[derive(Clone, Debug)]
pub struct MacroLibrary<A> {
    entries: Vec<MacroEntry<A>>,
    total_uses: u64,
}

impl<A> Default for MacroLibrary<A> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            total_uses: 0,
        }
    }
}

impl<A> MacroLibrary<A>
where
    A: Clone + Debug + PartialEq,
{
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn total_uses(&self) -> u64 {
        self.total_uses
    }

    pub fn composed_count(&self) -> usize {
        self.entries.iter().filter(|e| e.composed).count()
    }

    /// Harvest a breakthrough action slice if it spans `MIN_MACRO_LEN..=MAX_MACRO_LEN`
    /// steps and contains at least two distinct actions.
    pub fn record_breakthrough(
        &mut self,
        slice: &[A],
        source_cell: Option<u64>,
        credit: f64,
    ) -> bool {
        self.record_sequence(slice, source_cell, credit, false, MAX_MACRO_LEN, 1)
    }

    fn record_composed(
        &mut self,
        slice: &[A],
        source_cell: Option<u64>,
        distinct_paths: usize,
    ) -> bool {
        let support = (distinct_paths as u64).clamp(1, 4);
        let credit = 0.65 * (support as f64);
        self.record_sequence(
            slice,
            source_cell,
            credit,
            true,
            MAX_COMPOSED_MACRO_LEN,
            support,
        )
    }

    fn record_sequence(
        &mut self,
        slice: &[A],
        source_cell: Option<u64>,
        credit: f64,
        composed: bool,
        max_len: usize,
        initial_discoveries: u64,
    ) -> bool {
        if !(MIN_MACRO_LEN..=max_len).contains(&slice.len()) {
            return false;
        }
        // Single-action repeats are already covered by Sticky and constant-hold Lookahead.
        if slice.iter().all(|a| a == &slice[0]) {
            return false;
        }
        let credit = if credit.is_finite() {
            credit.clamp(0.0, 4.0)
        } else {
            0.0
        };
        if let Some(existing) = self.entries.iter_mut().find(|e| e.actions == slice) {
            existing.discoveries = existing.discoveries.saturating_add(1);
            existing.reward_sum += credit.min(1.0);
            if composed {
                existing.composed = true;
            }
            if let Some(cell) = source_cell
                && !existing.source_cells.contains(&cell)
                && existing.source_cells.len() < MAX_SOURCE_CELLS
            {
                existing.source_cells.push(cell);
            }
            return false;
        }
        let fingerprint = sequence_fingerprint(slice);
        let mut source_cells = Vec::new();
        if let Some(cell) = source_cell {
            source_cells.push(cell);
        }
        self.entries.push(MacroEntry {
            actions: slice.to_vec(),
            fingerprint,
            source_cells,
            composed,
            discoveries: initial_discoveries.max(1),
            uses: 0,
            reward_sum: credit,
        });
        true
    }

    /// Run bounded iterative BPE-style pair merging over archived frontier paths to
    /// compose recurring sub-motifs into longer hierarchical macros (`2..=8` steps).
    ///
    /// Deterministic given `frontier_paths` order. Returns the number of newly added
    /// or reinforced composed macros.
    pub fn compose_from_frontier(&mut self, frontier_paths: &[(&[A], Option<u64>)]) -> usize {
        if frontier_paths.len() < BPE_MIN_PAIR_PATHS {
            return 0;
        }

        let mut vocab: Vec<Vec<A>> = Vec::new();
        let mut atom_buckets: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        let mut seqs: Vec<(Vec<usize>, Option<u64>)> =
            Vec::with_capacity(frontier_paths.len().min(BPE_MAX_PATHS));

        for &(actions, cell) in frontier_paths.iter().take(BPE_MAX_PATHS) {
            if actions.len() < MIN_MACRO_LEN {
                continue;
            }
            let start = actions.len().saturating_sub(BPE_PATH_TAIL);
            let mut tokens = Vec::with_capacity(actions.len() - start);
            for act in &actions[start..] {
                let fp = action_fingerprint(act);
                let tok_id = if let Some(found) = atom_buckets
                    .get(&fp)
                    .and_then(|ids| ids.iter().copied().find(|&id| vocab[id][0] == *act))
                {
                    found
                } else {
                    let id = vocab.len();
                    vocab.push(vec![act.clone()]);
                    atom_buckets.entry(fp).or_default().push(id);
                    id
                };
                tokens.push(tok_id);
            }
            seqs.push((tokens, cell));
        }
        if seqs.len() < BPE_MIN_PAIR_PATHS {
            return 0;
        }

        let mut composed_updates = 0_usize;
        for _round in 0..BPE_ROUNDS {
            // (pair) -> (non-overlapping occurrences, distinct paths, first source cell)
            let mut pair_counts: BTreeMap<(usize, usize), (usize, usize, Option<u64>)> =
                BTreeMap::new();

            for (tokens, cell) in &seqs {
                if tokens.len() < 2 {
                    continue;
                }
                let mut seen_in_path: BTreeMap<(usize, usize), ()> = BTreeMap::new();
                let mut last_same_pair_at: Option<((usize, usize), usize)> = None;
                for i in 0..(tokens.len() - 1) {
                    let pair = (tokens[i], tokens[i + 1]);
                    if pair.0 == pair.1
                        && last_same_pair_at.is_some_and(|(p, at)| p == pair && at + 1 == i)
                    {
                        last_same_pair_at = None;
                        continue;
                    }
                    if pair.0 == pair.1 {
                        last_same_pair_at = Some((pair, i));
                    }
                    let entry = pair_counts.entry(pair).or_insert((0, 0, *cell));
                    entry.0 += 1;
                    if seen_in_path.insert(pair, ()).is_none() {
                        entry.1 += 1;
                    }
                }
            }

            struct BestPair<A> {
                pair: (usize, usize),
                merged: Vec<A>,
                occ: usize,
                paths: usize,
                cell: Option<u64>,
                fp: u64,
            }
            let mut best: Option<BestPair<A>> = None;
            for ((a, b), (occ, paths, cell)) in pair_counts {
                if occ < BPE_MIN_PAIR_OCCURRENCES || paths < BPE_MIN_PAIR_PATHS {
                    continue;
                }
                let merged_len = vocab[a].len() + vocab[b].len();
                if merged_len > MAX_COMPOSED_MACRO_LEN {
                    continue;
                }
                let mut merged = Vec::with_capacity(merged_len);
                merged.extend_from_slice(&vocab[a]);
                merged.extend_from_slice(&vocab[b]);
                if merged.iter().all(|act| act == &merged[0]) {
                    continue;
                }
                let fp = sequence_fingerprint(&merged);
                let replace = match &best {
                    None => true,
                    Some(cur) => (occ, paths, merged_len)
                        .cmp(&(cur.occ, cur.paths, cur.merged.len()))
                        .then_with(|| cur.fp.cmp(&fp))
                        .is_gt(),
                };
                if replace {
                    best = Some(BestPair {
                        pair: (a, b),
                        merged,
                        occ,
                        paths,
                        cell,
                        fp,
                    });
                }
            }

            let Some(BestPair {
                pair: (best_a, best_b),
                merged,
                paths,
                cell,
                ..
            }) = best
            else {
                break;
            };
            let new_tok = vocab.len();
            vocab.push(merged.clone());

            for (tokens, _) in &mut seqs {
                if tokens.len() < 2 {
                    continue;
                }
                let mut rewritten = Vec::with_capacity(tokens.len());
                let mut i = 0;
                while i < tokens.len() {
                    if i + 1 < tokens.len() && tokens[i] == best_a && tokens[i + 1] == best_b {
                        rewritten.push(new_tok);
                        i += 2;
                    } else {
                        rewritten.push(tokens[i]);
                        i += 1;
                    }
                }
                *tokens = rewritten;
            }

            self.record_composed(&merged, cell, paths);
            composed_updates += 1;
        }
        composed_updates
    }

    /// Credit a macro that was invoked during a branch with that branch's discovery reward.
    pub fn record_use(&mut self, fingerprint: u64, reward: f64) {
        let reward = if reward.is_finite() {
            reward.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|e| e.fingerprint == fingerprint)
        {
            entry.uses = entry.uses.saturating_add(1);
            entry.reward_sum += reward;
            self.total_uses = self.total_uses.saturating_add(1);
        }
    }

    /// Deterministically sort and prune the library to `MAX_MACROS` entries.
    pub fn prune(&mut self) {
        self.entries.sort_by(|a, b| {
            let ka = a.sort_key();
            let kb = b.sort_key();
            kb.0.total_cmp(&ka.0)
                .then_with(|| kb.1.cmp(&ka.1))
                .then_with(|| kb.2.cmp(&ka.2))
                .then_with(|| ka.3.cmp(&kb.3))
        });
        if self.entries.len() > MAX_MACROS {
            self.entries.truncate(MAX_MACROS);
        }
    }

    fn entry_weight(&self, entry: &MacroEntry<A>, current_cell: Option<u64>) -> u64 {
        let mean = entry.mean_quality();
        let ln_total = ((self.total_uses + 2) as f64).ln();
        let explore_bonus = 0.25 * (ln_total / ((entry.uses + 1) as f64)).sqrt();
        let affinity = if current_cell.is_some_and(|c| entry.source_cells.contains(&c)) {
            2.5
        } else {
            1.0
        };
        let score = (mean + explore_bonus) * affinity;
        ((score * 100.0).powi(2)).clamp(1.0, 1_000_000.0) as u64
    }

    /// Sample an applicable macro whose first step is currently in `menu`.
    pub fn select_macro(
        &self,
        menu: &[A],
        current_cell: Option<u64>,
        rng: &mut SeedRng,
    ) -> Option<(u64, &[A])> {
        let mut total_weight = 0_u64;
        let mut eligible_count = 0_usize;
        for entry in &self.entries {
            if menu.contains(&entry.actions[0]) {
                total_weight = total_weight.saturating_add(self.entry_weight(entry, current_cell));
                eligible_count += 1;
            }
        }
        if eligible_count == 0 || total_weight == 0 {
            return None;
        }
        let mut pick = rng.next_u64() % total_weight;
        let mut fallback = None;
        for entry in &self.entries {
            if !menu.contains(&entry.actions[0]) {
                continue;
            }
            fallback = Some((entry.fingerprint, entry.actions.as_slice()));
            let w = self.entry_weight(entry, current_cell);
            if pick < w {
                return Some((entry.fingerprint, entry.actions.as_slice()));
            }
            pick -= w;
        }
        fallback
    }

    /// Sample up to `max_count` distinct applicable macros for lookahead evaluation,
    /// preferring macros discovered in `current_cell` or proven across multiple
    /// breakthroughs/uses.
    pub fn lookahead_candidates(
        &self,
        menu: &[A],
        current_cell: Option<u64>,
        max_count: usize,
        rng: &mut SeedRng,
    ) -> Vec<(u64, Vec<A>)> {
        if max_count == 0 || self.entries.is_empty() {
            return Vec::new();
        }
        let mut pool: Vec<(usize, u64)> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                menu.contains(&entry.actions[0])
                    && (current_cell.is_some_and(|c| entry.source_cells.contains(&c))
                        || entry.discoveries >= 2
                        || entry.uses > 0)
            })
            .map(|(idx, entry)| (idx, self.entry_weight(entry, current_cell)))
            .collect();
        let take = max_count.min(pool.len());
        let mut chosen = Vec::with_capacity(take);
        for _ in 0..take {
            let total_weight: u64 = pool.iter().map(|&(_, w)| w).sum();
            if total_weight == 0 {
                break;
            }
            let mut pick = rng.next_u64() % total_weight;
            let mut chosen_pos = pool.len() - 1;
            for (pos, &(_, w)) in pool.iter().enumerate() {
                if pick < w {
                    chosen_pos = pos;
                    break;
                }
                pick -= w;
            }
            let (entry_idx, _) = pool.swap_remove(chosen_pos);
            let entry = &self.entries[entry_idx];
            chosen.push((entry.fingerprint, entry.actions.clone()));
        }
        chosen
    }

    /// Top discovered macros in deterministic quality order for reporting.
    pub fn top_macros(&self, limit: usize) -> Vec<DiscoveredMacro<A>> {
        self.entries
            .iter()
            .take(limit)
            .map(|e| DiscoveredMacro {
                actions: e.actions.clone(),
                source_cell: e.source_cells.first().copied(),
                composed: e.composed,
                discoveries: e.discoveries,
                uses: e.uses,
                reward_sum: e.reward_sum,
            })
            .collect()
    }
}

/// Extract a compact breakthrough slice ending at `bt_step` (`prefix_len < bt_step <= actions.len()`).
pub fn extract_breakthrough_segment<'a, A>(
    actions: &'a [A],
    prefix_len: usize,
    suffix_cells: &[Option<u64>],
    bt_step: usize,
) -> Option<(&'a [A], Option<u64>)> {
    if bt_step <= prefix_len || bt_step > actions.len() || bt_step < MIN_MACRO_LEN {
        return None;
    }
    let suffix_len = bt_step - prefix_len;
    if suffix_len >= MIN_MACRO_LEN {
        let min_start = prefix_len.max(bt_step.saturating_sub(MAX_MACRO_LEN));
        let mut start = min_start;
        // Prefer starting at the most recent cell transition inside the window
        // so the harvested macro captures the clean cross-cell maneuver.
        let latest_start = bt_step - MIN_MACRO_LEN;
        for cand in ((min_start + 1)..=latest_start).rev() {
            let rel = cand - prefix_len;
            if rel > 0 && rel < suffix_cells.len() && suffix_cells[rel - 1] != suffix_cells[rel] {
                start = cand;
                break;
            }
        }
        let source_cell = suffix_cells.get(start - prefix_len).copied().flatten();
        Some((&actions[start..bt_step], source_cell))
    } else {
        // 1-step breakthrough immediately after a prefix checkpoint: capture up to 4
        // steps ending at `bt_step` so setup + payoff combos bridge cell boundaries.
        let start = bt_step.saturating_sub(4);
        let source_cell = suffix_cells.first().copied().flatten();
        Some((&actions[start..bt_step], source_cell))
    }
}

#[derive(Clone, Copy, Debug)]
struct NgramStat {
    visits: u64,
    reward_sum: f64,
}

impl NgramStat {
    fn mean(self) -> f64 {
        if self.visits == 0 {
            0.0
        } else {
            self.reward_sum / (self.visits as f64)
        }
    }
}

/// Bounded online N-gram Selection Technique (NST) table tracking discovery
/// yield across 1/2/3-grams and context-conditioned 1/2-grams.
#[derive(Clone, Debug, Default)]
pub struct NgramTable {
    entries: BTreeMap<u64, NgramStat>,
    total_updates: u64,
}

impl NgramTable {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    fn update_key(&mut self, key: u64, reward: f64) {
        let entry = self.entries.entry(key).or_insert(NgramStat {
            visits: 0,
            reward_sum: 0.0,
        });
        entry.visits = entry.visits.saturating_add(1);
        entry.reward_sum += reward;
    }

    /// Credit every action 1/2/3-gram (and context 1/2-gram) in a completed
    /// branch suffix using both branch outcome and local breakthrough windows.
    pub fn record_branch<A: Debug>(
        &mut self,
        prefix_tail_fps: [Option<u64>; 2],
        suffix_actions: &[A],
        suffix_cells: &[Option<u64>],
        prefix_len: usize,
        breakthrough_steps: &[(usize, f64)],
        branch_reward: f64,
    ) {
        if suffix_actions.is_empty() {
            return;
        }
        let branch_reward = if branch_reward.is_finite() {
            branch_reward.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut prev2 = prefix_tail_fps[0];
        let mut prev1 = prefix_tail_fps[1];
        for (rel, action) in suffix_actions.iter().enumerate() {
            let fp = action_fingerprint(action);
            let step_after = prefix_len + rel + 1;
            let cell = suffix_cells.get(rel).copied().flatten();

            let mut local_credit = 0.0_f64;
            for &(bt_step, credit) in breakthrough_steps {
                if bt_step > prefix_len
                    && step_after <= bt_step
                    && bt_step - step_after < NST_CREDIT_WINDOW
                {
                    let dist = (bt_step - step_after) as f64;
                    let proximity = 1.0 - dist / (NST_CREDIT_WINDOW as f64);
                    local_credit = local_credit.max(credit * proximity * 0.75);
                }
            }
            let step_reward = (branch_reward * 0.25 + local_credit).clamp(0.0, 1.0);

            self.update_key(mix_key(TAG_UNIGRAM, &[fp]), step_reward);
            if let Some(p1) = prev1 {
                self.update_key(mix_key(TAG_BIGRAM, &[p1, fp]), step_reward);
                if let Some(p2) = prev2 {
                    self.update_key(mix_key(TAG_TRIGRAM, &[p2, p1, fp]), step_reward);
                }
            }
            if let Some(c) = cell {
                self.update_key(mix_key(TAG_CELL_UNIGRAM, &[c, fp]), step_reward);
                if let Some(p1) = prev1 {
                    self.update_key(mix_key(TAG_CELL_BIGRAM, &[c, p1, fp]), step_reward);
                }
            }
            self.total_updates = self.total_updates.saturating_add(1);
            prev2 = prev1;
            prev1 = Some(fp);
        }
    }

    /// Deterministically prune the table to `MAX_NGRAM_ENTRIES` entries.
    pub fn prune(&mut self) {
        if self.entries.len() <= MAX_NGRAM_ENTRIES {
            return;
        }
        let mut ranked: Vec<(u64, NgramStat)> =
            self.entries.iter().map(|(&k, &v)| (k, v)).collect();
        ranked.sort_by(|(ka, a), (kb, b)| {
            b.visits
                .cmp(&a.visits)
                .then_with(|| b.mean().total_cmp(&a.mean()))
                .then_with(|| ka.cmp(kb))
        });
        ranked.truncate(MAX_NGRAM_ENTRIES);
        self.entries = ranked.into_iter().collect();
    }

    /// Sample an action index from `menu` using NST weighted multi-order scores
    /// with epsilon uniform exploration.
    pub fn select_action<A: Debug>(
        &self,
        menu: &[A],
        prev2: Option<u64>,
        prev1: Option<u64>,
        current_cell: Option<u64>,
        max_order: usize,
        rng: &mut SeedRng,
    ) -> usize {
        debug_assert!(!menu.is_empty());
        if menu.len() == 1 {
            return 0;
        }
        if self.entries.is_empty() || rng.next_usize(100) < NST_EPSILON_PCT {
            return rng.next_usize(menu.len());
        }

        let ln_total = ((self.total_updates + 2) as f64).ln();
        let mut weights = Vec::with_capacity(menu.len());
        let mut total_weight = 0_u64;

        for action in menu {
            let fp = action_fingerprint(action);
            let mut weighted_sum = 0.0_f64;
            let mut weight_denom = 0.0_f64;
            let mut min_visits = u64::MAX;

            if let Some(stat) = self.entries.get(&mix_key(TAG_UNIGRAM, &[fp])) {
                weighted_sum += stat.mean() * 1.0;
                weight_denom += 1.0;
                min_visits = min_visits.min(stat.visits);
            }
            if max_order >= 2
                && let Some(p1) = prev1
                && let Some(stat) = self.entries.get(&mix_key(TAG_BIGRAM, &[p1, fp]))
            {
                weighted_sum += stat.mean() * 1.5;
                weight_denom += 1.5;
                min_visits = min_visits.min(stat.visits);
            }
            if max_order >= 3
                && let Some(p1) = prev1
                && let Some(p2) = prev2
                && let Some(stat) = self.entries.get(&mix_key(TAG_TRIGRAM, &[p2, p1, fp]))
            {
                weighted_sum += stat.mean() * 2.0;
                weight_denom += 2.0;
                min_visits = min_visits.min(stat.visits);
            }
            if let Some(c) = current_cell {
                if let Some(stat) = self.entries.get(&mix_key(TAG_CELL_UNIGRAM, &[c, fp])) {
                    weighted_sum += stat.mean() * 1.5;
                    weight_denom += 1.5;
                    min_visits = min_visits.min(stat.visits);
                }
                if max_order >= 2
                    && let Some(p1) = prev1
                    && let Some(stat) = self.entries.get(&mix_key(TAG_CELL_BIGRAM, &[c, p1, fp]))
                {
                    weighted_sum += stat.mean() * 2.5;
                    weight_denom += 2.5;
                    min_visits = min_visits.min(stat.visits);
                }
            }

            let score = if weight_denom > 0.0 {
                let mean = weighted_sum / weight_denom;
                let ucb = 0.20 * (ln_total / (min_visits.max(1) as f64)).sqrt();
                mean + ucb
            } else {
                // Optimistic prior keeps newly-available actions (like LootTake) active.
                0.35
            };
            let w = ((score * 100.0).powi(2)).clamp(1.0, 1_000_000.0) as u64;
            weights.push(w);
            total_weight = total_weight.saturating_add(w);
        }

        if total_weight == 0 {
            return rng.next_usize(menu.len());
        }
        let mut pick = rng.next_u64() % total_weight;
        for (idx, &w) in weights.iter().enumerate() {
            if pick < w {
                return idx;
            }
            pick -= w;
        }
        menu.len() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macro_library_rejects_trivial_repeats_and_deduplicates() {
        let mut lib = MacroLibrary::default();
        assert!(!lib.record_breakthrough(&[1_u8], Some(10), 1.0));
        assert!(!lib.record_breakthrough(&[1_u8, 1, 1], Some(10), 1.0));
        assert!(lib.record_breakthrough(&[1_u8, 2, 3], Some(10), 1.0));
        assert!(!lib.record_breakthrough(&[1_u8, 2, 3], Some(11), 0.5));
        assert_eq!(lib.len(), 1);
        let top = lib.top_macros(4);
        assert_eq!(top[0].actions, vec![1, 2, 3]);
        assert_eq!(top[0].discoveries, 2);
    }

    #[test]
    fn macro_library_prunes_deterministically_at_cap() {
        let mut lib = MacroLibrary::default();
        for i in 0..(MAX_MACROS + 32) {
            let seq = [i as u32, (i + 1) as u32];
            lib.record_breakthrough(&seq, Some(i as u64), (i % 7) as f64 * 0.1);
        }
        lib.prune();
        assert_eq!(lib.len(), MAX_MACROS);
    }

    #[test]
    fn ngram_table_prefers_high_yield_combo_continuation() {
        let mut table = NgramTable::default();
        let good = [0_u8, 1, 2];
        let bad = [0_u8, 1, 3];
        for _ in 0..12 {
            table.record_branch(
                [None, None],
                &good,
                &[Some(7), Some(7), Some(7)],
                0,
                &[(3, 1.0)],
                1.0,
            );
            table.record_branch(
                [None, None],
                &bad,
                &[Some(7), Some(7), Some(7)],
                0,
                &[],
                0.0,
            );
        }
        let menu = [0_u8, 1, 2, 3];
        let p2 = Some(action_fingerprint(&0_u8));
        let p1 = Some(action_fingerprint(&1_u8));
        let mut rng = SeedRng::new(42);
        let mut hits_good = 0_usize;
        let mut hits_bad = 0_usize;
        for _ in 0..200 {
            match table.select_action(&menu, p2, p1, Some(7), 3, &mut rng) {
                2 => hits_good += 1,
                3 => hits_bad += 1,
                _ => {}
            }
        }
        assert!(
            hits_good > hits_bad * 3,
            "expected NST to strongly favor winning 3-gram continuation ({hits_good} vs {hits_bad})"
        );
    }

    #[test]
    fn bpe_compose_from_frontier_synthesizes_hierarchical_multi_step_macros() {
        let mut lib = MacroLibrary::default();
        // Recurring 4-verb routine `[1, 2, 3, 4]` interleaved with constant `[0, 0, 0, 0]` padding.
        let p1 = [0_u8, 0, 0, 0, 1, 2, 3, 4, 1, 2, 3, 4];
        let p2 = [1_u8, 2, 3, 4, 0, 0, 0, 1, 2, 3, 4, 0];
        let p3 = [1_u8, 2, 3, 4, 1, 2, 3, 4, 0, 0];
        let paths: Vec<(&[u8], Option<u64>)> = vec![(&p1, Some(1)), (&p2, Some(2)), (&p3, Some(3))];

        let added = lib.compose_from_frontier(&paths);
        lib.prune();
        assert!(added >= 3, "expected multi-round BPE merges, got {added}");
        assert!(lib.composed_count() >= 3);
        let top = lib.top_macros(16);
        assert!(
            top.iter()
                .all(|m| m.actions.iter().any(|a| *a != m.actions[0])),
            "BPE must never compose trivial single-action repeats: {top:?}"
        );
        assert!(
            top.iter()
                .any(|m| m.composed && m.actions == vec![1, 2, 3, 4]),
            "expected hierarchical merge `[1, 2, 3, 4]`, got {top:?}"
        );
    }
}

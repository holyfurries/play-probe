//! Index complete traces by first visit. Keep one archive per adapter and policy.
use crate::{Episode, Outcome, SeedRng};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Witness {
    pub seed: u64,
    pub mask: u64,
    pub step: usize,
    pub outcome: Outcome,
    pub reason: Option<String>,
    pub failures: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Marker {
    pub visits: u64,
    pub shortest: Witness,
}
#[derive(Default, Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Archive {
    pub markers: BTreeMap<String, Marker>,
}
impl Archive {
    /// Record each fixed-mask episode once. First-hit data requires a fresh
    /// campaign, not a legacy report which only lists reached markers.
    pub fn record<A>(&mut self, mask: u64, episode: &Episode<A>) {
        assert_eq!(episode.first_hits.len(), episode.reached.len());
        for (name, &step) in &episode.first_hits {
            let seed = episode.trace.seed;
            assert!(step <= episode.trace.steps);
            let witness = || Witness {
                seed,
                mask,
                step,
                outcome: episode.outcome,
                reason: episode.reason.clone(),
                failures: episode.failures.clone(),
            };
            let entry = self.markers.entry(name.clone()).or_insert_with(|| Marker {
                visits: 0,
                shortest: witness(),
            });
            entry.visits += 1;
            let old = &entry.shortest;
            if (step, seed, mask) < (old.step, old.seed, old.mask) {
                entry.shortest = witness();
            }
        }
    }
    /// One quarter of slots explore independently. Otherwise sample a witness
    /// by inverse episode frequency and flip one family in its fixed mask.
    pub fn allocate(&self, families: u64, seed: u64, slot: usize) -> u64 {
        let mut rng = SeedRng::new(seed ^ 0x9bc15c1f3313ffa7);
        if slot.is_multiple_of(4) || self.markers.is_empty() || families == 0 {
            return rng.next_u64() & families;
        }
        let weight = |m: &Marker| (u64::from(u32::MAX) / m.visits).max(1);
        let mut pick = rng.next_u64() % self.markers.values().map(weight).sum::<u64>();
        for m in self.markers.values() {
            if pick < weight(m) {
                let mut bits = families;
                for _ in 0..rng.next_usize(families.count_ones() as usize) {
                    bits &= bits - 1;
                }
                return (m.shortest.mask ^ bits.isolate_lowest_one()) & families;
            }
            pick -= weight(m);
        }
        unreachable!()
    }
}

#[derive(Default, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Contrast {
    pub enabled_only: u64,
    pub disabled_only: u64,
    pub both: u64,
}
/// Matched toggle counts. Markers absent on both sides contribute no count.
pub fn contrast<A>(enabled: &[Episode<A>], disabled: &[Episode<A>]) -> BTreeMap<String, Contrast> {
    assert_eq!(enabled.len(), disabled.len());
    let mut changes = BTreeMap::<String, Contrast>::new();
    for (on, off) in enabled.iter().zip(disabled) {
        assert_eq!(on.trace.seed, off.trace.seed);
        for name in &on.reached {
            let c = changes.entry(name.clone()).or_default();
            if off.reached.contains(name) {
                c.both += 1;
            } else {
                c.enabled_only += 1;
            }
        }
        for name in &off.reached {
            if !on.reached.contains(name) {
                changes.entry(name.clone()).or_default().disabled_only += 1;
            }
        }
    }
    changes
}

/// Verify the full original before consulting a potentially paid proposer.
/// Return a fresh environment exactly at the requested decision boundary.
pub fn verified_prefix<E: crate::Environment>(
    episode: &Episode<E::Action>,
    step: usize,
    start: impl Fn(u64) -> E,
) -> Result<E, &'static str>
where
    E::Action: PartialEq,
{
    let trace = &episode.trace;
    if step > trace.steps || trace.steps != trace.actions.len() {
        return Err("invalid trace length");
    }
    let mut env = start(trace.seed);
    let mut menu = Vec::new();
    for a in &trace.actions {
        menu.clear();
        env.legal_actions(&mut menu);
        if env.is_terminal() || !menu.contains(a) {
            return Err("illegal recorded action");
        }
        env.step(a);
    }
    if env.state_hash() != episode.final_hash {
        return Err("replay hash mismatch");
    }
    if step == trace.steps {
        return Ok(env);
    }
    let mut branch = start(trace.seed);
    for a in &trace.actions[..step] {
        branch.step(a);
    }
    Ok(branch)
}

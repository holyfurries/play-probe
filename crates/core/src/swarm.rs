//! Restrict the environment's action menu, including cloned search rollouts.
use crate::{Environment, Outcome, Policy, SeedRng};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, num::NonZeroU64};

/// Bits identify independent action families. Zero marks a mandatory action.
/// Include a mandatory fallback in every nonempty menu to guarantee progress.
pub trait Families: Environment {
    fn families(&self, action: &Self::Action) -> u64;
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Mix {
    All,
    Half,
    Meta,
    Fixed(u64),
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Schedule {
    pub mix: Mix,
    /// None keeps the same subset for the whole episode.
    pub period: Option<NonZeroU64>,
}
impl Schedule {
    pub fn mask(self, seed: u64, step: u64) -> u64 {
        let epoch = self.period.map_or(0, |size| step / size);
        let mut rng =
            SeedRng::new(seed ^ epoch.wrapping_mul(0xd1342543de82ef95) ^ 0x745a6c0b7a312ed3);
        match self.mix {
            Mix::All => u64::MAX,
            Mix::Fixed(mask) => mask,
            Mix::Half => rng.next_u64(),
            Mix::Meta => {
                let density = rng.next_u64();
                let mut mask = 0;
                for bit in 0..64 {
                    if rng.next_u64() < density {
                        mask |= 1 << bit;
                    }
                }
                mask
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Swarm<E> {
    inner: E,
    seed: u64,
    schedule: Schedule,
    step: u64,
    mask: u64,
}
impl<E> Swarm<E> {
    pub fn new(inner: E, seed: u64, schedule: Schedule) -> Self {
        Self {
            inner,
            seed,
            schedule,
            step: 0,
            mask: schedule.mask(seed, 0),
        }
    }
    pub fn inner(&self) -> &E {
        &self.inner
    }
    /// Change adapter preferences between decisions. Advance only via Swarm::step.
    pub fn inner_mut(&mut self) -> &mut E {
        &mut self.inner
    }
    pub fn mask(&self) -> u64 {
        self.mask
    }
}
impl<E: Families> Environment for Swarm<E> {
    type Action = E::Action;
    fn from_seed(seed: u64) -> Self {
        Self::new(
            E::from_seed(seed),
            seed,
            Schedule {
                mix: Mix::Half,
                period: None,
            },
        )
    }
    fn from_seed_with_faults(seed: u64, fault_mask: u64) -> Self {
        Self::new(
            E::from_seed_with_faults(seed, fault_mask),
            seed,
            Schedule {
                mix: Mix::Half,
                period: None,
            },
        )
    }
    fn fault_catalog() -> Vec<crate::FaultSpec> {
        E::fault_catalog()
    }
    fn set_fault_mask(&mut self, fault_mask: u64) -> bool {
        self.inner.set_fault_mask(fault_mask)
    }
    fn reset(&mut self, seed: u64, fault_mask: u64) {
        self.inner.reset(seed, fault_mask);
        self.seed = seed;
        self.step = 0;
        self.mask = self.schedule.mask(seed, 0);
    }
    fn legal_actions(&self, out: &mut Vec<Self::Action>) {
        let start = out.len();
        self.inner.legal_actions(out);
        let mut write = start;
        for read in start..out.len() {
            if self.inner.families(&out[read]) & !self.mask == 0 {
                out.swap(write, read);
                write += 1;
            }
        }
        out.truncate(write);
    }
    fn step(&mut self, action: &Self::Action) {
        assert_eq!(
            self.inner.families(action) & !self.mask,
            0,
            "disabled action family"
        );
        self.inner.step(action);
        self.step += 1;
        if let Some(period) = self.schedule.period
            && self.step.is_multiple_of(period.get())
        {
            self.mask = self.schedule.mask(self.seed, self.step);
        }
    }
    fn is_terminal(&self) -> bool {
        self.inner.is_terminal()
    }
    fn score(&self) -> f64 {
        self.inner.score()
    }
    fn state_hash(&self) -> u64 {
        self.inner.state_hash()
    }
    fn outcome(&self) -> Outcome {
        self.inner.outcome()
    }
    fn metrics(&self) -> BTreeMap<String, f64> {
        self.inner.metrics()
    }
    fn end_reason(&self) -> Option<String> {
        self.inner.end_reason()
    }
    fn coverage_cell(&self) -> Option<u64> {
        self.inner.coverage_cell()
    }
    fn action_family(&self, action: &Self::Action) -> u64 {
        self.inner.families(action)
    }
    fn action_cost(&self, action: &Self::Action) -> u32 {
        self.inner.action_cost(action)
    }
}

/// Adapt a menu-based policy written for the original environment. Use search
/// policies directly on Swarm instead so their simulations see future masks.
#[derive(Clone, Copy, Debug)]
pub struct MenuPolicy<P>(pub P);
impl<E: Families, P: Policy<E>> Policy<Swarm<E>> for MenuPolicy<P> {
    fn on_episode_start(&mut self, seed: u64) {
        self.0.on_episode_start(seed)
    }
    fn select_action(&mut self, env: &Swarm<E>, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        self.0.select_action(env.inner(), actions, rng)
    }
}

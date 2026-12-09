use std::collections::HashMap;

use play_probe_core::{Environment, Policy, SeedRng};

/// Uniformly selects among legal actions.
#[derive(Clone, Copy, Debug, Default)]
pub struct RandomPolicy;

impl<E: Environment> Policy<E> for RandomPolicy {
    fn select_action(&mut self, _env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        rng.next_usize(actions.len())
    }
}

/// Prefers actions whose resulting `state_hash` has been visited fewest times.
#[derive(Clone, Debug, Default)]
pub struct CoverageGuidedPolicy {
    visits: HashMap<u64, u64>,
}

impl CoverageGuidedPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn unique_states_seen(&self) -> usize {
        self.visits.len()
    }
}

impl<E: Environment + Clone> Policy<E> for CoverageGuidedPolicy {
    fn select_action(&mut self, env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        debug_assert!(!actions.is_empty(), "actions must not be empty");
        let mut best_count = u64::MAX;
        let mut best_indices = Vec::new();

        for (index, action) in actions.iter().enumerate() {
            let mut next = env.clone();
            next.step(action);
            let hash = next.state_hash();
            let count = self.visits.get(&hash).copied().unwrap_or(0);
            if count < best_count {
                best_count = count;
                best_indices.clear();
                best_indices.push((index, hash));
            } else if count == best_count {
                best_indices.push((index, hash));
            }
        }

        let pick = rng.next_usize(best_indices.len());
        let (index, hash) = best_indices[pick];
        *self.visits.entry(hash).or_insert(0) += 1;
        index
    }
}

/// Flat Monte Carlo rollout policy for fast deterministic balance and exploit probing.
#[derive(Clone, Copy, Debug)]
pub struct MctsPolicy {
    pub rollouts_per_action: usize,
    pub rollout_depth_max: usize,
}

impl Default for MctsPolicy {
    fn default() -> Self {
        Self {
            rollouts_per_action: 8,
            rollout_depth_max: 16,
        }
    }
}

impl<E: Environment + Clone> Policy<E> for MctsPolicy {
    fn select_action(&mut self, env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        let mut best_index = 0;
        let mut best_mean = f64::NEG_INFINITY;
        let mut rollout_actions = Vec::new();

        for (index, action) in actions.iter().enumerate() {
            let mut total_score = 0.0;
            let rollouts = self.rollouts_per_action.max(1);

            for _ in 0..rollouts {
                let mut sim = env.clone();
                sim.step(action);

                let mut depth = 0;
                while depth < self.rollout_depth_max && !sim.is_terminal() {
                    rollout_actions.clear();
                    sim.legal_actions(&mut rollout_actions);
                    if rollout_actions.is_empty() {
                        break;
                    }
                    let pick = rng.next_usize(rollout_actions.len());
                    sim.step(&rollout_actions[pick]);
                    depth += 1;
                }

                total_score += sim.score();
            }

            let mean = total_score / (rollouts as f64);
            if mean > best_mean {
                best_mean = mean;
                best_index = index;
            }
        }

        best_index
    }
}

/// Scoring function for a typed decision-model consideration.
pub type ScorerFn<E> = Box<dyn Fn(&E, &<E as Environment>::Action) -> f64>;

/// Named, weighted scoring function for a typed decision model.
pub struct Consideration<E: Environment> {
    pub name: &'static str,
    pub weight: f64,
    pub score: ScorerFn<E>,
}

/// Composable utility/decision-model policy (Jev-style typed considerations).
pub struct DecisionModelPolicy<E: Environment> {
    considerations: Vec<Consideration<E>>,
}

impl<E: Environment> Default for DecisionModelPolicy<E> {
    fn default() -> Self {
        Self {
            considerations: Vec::new(),
        }
    }
}

impl<E: Environment> DecisionModelPolicy<E> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_consideration<F>(mut self, name: &'static str, weight: f64, score: F) -> Self
    where
        F: Fn(&E, &E::Action) -> f64 + 'static,
    {
        self.considerations.push(Consideration {
            name,
            weight,
            score: Box::new(score),
        });
        self
    }

    pub fn evaluate(&self, env: &E, action: &E::Action) -> f64 {
        self.considerations
            .iter()
            .map(|c| c.weight * (c.score)(env, action))
            .sum()
    }
}

impl<E: Environment> Policy<E> for DecisionModelPolicy<E> {
    fn select_action(&mut self, env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        let mut best_score = f64::NEG_INFINITY;
        let mut best_indices = Vec::new();

        for (index, action) in actions.iter().enumerate() {
            let value = self.evaluate(env, action);
            if value > best_score {
                best_score = value;
                best_indices.clear();
                best_indices.push(index);
            } else if (value - best_score).abs() <= f64::EPSILON {
                best_indices.push(index);
            }
        }

        let pick = rng.next_usize(best_indices.len());
        best_indices[pick]
    }
}

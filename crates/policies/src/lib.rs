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

/// Deterministic UCT (Upper Confidence Bound for Trees) MCTS policy.
/// Uses dynamic score normalization so `exploration_c` works across any game's score scale.
#[derive(Clone, Copy, Debug)]
pub struct MctsPolicy {
    pub iterations: usize,
    pub rollout_depth_max: usize,
    pub exploration_c: f64,
}

impl Default for MctsPolicy {
    fn default() -> Self {
        Self {
            iterations: 64,
            rollout_depth_max: 12,
            exploration_c: std::f64::consts::SQRT_2,
        }
    }
}

struct UctNode<A> {
    action_index: usize,
    action: Option<A>,
    parent: Option<usize>,
    children: Vec<usize>,
    untried: Vec<(usize, A)>,
    visits: u32,
    value_sum: f64,
}

impl<E: Environment + Clone> Policy<E> for MctsPolicy {
    fn select_action(&mut self, env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        debug_assert!(!actions.is_empty(), "actions must not be empty");
        if actions.len() == 1 {
            return 0;
        }

        let iterations = self.iterations.max(actions.len());
        let mut nodes = Vec::with_capacity(iterations + 1);
        nodes.push(UctNode {
            action_index: 0,
            action: None,
            parent: None,
            children: Vec::new(),
            untried: actions.iter().cloned().enumerate().collect(),
            visits: 0,
            value_sum: 0.0,
        });

        let mut score_min = f64::INFINITY;
        let mut score_max = f64::NEG_INFINITY;
        let mut action_buf = Vec::new();

        for _ in 0..iterations {
            let mut node_idx = 0;
            let mut sim = env.clone();

            // 1. Selection
            while nodes[node_idx].untried.is_empty() && !nodes[node_idx].children.is_empty() {
                let parent_visits = f64::from(nodes[node_idx].visits.max(1));
                let span = (score_max - score_min).max(1.0);
                let mut best_child = nodes[node_idx].children[0];
                let mut best_uct = f64::NEG_INFINITY;

                for &child_idx in &nodes[node_idx].children {
                    let child = &nodes[child_idx];
                    let visits = f64::from(child.visits.max(1));
                    let mean = child.value_sum / visits;
                    let norm_mean = if score_min.is_finite() {
                        (mean - score_min) / span
                    } else {
                        0.0
                    };
                    let uct = norm_mean + self.exploration_c * (parent_visits.ln() / visits).sqrt();
                    if uct > best_uct {
                        best_uct = uct;
                        best_child = child_idx;
                    }
                }

                node_idx = best_child;
                if let Some(ref action) = nodes[node_idx].action {
                    sim.step(action);
                }
            }

            // 2. Expansion
            if !sim.is_terminal() && !nodes[node_idx].untried.is_empty() {
                let pick = rng.next_usize(nodes[node_idx].untried.len());
                let (action_index, action) = nodes[node_idx].untried.swap_remove(pick);
                sim.step(&action);

                action_buf.clear();
                if !sim.is_terminal() {
                    sim.legal_actions(&mut action_buf);
                }
                let child_idx = nodes.len();
                nodes.push(UctNode {
                    action_index,
                    action: Some(action),
                    parent: Some(node_idx),
                    children: Vec::new(),
                    untried: action_buf.drain(..).enumerate().collect(),
                    visits: 0,
                    value_sum: 0.0,
                });
                nodes[node_idx].children.push(child_idx);
                node_idx = child_idx;
            }

            // 3. Rollout
            let mut depth = 0;
            while depth < self.rollout_depth_max && !sim.is_terminal() {
                action_buf.clear();
                sim.legal_actions(&mut action_buf);
                if action_buf.is_empty() {
                    break;
                }
                let pick = rng.next_usize(action_buf.len());
                sim.step(&action_buf[pick]);
                depth += 1;
            }
            let reward = sim.score();
            score_min = score_min.min(reward);
            score_max = score_max.max(reward);

            // 4. Backpropagation
            let mut cur = Some(node_idx);
            while let Some(idx) = cur {
                nodes[idx].visits += 1;
                nodes[idx].value_sum += reward;
                cur = nodes[idx].parent;
            }
        }

        let best_child = nodes[0]
            .children
            .iter()
            .copied()
            .max_by_key(|&c| nodes[c].visits)
            .unwrap_or(0);
        if best_child == 0 {
            0
        } else {
            nodes[best_child].action_index
        }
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

/// Prior probability distribution over legal actions for PUCT-guided search.
pub trait ActionPrior<E: Environment> {
    fn action_priors(&mut self, env: &E, actions: &[E::Action]) -> Vec<f64>;
}

impl<E: Environment> ActionPrior<E> for DecisionModelPolicy<E> {
    fn action_priors(&mut self, env: &E, actions: &[E::Action]) -> Vec<f64> {
        debug_assert!(!actions.is_empty(), "actions must not be empty");
        let scores: Vec<f64> = actions.iter().map(|a| self.evaluate(env, a)).collect();
        let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|s| (s - max_score).exp()).collect();
        let sum: f64 = exps.iter().sum();
        if sum > 0.0 && sum.is_finite() {
            exps.into_iter().map(|e| e / sum).collect()
        } else {
            vec![1.0 / (actions.len() as f64); actions.len()]
        }
    }
}

/// PUCT MCTS guided by an `ActionPrior` (such as `DecisionModelPolicy` or `JevPolicy`).
pub struct GuidedMctsPolicy<P> {
    pub prior: P,
    pub iterations: usize,
    pub rollout_depth_max: usize,
    pub exploration_c: f64,
}

impl<P> GuidedMctsPolicy<P> {
    pub fn new(prior: P) -> Self {
        Self {
            prior,
            iterations: 48,
            rollout_depth_max: 10,
            exploration_c: std::f64::consts::SQRT_2,
        }
    }
}

struct PuctNode<A> {
    action_index: usize,
    action: Option<A>,
    prior: f64,
    parent: Option<usize>,
    children: Vec<usize>,
    untried: Vec<(usize, A, f64)>,
    visits: u32,
    value_sum: f64,
}

impl<E: Environment + Clone, P: ActionPrior<E>> Policy<E> for GuidedMctsPolicy<P> {
    fn select_action(&mut self, env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        debug_assert!(!actions.is_empty(), "actions must not be empty");
        if actions.len() == 1 {
            return 0;
        }

        let root_priors = self.prior.action_priors(env, actions);
        debug_assert_eq!(root_priors.len(), actions.len());

        let mut root_untried: Vec<(usize, E::Action, f64)> = actions
            .iter()
            .cloned()
            .enumerate()
            .zip(root_priors)
            .map(|((idx, action), p)| (idx, action, p))
            .collect();
        // Sort ascending so `pop()` expands highest-prior actions first.
        root_untried.sort_by(|a, b| a.2.total_cmp(&b.2));

        let iterations = self.iterations.max(actions.len());
        let mut nodes = Vec::with_capacity(iterations + 1);
        nodes.push(PuctNode {
            action_index: 0,
            action: None,
            prior: 1.0,
            parent: None,
            children: Vec::new(),
            untried: root_untried,
            visits: 0,
            value_sum: 0.0,
        });

        let mut score_min = f64::INFINITY;
        let mut score_max = f64::NEG_INFINITY;
        let mut action_buf = Vec::new();

        for _ in 0..iterations {
            let mut node_idx = 0;
            let mut sim = env.clone();

            while nodes[node_idx].untried.is_empty() && !nodes[node_idx].children.is_empty() {
                let parent = &nodes[node_idx];
                let parent_visits = f64::from(parent.visits.max(1));
                let parent_sqrt = parent_visits.sqrt();
                let span = (score_max - score_min).max(1.0);
                let parent_norm_mean = if parent.visits > 0 && score_min.is_finite() {
                    ((parent.value_sum / parent_visits) - score_min) / span
                } else {
                    0.5
                };
                // First Play Urgency (KataGo-style): unvisited children inherit a slightly
                // discounted parent value instead of 0.0 so high-prior moves get explored first.
                let fpu = (parent_norm_mean - 0.1).max(0.0);
                let mut best_child = parent.children[0];
                let mut best_puct = f64::NEG_INFINITY;

                for &child_idx in &parent.children {
                    let child = &nodes[child_idx];
                    let visits = f64::from(child.visits);
                    let norm_mean = if child.visits > 0 && score_min.is_finite() {
                        ((child.value_sum / visits) - score_min) / span
                    } else {
                        fpu
                    };
                    let puct =
                        norm_mean + self.exploration_c * child.prior * parent_sqrt / (1.0 + visits);
                    if puct > best_puct {
                        best_puct = puct;
                        best_child = child_idx;
                    }
                }

                node_idx = best_child;
                if let Some(ref action) = nodes[node_idx].action {
                    sim.step(action);
                }
            }

            if !sim.is_terminal()
                && let Some((action_index, action, prior)) = nodes[node_idx].untried.pop()
            {
                sim.step(&action);
                action_buf.clear();
                if !sim.is_terminal() {
                    sim.legal_actions(&mut action_buf);
                }
                let child_uniform = if action_buf.is_empty() {
                    0.0
                } else {
                    1.0 / (action_buf.len() as f64)
                };
                let child_idx = nodes.len();
                nodes.push(PuctNode {
                    action_index,
                    action: Some(action),
                    prior,
                    parent: Some(node_idx),
                    children: Vec::new(),
                    untried: action_buf
                        .drain(..)
                        .enumerate()
                        .map(|(i, a)| (i, a, child_uniform))
                        .collect(),
                    visits: 0,
                    value_sum: 0.0,
                });
                nodes[node_idx].children.push(child_idx);
                node_idx = child_idx;
            }

            let mut depth = 0;
            while depth < self.rollout_depth_max && !sim.is_terminal() {
                action_buf.clear();
                sim.legal_actions(&mut action_buf);
                if action_buf.is_empty() {
                    break;
                }
                let pick = rng.next_usize(action_buf.len());
                sim.step(&action_buf[pick]);
                depth += 1;
            }
            let reward = sim.score();
            score_min = score_min.min(reward);
            score_max = score_max.max(reward);

            let mut cur = Some(node_idx);
            while let Some(idx) = cur {
                nodes[idx].visits += 1;
                nodes[idx].value_sum += reward;
                cur = nodes[idx].parent;
            }
        }

        let best_child = nodes[0]
            .children
            .iter()
            .copied()
            .max_by_key(|&c| nodes[c].visits)
            .unwrap_or(0);
        if best_child == 0 {
            0
        } else {
            nodes[best_child].action_index
        }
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

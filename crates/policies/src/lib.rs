use play_probe_core::{Environment, Policy, SeedRng};

/// Uniformly selects among legal actions (baseline and fast fuzzer).
#[derive(Clone, Copy, Debug, Default)]
pub struct RandomPolicy;

impl<E: Environment> Policy<E> for RandomPolicy {
    fn select_action(&mut self, _env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        rng.next_usize(actions.len())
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

/// Prior probability distribution over legal actions for PUCT-guided search.
pub trait ActionPrior<E: Environment> {
    fn action_priors(&mut self, env: &E, actions: &[E::Action]) -> Vec<f64>;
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

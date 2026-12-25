pub mod evolution;
pub mod explore;
pub mod macros;
pub mod search;

use play_probe_core::{Environment, Policy, SeedRng};

/// Choose a strategy at the first decision and every interval thereafter.
/// Execute against the current legal menu, not the one at planning time.
pub struct Hierarchy<S, Plan, Act> {
    interval: std::num::NonZeroUsize,
    remaining: usize,
    strategy: Option<S>,
    plan: Plan,
    act: Act,
}
impl<S, Plan, Act> Hierarchy<S, Plan, Act> {
    pub fn new(interval: std::num::NonZeroUsize, plan: Plan, act: Act) -> Self {
        Self {
            interval,
            remaining: 0,
            strategy: None,
            plan,
            act,
        }
    }
    pub fn strategy(&self) -> Option<&S> {
        self.strategy.as_ref()
    }
}
impl<E: Environment, S, Plan, Act> Policy<E> for Hierarchy<S, Plan, Act>
where
    Plan: FnMut(&E, &[E::Action], &mut SeedRng) -> S,
    Act: FnMut(&S, &E, &[E::Action], &mut SeedRng) -> usize,
{
    fn on_episode_start(&mut self, _: u64) {
        self.strategy = None;
        self.remaining = 0;
    }
    fn select_action(&mut self, env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        if self.remaining == 0 {
            self.strategy = Some((self.plan)(env, actions, rng));
            self.remaining = self.interval.get();
        }
        self.remaining -= 1;
        (self.act)(self.strategy.as_ref().unwrap(), env, actions, rng)
    }
}

/// Uniformly selects among legal actions (baseline and fast fuzzer).
#[derive(Clone, Copy, Debug, Default)]
pub struct RandomPolicy;

impl<E: Environment> Policy<E> for RandomPolicy {
    fn select_action(&mut self, _env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        rng.next_usize(actions.len())
    }
}

/// Deterministic inverse-quadratic sampling weight for [`Environment::action_cost`].
/// Keeps every legal action reachable (`>= 1`) while heavily favoring low-effort actions
/// whenever an environment defines a cost gradient.
pub fn action_parsimony_weight(cost: u32) -> u64 {
    let denom = 2_u64.saturating_add(u64::from(cost.min(1000)));
    (4096_u64 / denom.saturating_mul(denom)).max(1)
}

/// Temporally coherent random policy that holds a chosen action for a bounded
/// random burst before switching. Avoids Brownian-motion stalling in spatial
/// and real-time games while degrading to [`RandomPolicy`] when
/// `hold_steps_max == 1`.
#[derive(Clone, Debug)]
pub struct StickyRandomPolicy<A> {
    hold_steps_max: usize,
    cost_weighted: bool,
    held_action: Option<A>,
    held_cost: u32,
    remaining_steps: usize,
}

impl<A> StickyRandomPolicy<A> {
    pub fn new(hold_steps_max: usize) -> Self {
        assert!(hold_steps_max > 0, "hold_steps_max must be positive");
        Self {
            hold_steps_max,
            cost_weighted: false,
            held_action: None,
            held_cost: 0,
            remaining_steps: 0,
        }
    }

    /// Creates a sticky policy that weights legal actions inversely by
    /// [`Environment::action_cost`] and cuts a held burst short if its action
    /// becomes more expensive mid-burst (for example, attacking after a target
    /// leaves range).
    pub fn cost_weighted(hold_steps_max: usize) -> Self {
        Self::new(hold_steps_max).with_cost_weighting(true)
    }

    pub fn with_cost_weighting(mut self, enabled: bool) -> Self {
        self.cost_weighted = enabled;
        self
    }

    pub fn hold_steps_max(&self) -> usize {
        self.hold_steps_max
    }

    pub fn is_cost_weighted(&self) -> bool {
        self.cost_weighted
    }
}

fn pick_sticky_index<E: Environment>(
    env: &E,
    actions: &[E::Action],
    cost_weighted: bool,
    rng: &mut SeedRng,
) -> usize {
    if !cost_weighted || actions.len() <= 1 {
        return rng.next_usize(actions.len());
    }
    let first_cost = env.action_cost(&actions[0]);
    if actions[1..]
        .iter()
        .all(|a| env.action_cost(a) == first_cost)
    {
        return rng.next_usize(actions.len());
    }
    let total_weight: u64 = actions
        .iter()
        .map(|a| action_parsimony_weight(env.action_cost(a)))
        .sum();
    let mut pick = rng.next_u64() % total_weight;
    for (idx, action) in actions.iter().enumerate() {
        let weight = action_parsimony_weight(env.action_cost(action));
        if pick < weight {
            return idx;
        }
        pick -= weight;
    }
    actions.len() - 1
}

impl<E: Environment> Policy<E> for StickyRandomPolicy<E::Action>
where
    E::Action: PartialEq,
{
    fn on_episode_start(&mut self, _seed: u64) {
        self.held_action = None;
        self.held_cost = 0;
        self.remaining_steps = 0;
    }

    fn select_action(&mut self, env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        debug_assert!(!actions.is_empty(), "actions must not be empty");
        if self.hold_steps_max == 1 {
            return pick_sticky_index(env, actions, self.cost_weighted, rng);
        }
        if self.remaining_steps > 0
            && let Some(ref held) = self.held_action
            && let Some(index) = actions.iter().position(|action| action == held)
            && (!self.cost_weighted || env.action_cost(&actions[index]) <= self.held_cost)
        {
            self.remaining_steps -= 1;
            return index;
        }
        let index = pick_sticky_index(env, actions, self.cost_weighted, rng);
        self.held_action = Some(actions[index].clone());
        self.held_cost = if self.cost_weighted {
            env.action_cost(&actions[index])
        } else {
            0
        };
        let burst_steps = 1 + rng.next_usize(self.hold_steps_max);
        self.remaining_steps = burst_steps - 1;
        index
    }
}

/// Skill and curiosity presets for `MctsPolicy` and `GuidedMctsPolicy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchProfile {
    /// Low search budget and shallow rollouts (approximates a casual player).
    Casual,
    /// Medium search budget with standard UCT exploration.
    Balanced,
    /// High search budget and deeper rollouts (min-maxer / exploit hunter).
    Optimizer,
    /// High exploration constant to probe under-visited lines and edge cases.
    Explorer,
}

impl SearchProfile {
    pub const ALL: [Self; 4] = [
        Self::Casual,
        Self::Balanced,
        Self::Optimizer,
        Self::Explorer,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Casual => "Casual",
            Self::Balanced => "Balanced",
            Self::Optimizer => "Optimizer",
            Self::Explorer => "Explorer",
        }
    }

    pub fn params(self) -> (usize, usize, f64) {
        match self {
            Self::Casual => (12, 4, 1.0),
            Self::Balanced => (48, 10, std::f64::consts::SQRT_2),
            Self::Optimizer => (128, 16, std::f64::consts::SQRT_2),
            Self::Explorer => (64, 10, 2.5),
        }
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

impl MctsPolicy {
    pub fn from_profile(profile: SearchProfile) -> Self {
        let (iterations, rollout_depth_max, exploration_c) = profile.params();
        Self {
            iterations,
            rollout_depth_max,
            exploration_c,
        }
    }
}

impl Default for MctsPolicy {
    fn default() -> Self {
        Self::from_profile(SearchProfile::Balanced)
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
        self.select_from(|| env.clone(), actions, rng, Environment::score)
    }
}

impl MctsPolicy {
    /// Rebuild the same decision state for each rollout, including for non-Clone
    /// simulators. The root menu may deliberately omit the original choice.
    pub fn select_from<E: Environment>(
        &self,
        mut rebuild: impl FnMut() -> E,
        actions: &[E::Action],
        rng: &mut SeedRng,
        evaluate: impl Fn(&E) -> f64,
    ) -> usize {
        assert!(!actions.is_empty(), "actions must not be empty");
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
            let mut sim = rebuild();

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
            let reward = evaluate(&sim);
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
        Self::with_profile(prior, SearchProfile::Balanced)
    }

    pub fn with_profile(prior: P, profile: SearchProfile) -> Self {
        let (iterations, rollout_depth_max, exploration_c) = profile.params();
        Self {
            prior,
            iterations,
            rollout_depth_max,
            exploration_c,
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

impl<E, P> ActionPrior<play_probe_core::swarm::Swarm<E>> for play_probe_core::swarm::MenuPolicy<P>
where
    E: play_probe_core::swarm::Families,
    P: ActionPrior<E>,
{
    fn action_priors(
        &mut self,
        env: &play_probe_core::swarm::Swarm<E>,
        actions: &[E::Action],
    ) -> Vec<f64> {
        self.0.action_priors(env.inner(), actions)
    }
}

//! TypeSafe System One (Jev) policy and PUCT prior for `play-probe`.
//!
//! Uses `TYPESAFE_API_KEY` via [`JevPolicy::from_env`], or a self-hosted System One
//! backend via [`JevPolicy::local`]. Enable the `async` feature for bounded
//! concurrent multi-seed campaigns via [`run_async_campaign`].

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use jev::{ChoiceAnswer, State, TypeSafeClient, TypeSafeError};
use play_probe_core::{
    Assertions, CampaignConfig, CampaignReport, Environment, Policy, SeedRng, run_campaign,
};
use play_probe_policies::ActionPrior;

pub use jev;

/// Projects a deterministic `Environment` and its actions into Jev `State` and labels.
pub trait JevDescribe: Environment {
    fn describe_state(&self) -> State;
    fn describe_action(&self, action: &Self::Action) -> String;
}

/// Player personality / playstyle framing appended to Jev's decision instructions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Playstyle {
    pub name: String,
    pub directive: String,
}

impl Playstyle {
    pub fn custom(name: impl Into<String>, directive: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            directive: directive.into(),
        }
    }

    pub fn aggressive() -> Self {
        Self::custom(
            "Aggressive",
            "Playstyle: Aggressive. Favor high-tempo offense, early pressure, and taking risks for immediate advantage.",
        )
    }

    pub fn defensive() -> Self {
        Self::custom(
            "Defensive",
            "Playstyle: Defensive. Favor safety, survival, risk reduction, and reliable defenses over risky plays.",
        )
    }

    pub fn balanced() -> Self {
        Self::custom(
            "Balanced",
            "Playstyle: Balanced. Weigh short-term safety and long-term scaling evenly.",
        )
    }

    pub fn greedy() -> Self {
        Self::custom(
            "Greedy",
            "Playstyle: Greedy. Maximize long-term economy, scaling, and high-ceiling combos even at short-term risk.",
        )
    }

    pub fn format_instructions(&self, base_instructions: &str) -> String {
        format!("{base_instructions} {}", self.directive)
    }
}

/// Named campaign reports returned by [`run_playstyle_cohort`].
pub type CohortReports<A> = Vec<(String, CampaignReport<A>)>;

/// Runs a cohort of playstyles on the same seeds under a shared `RequestBudget`.
/// Each playstyle keeps its own `PriorCache` so different personas never reuse each other's priors.
pub fn run_playstyle_cohort<E, F>(
    config: &CampaignConfig,
    base_instructions: &str,
    playstyles: &[Playstyle],
    budget: RequestBudget,
    mut check: F,
) -> Result<CohortReports<E::Action>, TypeSafeError>
where
    E: JevDescribe,
    F: FnMut(&E, &mut Assertions),
{
    let mut results = Vec::with_capacity(playstyles.len());
    for style in playstyles {
        let mut policy = JevPolicy::from_env(style.format_instructions(base_instructions))?
            .with_budget(budget.clone());
        let report = run_campaign::<E, _, _>(config, &mut policy, &mut check);
        results.push((style.name.clone(), report));
    }
    Ok(results)
}

impl<E: JevDescribe + play_probe_core::swarm::Families> JevDescribe
    for play_probe_core::swarm::Swarm<E>
{
    fn describe_state(&self) -> State {
        self.inner().describe_state()
    }
    fn describe_action(&self, a: &Self::Action) -> String {
        self.inner().describe_action(a)
    }
}

fn cache_key<E: JevDescribe>(env: &E, actions: &[E::Action], instructions: &str) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut key = DefaultHasher::new();
    std::any::type_name::<E>().hash(&mut key);
    instructions.hash(&mut key);
    env.state_hash().hash(&mut key);
    for action in actions {
        env.describe_action(action).hash(&mut key);
    }
    key.finish()
}

/// Share only within one model. Keys include state, instructions and ordered action labels.
pub type PriorCache = Arc<Mutex<HashMap<u64, Vec<f64>>>>;

/// Shared request budget counter so paid API usage can be hard-capped.
#[derive(Clone, Debug, Default)]
pub struct RequestBudget {
    used: Arc<AtomicUsize>,
    stats: Arc<Mutex<RequestStats>>,
    max_requests: Option<usize>,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct RequestStats {
    pub successes: usize,
    pub errors: usize,
    pub cache_hits: usize,
    pub exhausted: usize,
    pub latency_ms: u128,
}
impl RequestStats {
    pub fn fallbacks(&self) -> usize {
        self.errors + self.exhausted
    }
    pub fn require_clean(&self) {
        assert!(
            self.successes > 0 && self.fallbacks() == 0,
            "invalid Jev campaign: {self:?}"
        );
    }
}
impl RequestBudget {
    pub fn stats(&self) -> RequestStats {
        *self.stats.lock().unwrap()
    }
    fn hit(&self) {
        self.stats.lock().unwrap().cache_hits += 1;
    }
    fn record(&self, start: std::time::Instant, ok: bool) {
        let mut stats = self.stats.lock().unwrap();
        stats.latency_ms += start.elapsed().as_millis();
        if ok {
            stats.successes += 1;
        } else {
            stats.errors += 1;
        }
    }
    pub fn unlimited() -> Self {
        Self::default()
    }

    pub fn capped(max_requests: usize) -> Self {
        Self {
            max_requests: Some(max_requests),
            ..Self::default()
        }
    }

    /// Atomically reserves one request slot. Returns `false` once `max_requests` is reached.
    pub fn try_acquire(&self) -> bool {
        let Some(limit) = self.max_requests else {
            self.used.fetch_add(1, Ordering::Relaxed);
            return true;
        };
        let mut current = self.used.load(Ordering::Relaxed);
        while current < limit {
            match self.used.compare_exchange_weak(
                current,
                current + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
        self.stats.lock().unwrap().exhausted += 1;
        false
    }

    pub fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    pub fn max_requests(&self) -> Option<usize> {
        self.max_requests
    }
}

/// Policy and PUCT prior backed by TypeSafe's Jev System One API.
pub struct JevPolicy {
    client: TypeSafeClient,
    instructions: String,
    cache: PriorCache,
    budget: RequestBudget,
}

impl JevPolicy {
    /// Creates a policy authenticated with `TYPESAFE_API_KEY` from the environment.
    pub fn from_env(instructions: impl Into<String>) -> Result<Self, TypeSafeError> {
        Ok(Self {
            client: TypeSafeClient::from_env()?,
            instructions: instructions.into(),
            cache: Arc::new(Mutex::new(HashMap::new())),
            budget: RequestBudget::unlimited(),
        })
    }

    /// Creates a policy targeting a self-hosted System One backend without an API key.
    pub fn local(
        endpoint: impl Into<String>,
        model: impl Into<String>,
        instructions: impl Into<String>,
    ) -> Result<Self, TypeSafeError> {
        Ok(Self {
            client: TypeSafeClient::local(endpoint, model)?,
            instructions: instructions.into(),
            cache: Arc::new(Mutex::new(HashMap::new())),
            budget: RequestBudget::unlimited(),
        })
    }

    /// Shares an existing prior cache across policies or campaigns.
    pub fn with_cache(mut self, cache: PriorCache) -> Self {
        self.cache = cache;
        self
    }

    /// Applies a hard cap on outbound Jev API requests. Once exhausted, the policy
    /// falls back to uniform priors without making further network calls.
    pub fn with_max_requests(mut self, max_requests: usize) -> Self {
        self.budget = RequestBudget::capped(max_requests);
        self
    }

    pub fn with_budget(mut self, budget: RequestBudget) -> Self {
        self.budget = budget;
        self
    }

    pub fn cache(&self) -> PriorCache {
        Arc::clone(&self.cache)
    }

    pub fn requests_used(&self) -> usize {
        self.budget.used()
    }

    fn query_choice<E: JevDescribe>(
        &self,
        env: &E,
        actions: &[E::Action],
    ) -> Result<ChoiceAnswer, TypeSafeError> {
        let state = env.describe_state();
        let labels: Vec<String> = actions.iter().map(|a| env.describe_action(a)).collect();
        self.choose_labels(&state, &labels)
    }

    /// Ask once per strategic interval, not once per simulator step. None
    /// indicates no budget or an empty menu. Service errors are not decisions.
    pub fn strategy(
        &self,
        state: &State,
        labels: &[String],
    ) -> Result<Option<usize>, TypeSafeError> {
        if labels.is_empty() {
            return Ok(None);
        }
        if labels.len() == 1 {
            return Ok(Some(0));
        }
        if !self.budget.try_acquire() {
            return Ok(None);
        }
        let start = std::time::Instant::now();
        let result = self.choose_labels(state, labels);
        self.budget.record(start, result.is_ok());
        result.map(|answer| {
            Some(best_index_from_priors(&priors_from_answer(
                &answer,
                labels.len(),
            )))
        })
    }
    fn choose_labels(
        &self,
        state: &State,
        labels: &[String],
    ) -> Result<ChoiceAnswer, TypeSafeError> {
        let ids: Vec<_> = (0..labels.len()).map(|i| format!("a{i}")).collect();
        let criteria: Vec<(&str, &str)> = ids
            .iter()
            .zip(labels.iter())
            .map(|(id, label)| (id.as_str(), label.as_str()))
            .collect();
        self.client.choose(state, &self.instructions, &criteria)
    }
}

fn priors_from_answer(answer: &ChoiceAnswer, action_count: usize) -> Vec<f64> {
    let uniform = 1.0 / (action_count as f64);
    (0..action_count)
        .map(|i| {
            let key = format!("a{i}");
            answer
                .probabilities
                .get(&key)
                .copied()
                .unwrap_or(uniform)
                .max(0.0)
        })
        .collect()
}

fn best_index_from_priors(priors: &[f64]) -> usize {
    priors
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx)
}

impl<E: JevDescribe> Policy<E> for JevPolicy {
    fn select_action(&mut self, env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        debug_assert!(!actions.is_empty(), "actions must not be empty");
        if actions.len() == 1 {
            return 0;
        }
        let priors = self.action_priors(env, actions);
        if priors.len() == actions.len() {
            best_index_from_priors(&priors)
        } else {
            rng.next_usize(actions.len())
        }
    }
}

impl<E: JevDescribe> ActionPrior<E> for JevPolicy {
    fn action_priors(&mut self, env: &E, actions: &[E::Action]) -> Vec<f64> {
        debug_assert!(!actions.is_empty(), "actions must not be empty");
        let hash = cache_key(env, actions, &self.instructions);
        if let Ok(guard) = self.cache.lock()
            && let Some(cached) = guard.get(&hash)
            && cached.len() == actions.len()
        {
            self.budget.hit();
            return cached.clone();
        }

        let uniform = 1.0 / (actions.len() as f64);
        if !self.budget.try_acquire() {
            return vec![uniform; actions.len()];
        }
        let start = std::time::Instant::now();
        let answer = self.query_choice(env, actions);
        self.budget.record(start, answer.is_ok());
        let priors = match answer {
            Ok(answer) => priors_from_answer(&answer, actions.len()),
            Err(_) => return vec![uniform; actions.len()],
        };

        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(hash, priors.clone());
        }
        priors
    }
}

#[cfg(feature = "async")]
pub mod concurrent {
    use std::sync::Arc;

    use jev::AsyncTypeSafeClient;
    use play_probe_core::{
        Assertions, CampaignConfig, CampaignReport, Episode, PropertyKind, SeedRng,
    };
    use tokio::sync::Semaphore;

    use super::{
        JevDescribe, PriorCache, RequestBudget, best_index_from_priors, priors_from_answer,
    };

    /// Runs a multi-seed campaign concurrently with bounded in-flight Jev API requests,
    /// a shared `RequestBudget` cap, and a shared menu-aware prior cache.
    pub async fn run_async_campaign<E, F>(
        config: CampaignConfig,
        client: Arc<AsyncTypeSafeClient>,
        instructions: Arc<String>,
        max_in_flight: usize,
        budget: RequestBudget,
        cache: PriorCache,
        check: Arc<F>,
    ) -> CampaignReport<E::Action>
    where
        E: JevDescribe + Send + 'static,
        E::Action: Send + 'static,
        F: Fn(&E, &mut Assertions) + Send + Sync + 'static,
    {
        let semaphore = Arc::new(Semaphore::new(max_in_flight.max(1)));
        let mut handles = Vec::with_capacity(config.seed_count as usize);

        for offset in 0..config.seed_count {
            let seed = config.seed_start.wrapping_add(offset);
            let client = Arc::clone(&client);
            let instructions = Arc::clone(&instructions);
            let semaphore = Arc::clone(&semaphore);
            let budget = budget.clone();
            let cache = Arc::clone(&cache);
            let check = Arc::clone(&check);

            handles.push(tokio::spawn(async move {
                let mut env = E::from_seed(seed);
                let mut rng = SeedRng::new(seed ^ 0xa076_1d64_78bd_642f);
                let mut assertions = Assertions::default();
                let mut trace_actions = Vec::new();
                let mut actions_buf = Vec::new();

                check(&env, &mut assertions);
                let mut steps = 0;

                while steps < config.max_steps_per_episode && !env.is_terminal() {
                    actions_buf.clear();
                    env.legal_actions(&mut actions_buf);
                    if actions_buf.is_empty() {
                        break;
                    }

                    let index = if actions_buf.len() == 1 {
                        0
                    } else {
                        let hash = super::cache_key(&env, &actions_buf, &instructions);
                        let cached = cache
                            .lock()
                            .ok()
                            .and_then(|g| g.get(&hash).cloned())
                            .filter(|v| v.len() == actions_buf.len());

                        let priors = if let Some(priors) = cached {
                            budget.hit();
                            priors
                        } else if !budget.try_acquire() {
                            vec![1.0 / (actions_buf.len() as f64); actions_buf.len()]
                        } else {
                            let state = env.describe_state();
                            let ids: Vec<String> =
                                (0..actions_buf.len()).map(|i| format!("a{i}")).collect();
                            let labels: Vec<String> =
                                actions_buf.iter().map(|a| env.describe_action(a)).collect();
                            let criteria: Vec<(&str, &str)> = ids
                                .iter()
                                .zip(labels.iter())
                                .map(|(id, label)| (id.as_str(), label.as_str()))
                                .collect();

                            let _permit = semaphore.acquire().await;
                            let start = std::time::Instant::now();
                            let result = client.choose(&state, &instructions, &criteria).await;
                            budget.record(start, result.is_ok());
                            let valid = result.is_ok();
                            let computed = match result {
                                Ok(answer) => priors_from_answer(&answer, actions_buf.len()),
                                Err(_) => {
                                    vec![1.0 / (actions_buf.len() as f64); actions_buf.len()]
                                }
                            };
                            if valid && let Ok(mut guard) = cache.lock() {
                                guard.insert(hash, computed.clone());
                            }
                            computed
                        };

                        if priors.len() == actions_buf.len() {
                            best_index_from_priors(&priors)
                        } else {
                            rng.next_usize(actions_buf.len())
                        }
                    };

                    let chosen = actions_buf[index].clone();
                    env.step(&chosen);
                    trace_actions.push(chosen);
                    steps += 1;
                    assertions.at_step(steps);
                    check(&env, &mut assertions);
                }

                let episode = Episode::finish(
                    &env,
                    seed,
                    trace_actions,
                    &assertions,
                    config.max_steps_per_episode,
                );
                (episode, assertions)
            }));
        }

        let mut episodes = Vec::new();
        let mut merged = Assertions::default();
        let mut failing_traces = Vec::new();
        let mut episode_scores = Vec::with_capacity(config.seed_count as usize);
        let mut score_min = f64::INFINITY;
        let mut score_max = f64::NEG_INFINITY;
        let mut score_sum = 0.0;
        let mut completed = 0_u64;

        for handle in handles {
            let (episode, episode_assertions) = handle.await.expect("interrupted Jev campaign");
            let seed = episode.trace.seed;
            let score = episode.trace.terminal_score;
            completed += 1;
            episode_scores.push((seed, score));
            score_min = score_min.min(score);
            score_max = score_max.max(score);
            score_sum += score;
            if episode_assertions
                .properties()
                .values()
                .any(|s| s.kind == PropertyKind::Always && s.failed_count > 0)
            {
                failing_traces.push(episode.trace.clone());
            }
            episodes.push(episode);
            merged.merge(episode_assertions);
        }
        CampaignReport {
            episodes,
            episodes_run: completed,
            assertions: merged,
            failing_traces,
            score_min: if completed > 0 { score_min } else { 0.0 },
            score_max: if completed > 0 { score_max } else { 0.0 },
            score_mean: if completed > 0 {
                score_sum / (completed as f64)
            } else {
                0.0
            },
            episode_scores,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Menu;
    impl Environment for Menu {
        type Action = u8;
        fn from_seed(_: u64) -> Self {
            Self
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            out.extend([0, 1, 2]);
        }
        fn step(&mut self, _: &u8) {}
        fn is_terminal(&self) -> bool {
            false
        }
        fn score(&self) -> f64 {
            0.
        }
        fn state_hash(&self) -> u64 {
            7
        }
    }
    impl JevDescribe for Menu {
        fn describe_state(&self) -> State {
            unreachable!()
        }
        fn describe_action(&self, a: &u8) -> String {
            a.to_string()
        }
    }
    #[test]
    fn equal_size_menus_and_playstyles_do_not_alias() {
        let key = cache_key(&Menu, &[0, 1], "a");
        let mut policy = JevPolicy::local("http://localhost:1", "mock", "a")
            .unwrap()
            .with_max_requests(0);
        policy.cache().lock().unwrap().insert(key, vec![1., 0.]);
        assert_eq!(policy.action_priors(&Menu, &[0, 1]), [1., 0.]);
        for actions in [[1, 0], [0, 2]] {
            assert_eq!(policy.action_priors(&Menu, &actions), [0.5, 0.5]);
        }
        assert_ne!(key, cache_key(&Menu, &[0, 1], "b"));
        assert_eq!(
            policy
                .strategy(
                    &State::detailed("test", &[]),
                    &["hold".into(), "move".into()]
                )
                .unwrap(),
            None
        );
        assert_eq!(policy.requests_used(), 0);
    }
}

//! TypeSafe System One (Jev) policy and PUCT prior for `play-probe`.
//!
//! Uses `TYPESAFE_API_KEY` via [`JevPolicy::from_env`], or a self-hosted System One
//! backend via [`JevPolicy::local`].

use jev::{State, TypeSafeClient, TypeSafeError};
use play_probe_core::{Environment, Policy, SeedRng};
use play_probe_policies::ActionPrior;

pub use jev;

/// Projects a deterministic `Environment` and its actions into Jev `State` and labels.
pub trait JevDescribe: Environment {
    fn describe_state(&self) -> State;
    fn describe_action(&self, action: &Self::Action) -> String;
}

/// Policy and PUCT prior backed by TypeSafe's Jev System One API.
pub struct JevPolicy {
    client: TypeSafeClient,
    instructions: String,
}

impl JevPolicy {
    /// Creates a policy authenticated with `TYPESAFE_API_KEY` from the environment.
    pub fn from_env(instructions: impl Into<String>) -> Result<Self, TypeSafeError> {
        Ok(Self {
            client: TypeSafeClient::from_env()?,
            instructions: instructions.into(),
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
        })
    }

    fn query_choice<E: JevDescribe>(
        &self,
        env: &E,
        actions: &[E::Action],
    ) -> Result<jev::ChoiceAnswer, TypeSafeError> {
        let state = env.describe_state();
        let ids: Vec<String> = (0..actions.len()).map(|i| format!("a{i}")).collect();
        let labels: Vec<String> = actions.iter().map(|a| env.describe_action(a)).collect();
        let criteria: Vec<(&str, &str)> = ids
            .iter()
            .zip(labels.iter())
            .map(|(id, label)| (id.as_str(), label.as_str()))
            .collect();
        self.client.choose(&state, &self.instructions, &criteria)
    }
}

impl<E: JevDescribe> Policy<E> for JevPolicy {
    fn select_action(&mut self, env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize {
        debug_assert!(!actions.is_empty(), "actions must not be empty");
        if actions.len() == 1 {
            return 0;
        }
        match self.query_choice(env, actions) {
            Ok(answer) => answer
                .choice
                .strip_prefix('a')
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&i| i < actions.len())
                .unwrap_or_else(|| rng.next_usize(actions.len())),
            Err(_) => rng.next_usize(actions.len()),
        }
    }
}

impl<E: JevDescribe> ActionPrior<E> for JevPolicy {
    fn action_priors(&mut self, env: &E, actions: &[E::Action]) -> Vec<f64> {
        debug_assert!(!actions.is_empty(), "actions must not be empty");
        let uniform = 1.0 / (actions.len() as f64);
        match self.query_choice(env, actions) {
            Ok(answer) => (0..actions.len())
                .map(|i| {
                    let key = format!("a{i}");
                    answer
                        .probabilities
                        .get(&key)
                        .copied()
                        .unwrap_or(uniform)
                        .max(0.0)
                })
                .collect(),
            Err(_) => vec![uniform; actions.len()],
        }
    }
}

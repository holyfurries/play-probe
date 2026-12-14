//! Bounded search over input histories. Environments need not support cloning or snapshots.
use play_probe_core::{Environment, Policy, SeedRng, Trace};

#[derive(Clone, Copy)]
pub struct Budget {
    pub attempts: usize,
    pub steps_per_attempt: usize,
    pub checkpoint_interval: usize,
    pub cells: usize,
}

pub struct Solution<A> {
    pub trace: Trace<A>,
    pub final_hash: u64,
    pub attempts: usize,
    pub replayed_steps: usize,
}

struct Prefix<K, A> {
    cell: K,
    priority: i64,
    actions: Vec<A>,
    hash: u64,
}

/// Keep the highest-priority prefix for each user-defined coverage cell.
/// Alternate exploitation with sampling older prefixes and fresh starts.
/// Each attempt gets a new policy for its suffix, not the old policy's hidden state.
/// The budget includes replay. At most cells * steps_per_attempt actions are retained.
pub fn solve<E: Environment, K: Eq, P: Policy<E>>(
    seed: u64,
    budget: Budget,
    mut policy: impl FnMut(&mut SeedRng) -> P,
    mut progress: impl FnMut(&E) -> (K, i64),
    mut goal: impl FnMut(&E) -> bool,
) -> Option<Solution<E::Action>> {
    assert!(budget.cells > 0 && budget.checkpoint_interval > 0);
    let mut archive: Vec<Prefix<K, E::Action>> = Vec::new();
    let mut rng = SeedRng::new(seed);
    let mut replayed_steps = 0;
    let mut legal = Vec::new();
    for attempt in 0..budget.attempts {
        let mut env = E::from_seed(seed);
        let mut actions = Vec::new();
        if !archive.is_empty() && !attempt.is_multiple_of(8) {
            let index = if attempt.is_multiple_of(3) {
                rng.next_usize(archive.len())
            } else {
                0
            };
            let prefix = &archive[index];
            for action in &prefix.actions {
                env.step(action);
            }
            assert_eq!(
                env.state_hash(),
                prefix.hash,
                "prefix diverged for seed {seed}"
            );
            actions.clone_from(&prefix.actions);
            replayed_steps += actions.len();
        }
        let mut agent = policy(&mut rng);
        agent.on_episode_start(seed);
        loop {
            let steps = actions.len();
            if goal(&env) {
                return Some(Solution {
                    trace: Trace {
                        seed,
                        steps,
                        actions,
                        terminal_score: env.score(),
                    },
                    final_hash: env.state_hash(),
                    attempts: attempt + 1,
                    replayed_steps,
                });
            }
            if env.is_terminal() || steps == budget.steps_per_attempt {
                break;
            }
            legal.clear();
            env.legal_actions(&mut legal);
            if legal.is_empty() {
                break;
            }
            if steps > 0 && steps.is_multiple_of(budget.checkpoint_interval) {
                let (cell, priority) = progress(&env);
                let existing = archive.iter().position(|p| p.cell == cell);
                if existing.is_none_or(|i| archive[i].priority < priority) {
                    if let Some(i) = existing {
                        archive.remove(i);
                    }
                    let i = archive.partition_point(|p| p.priority >= priority);
                    if i < budget.cells {
                        archive.insert(
                            i,
                            Prefix {
                                cell,
                                priority,
                                actions: actions.clone(),
                                hash: env.state_hash(),
                            },
                        );
                        archive.truncate(budget.cells);
                    }
                }
            }
            let action = &legal[agent.select_action(&env, &legal, &mut rng)];
            env.step(action);
            actions.push(action.clone());
        }
    }
    None
}

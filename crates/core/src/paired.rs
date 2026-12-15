/// Higher-is-better integer scores from matched trials. Record each seed once.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct PairedScores {
    wins: u64,
    losses: u64,
    ties: u64,
    gain: i128,
}

impl PairedScores {
    pub fn record(&mut self, baseline: i64, candidate: i64) {
        use std::cmp::Ordering;
        match candidate.cmp(&baseline) {
            Ordering::Greater => self.wins += 1,
            Ordering::Less => self.losses += 1,
            Ordering::Equal => self.ties += 1,
        }
        self.gain += i128::from(candidate) - i128::from(baseline);
    }
    pub fn wins(self) -> u64 {
        self.wins
    }
    pub fn losses(self) -> u64 {
        self.losses
    }
    pub fn ties(self) -> u64 {
        self.ties
    }
    pub fn gain(self) -> i128 {
        self.gain
    }

    /// Positive net gain and one-sided exact sign test at 5%, ignoring ties.
    /// Returns None above 120 non-ties to keep all intermediate products in u128.
    pub fn improves_at_five_percent(self) -> Option<bool> {
        let n = self.wins + self.losses;
        if n > 120 {
            return None;
        }
        let mut combinations = 1u128;
        let mut tail = 1;
        for k in 1..=self.losses {
            combinations = combinations * u128::from(n + 1 - k) / u128::from(k);
            tail += combinations;
        }
        Some(self.gain > 0 && 20 * tail <= 1u128 << n)
    }
}

#[test]
fn paired_gate_requires_consistency_and_net_gain() {
    let mut scores = PairedScores::default();
    scores.record(3, 3);
    assert_eq!(scores.improves_at_five_percent(), Some(false));
    for _ in 0..4 {
        scores.record(0, 1);
    }
    assert_eq!(scores.improves_at_five_percent(), Some(false));
    scores.record(0, 1);
    assert_eq!(scores.improves_at_five_percent(), Some(true));
    for _ in 0..7 {
        scores.record(0, 1);
    }
    for _ in 0..4 {
        scores.record(1, 0);
    }
    assert_eq!(scores.improves_at_five_percent(), Some(true));
    scores.record(1, 0);
    assert_eq!(scores.improves_at_five_percent(), Some(false));
    scores.record(i64::MAX, i64::MIN);
    for _ in 0..102 {
        scores.record(0, 1);
    }
    assert_eq!(scores.improves_at_five_percent(), Some(false));
    scores.record(0, 1);
    assert_eq!(scores.improves_at_five_percent(), None);
}

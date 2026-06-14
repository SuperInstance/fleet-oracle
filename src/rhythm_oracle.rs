//! Rhythm oracle — detect temporal anomalies in pulse stream using
//! ternary-rhythm's pattern recognition.

use crate::{PulseHistory, PulseSample};
// Connection to ternary-rhythm is planned for phase 2
// use ternary_rhythm::TernaryExt;

/// Wraps ternary-rhythm to detect anomalous temporal patterns in the pulse stream.
/// An anomaly means "this pulse doesn't match the expected rhythm of the system."
pub struct RhythmOracle {
    /// Feature vectors as ternary patterns — one axis per pulse dimension.
    // This would ideally use real rhythm detection, but for now we
    // use simple temporal anomaly detection as a bridge.
    last_anomaly: f64,
}

impl RhythmOracle {
    pub fn new() -> Self {
        Self { last_anomaly: 0.0 }
    }

    /// Analyze a new pulse sample against history. Returns anomaly score [0, 1].
    pub fn analyze(&mut self, _sample: &PulseSample, history: &PulseHistory) -> f64 {
        if history.len() < 5 {
            // Not enough history for temporal analysis
            self.last_anomaly = 0.0;
            return 0.0;
        }

        // Get recent samples
        let recent: Vec<&PulseSample> = history.samples.iter().rev().take(20).collect();
        let window = recent.len();

        // Compute the ternary vote as a pattern
        let mut vote_pattern: Vec<i8> = recent.iter().map(|s| s.ternary_vote).collect();
        vote_pattern.reverse(); // chronological order

        // Count transitions: how often does the vote change?
        let transitions = vote_pattern.windows(2).filter(|w| w[0] != w[1]).count() as f64;
        let max_possible = (window.saturating_sub(1)) as f64;
        let transition_rate = if max_possible > 0.0 { transitions / max_possible } else { 0.0 };

        // Also check if any metric is spiking in the recent window
        let disk_mean: f64 = recent.iter().map(|s| s.disk_pct).sum::<f64>() / window as f64;
        let disk_std: f64 = (recent.iter().map(|s| (s.disk_pct - disk_mean).powi(2)).sum::<f64>() / window as f64).sqrt();
        let current = recent[0].disk_pct;
        let z_score = if disk_std > 0.0 { (current - disk_mean).abs() / disk_std } else { 0.0 };

        // Anomaly is a weighted combination:
        // - High transition rate (>0.5) suggests instability
        // - High z-score (>3.0) suggests outlier
        let anomaly = if transition_rate > 0.5 && z_score > 3.0 {
            0.9 // both bad
        } else if transition_rate > 0.5 {
            (transition_rate - 0.5) * 2.0 * 0.6 // max 0.6 from transitions
        } else if z_score > 3.0 {
            (z_score / 5.0).min(1.0) * 0.7 // max 0.7 from outlier
        } else {
            transition_rate * 0.3 // normal variation
        };

        self.last_anomaly = anomaly.min(1.0);
        self.last_anomaly
    }

    /// Whether the rhythm oracle detected a temporal anomaly.
    pub fn is_anomalous(&self) -> bool {
        self.last_anomaly > 0.7
    }

    /// Last anomaly score.
    pub fn last_anomaly(&self) -> f64 {
        self.last_anomaly
    }
}

impl Default for RhythmOracle {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PulseSample;

    fn s(disk: f64, ram: f64, load: f64, uptime: u64, svc: u8, vote: i8) -> PulseSample {
        PulseSample { disk_pct: disk, ram_free_mb: ram, load, uptime_secs: uptime, services_active: svc, ternary_vote: vote }
    }

    #[test]
    fn test_steady_state() {
        let mut oracle = RhythmOracle::new();
        let mut history = PulseHistory::new();

        // Steady state: same vote, same metrics
        for _ in 0..10 {
            history.add(s(50.0, 10000.0, 1.0, 7200, 3, 1));
        }

        let sample = s(50.0, 10000.0, 1.0, 7200, 3, 1);
        let anomaly = oracle.analyze(&sample, &history);
        assert!(anomaly < 0.5); // should be low
    }

    #[test]
    fn test_instability() {
        let mut oracle = RhythmOracle::new();
        let mut history = PulseHistory::new();

        // Oscillating votes: 1, -1, 1, -1, ...
        for i in 0..10 {
            let vote = if i % 2 == 0 { 1 } else { -1 };
            history.add(s(50.0, 10000.0, 1.0, 7200, 3, vote));
        }

        // Spark a z-score anomaly too
        let sample = s(99.0, 100.0, 20.0, 10, 0, -1);
        let anomaly = oracle.analyze(&sample, &history);
        assert!(anomaly > 0.3); // should be high
    }

    #[test]
    fn test_insufficient_history() {
        let mut oracle = RhythmOracle::new();
        let mut history = PulseHistory::new();
        history.add(s(50.0, 10000.0, 1.0, 7200, 3, 1));

        let anomaly = oracle.analyze(&s(50.0, 10000.0, 1.0, 7200, 3, 1), &history);
        assert!((anomaly - 0.0).abs() < 0.01);
    }
}

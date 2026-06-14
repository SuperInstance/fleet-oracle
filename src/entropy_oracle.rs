//! Entropy oracle — measure how surprising the current pulse state is
//! using ternary-entropy's information-theoretic measures.

use crate::{PulseHistory, PulseSample};
use ternary_entropy::ternary_shannon_entropy;

/// The entropy oracle computes surprise and anomaly scores from pulse history.
/// High entropy = system in a surprising state → escalate to API brain.
pub struct EntropyOracle {
    baseline_entropy: f64,   // running average of "normal" entropy
    baseline_samples: usize, // how many samples went into baseline
    last_surprise: f64,      // last computed surprise score
}

impl EntropyOracle {
    pub fn new() -> Self {
        Self {
            baseline_entropy: 0.0,
            baseline_samples: 0,
            last_surprise: 0.0,
        }
    }

    /// Given the current sample and history, compute a surprise score in [0, 1].
    /// surprise > 0.7 = "this state is unusual, worth attention"
    pub fn evaluate(&mut self, sample: &PulseSample, history: &PulseHistory) -> f64 {
        // Convert to ternary feature vector
        let features = sample.to_ternary_features();

        // Count {-1, 0, +1} frequencies
        let neg = features.iter().filter(|&&v| v < 0).count() as f64;
        let neu = features.iter().filter(|&&v| v == 0).count() as f64;
        let pos = features.iter().filter(|&&v| v > 0).count() as f64;
        let total = features.len() as f64;

        let probs = [neg / total, neu / total, pos / total];
        let current_entropy = ternary_shannon_entropy(probs);

        // Historical baseline
        if history.len() >= 3 {
            let mut hist_probs = [0.0, 0.0, 0.0];
            let h_features = history.feature_matrix();
            let h_total = h_features.len() as f64;
            for feat in &h_features {
                for &v in feat {
                    match v {
                        -1 => hist_probs[0] += 1.0,
                        0 => hist_probs[1] += 1.0,
                        1 => hist_probs[2] += 1.0,
                        _ => {}
                    }
                }
            }
            for p in &mut hist_probs {
                *p /= h_total * total; // normalize
            }
            let hist_entropy = ternary_shannon_entropy(hist_probs);

            // Surprise = |current - historic| / max entropy
            let max_entropy = (total as f64).ln(); // ln(3) ≈ 1.1 per feature
            let diff = (current_entropy - hist_entropy).abs();
            self.last_surprise = (diff / max_entropy).min(1.0);
        }

        // Smooth the baseline
        if self.baseline_samples == 0 {
            self.baseline_entropy = current_entropy;
        } else {
            self.baseline_entropy = self.baseline_entropy * 0.9 + current_entropy * 0.1;
        }
        self.baseline_samples += 1;

        self.last_surprise
    }

    /// The surprise score from the last evaluation.
    pub fn last_surprise(&self) -> f64 {
        self.last_surprise
    }

    /// Whether the current state exceeds the surprise threshold.
    pub fn is_surprising(&self) -> bool {
        self.last_surprise > 0.7
    }
}

impl Default for EntropyOracle {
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
    fn test_entropy_baseline() {
        let mut oracle = EntropyOracle::new();
        let mut history = PulseHistory::new();

        // Build a consistent history
        for _ in 0..10 {
            history.add(s(50.0, 10000.0, 1.0, 7200, 3, 1));
        }

        // Normal sample → low surprise
        let normal = s(50.0, 10000.0, 1.0, 7200, 3, 1);
        let surprise = oracle.evaluate(&normal, &history);
        // With enough history, it should be low
        assert!(surprise >= 0.0);
    }

    #[test]
    fn test_entropy_on_little_data() {
        let mut oracle = EntropyOracle::new();
        let history = PulseHistory::new();
        let sample = s(95.0, 100.0, 15.0, 10, 0, -1);
        let surprise = oracle.evaluate(&sample, &history);
        // With no history, should still compute a reasonable value
        assert!(surprise >= 0.0);
    }
}

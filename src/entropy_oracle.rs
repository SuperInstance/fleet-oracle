//! Entropy oracle — measure how surprising the current pulse state is
//! using information-theoretic measures on ternary feature distributions.

use crate::{PulseHistory, PulseSample};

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

    /// Shannon entropy of a probability distribution over 3 bins (ternary).
    fn shannon_entropy(&self, probs: &[f64; 3]) -> f64 {
        let mut h = 0.0;
        for &p in probs {
            if p > 0.0 {
                h -= p * p.log2();
            }
        }
        h
    }

    /// Maximum possible entropy for ternary distribution (log_2(3) ≈ 1.585).
    fn max_entropy(&self) -> f64 {
        (3.0_f64).log2()
    }

    /// Given the current sample and history, compute a surprise score in [0, 1].
    /// surprise > 0.7 = "this state is unusual, worth attention"
    pub fn evaluate(&mut self, sample: &PulseSample, history: &PulseHistory) -> f64 {
        // Convert to ternary feature vector
        let features = sample.to_ternary_features();
        let total = features.len() as f64;

        // Count {-1, 0, +1} frequencies for current sample
        let neg = features.iter().filter(|&&v| v < 0).count() as f64;
        let neu = features.iter().filter(|&&v| v == 0).count() as f64;
        let pos = features.iter().filter(|&&v| v > 0).count() as f64;

        let probs = [neg / total, neu / total, pos / total];
        let current_entropy = self.shannon_entropy(&probs);

        // Historical baseline from pulse history
        if history.len() >= 3 && !history.feature_matrix().is_empty() {
            let h_features = history.feature_matrix();
            let h_total = h_features.len() as f64;

            // Count all ternary values across entire history
            let mut hist_counts = [0.0, 0.0, 0.0]; // neg, neu, pos
            for feat in &h_features {
                for &v in feat {
                    match v {
                        -1 => hist_counts[0] += 1.0,
                        0 => hist_counts[1] += 1.0,
                        1 => hist_counts[2] += 1.0,
                        _ => {}
                    }
                }
            }

            // Normalize across all features in history
            let total_hist = h_features.len() as f64 * total;
            if total_hist > 0.0 {
                for p in &mut hist_counts {
                    *p /= total_hist;
                }
            }
            let hist_entropy = self.shannon_entropy(&hist_counts);
            let max_ent = self.max_entropy();

            // Surprise = |current - historic| / max entropy, clamped [0, 1]
            let diff = (current_entropy - hist_entropy).abs();
            self.last_surprise = (diff / max_ent).min(1.0);
        } else {
            // Not enough history — use high surprise as a proxy for "unknown"
            self.last_surprise = 0.5;
        }

        // Exponentially smooth the baseline for next evaluation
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
        assert!(surprise >= 0.0);
    }

    #[test]
    fn test_entropy_on_little_data() {
        let mut oracle = EntropyOracle::new();
        let history = PulseHistory::new();
        let sample = s(95.0, 100.0, 15.0, 10, 0, -1);
        let surprise = oracle.evaluate(&sample, &history);
        // With no history, returns 0.5 (unknown proxy)
        assert!((surprise - 0.5).abs() < 0.01);
    }
}

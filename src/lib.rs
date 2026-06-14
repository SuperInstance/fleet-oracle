//! # fleet-oracle
//!
//! Local decision engine that runs on pulse data using four ternary inference crates.
//!
//! ## Architecture
//!
//! The oracle ingests fleet pulse data (metric snapshots, ternary votes, event streams)
//! and produces a local decision every cycle:
//!
//! 1. **SVM**: predict vote direction from current metrics
//! 2. **Entropy**: measure how surprising the current state is
//! 3. **Search**: find nearest neighbor in history
//! 4. **Rhythm**: detect temporal anomalies
//!
//! Combined output: confidence score + surprise flag + action recommendation.
//! Only escalates to API brain when genuinely uncertain or surprised.

pub mod svm_oracle;
pub mod entropy_oracle;
pub mod search_oracle;
pub mod rhythm_oracle;
pub mod rotation_oracle;
pub mod decision;

/// A single pulse data point — the input to the oracle.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PulseSample {
    pub disk_pct: f64,
    pub ram_free_mb: f64,
    pub load: f64,
    pub uptime_secs: u64,
    pub services_active: u8,
    pub ternary_vote: i8,
}

impl PulseSample {
    /// Convert to a feature vector for SVM (in {-1, 0, +1}).
    /// Quantization thresholds are tunable; defaults are sensible for a 45GB / 24GB host.
    pub fn to_ternary_features(&self) -> Vec<i8> {
        vec![
            // disk_pct: <75%=+1, 75-90%=0, >90%=-1
            if self.disk_pct < 75.0 { 1 } else if self.disk_pct < 90.0 { 0 } else { -1 },
            // ram_free_mb: >8000=+1, 2000-8000=0, <2000=-1
            if self.ram_free_mb > 8000.0 { 1 } else if self.ram_free_mb > 2000.0 { 0 } else { -1 },
            // load: <2.0=+1, 2.0-10.0=0, >10.0=-1
            if self.load < 2.0 { 1 } else if self.load < 10.0 { 0 } else { -1 },
            // services_active: 3=+1, 1-2=0, 0=-1
            if self.services_active >= 3 { 1 } else if self.services_active >= 1 { 0 } else { -1 },
            // uptime: >1h=+1, >10min=0, <10min=-1
            if self.uptime_secs > 3600 { 1 } else if self.uptime_secs > 600 { 0 } else { -1 },
        ]
    }
}

/// The cumulative history the oracle learns from.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PulseHistory {
    pub samples: Vec<PulseSample>,
}

impl PulseHistory {
    pub fn new() -> Self {
        Self { samples: Vec::new() }
    }

    pub fn add(&mut self, sample: PulseSample) {
        self.samples.push(sample);
        // Keep last 10,000 samples (~104 days at 15-min intervals)
        if self.samples.len() > 10_000 {
            self.samples.remove(0);
        }
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Get features for all samples for SVM training.
    pub fn feature_matrix(&self) -> Vec<Vec<i8>> {
        self.samples.iter().map(|s| s.to_ternary_features()).collect()
    }

    /// Get target labels (the ternary_vote).
    pub fn labels(&self) -> Vec<f64> {
        self.samples.iter().map(|s| s.ternary_vote as f64).collect()
    }
}

impl Default for PulseHistory {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(disk: f64, ram: f64, load: f64, uptime: u64, svc: u8, vote: i8) -> PulseSample {
        PulseSample { disk_pct: disk, ram_free_mb: ram, load, uptime_secs: uptime, services_active: svc, ternary_vote: vote }
    }

    #[test]
    fn test_feature_quantization() {
        let s = sample(95.0, 500.0, 12.0, 100, 0, 1);
        let features = s.to_ternary_features();
        assert_eq!(features, vec![-1, -1, -1, -1, -1]); // bad state
    }

    #[test]
    fn test_history_roundtrip() {
        let mut h = PulseHistory::new();
        h.add(sample(50.0, 10000.0, 1.0, 7200, 3, 1));
        assert_eq!(h.len(), 1);
        assert_eq!(h.feature_matrix().len(), 1);
        assert_eq!(h.labels(), vec![1.0]);
    }
}

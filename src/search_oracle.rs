//! Search oracle — find nearest neighbor to current pulse state in history.
//! Uses ternary vector similarity to detect "this looks like X".

use crate::PulseSample;

/// Simple nearest-neighbor search over feature vectors.
/// Uses cosine similarity (via dot product) for {-1, 0, +1} vectors.
pub struct SearchOracle {
    /// Feature matrix: each row is a feature vector from a historical pulse.
    feature_history: Vec<Vec<i8>>,
    /// The corresponding votes.
    history: Vec<PulseSample>,
    max_stored: usize,
}

impl SearchOracle {
    pub fn new() -> Self {
        Self {
            feature_history: Vec::new(),
            history: Vec::new(),
            max_stored: 5000,
        }
    }

    /// Add a sample to the search index.
    pub fn add(&mut self, sample: PulseSample) {
        let features = sample.to_ternary_features();
        self.feature_history.push(features);
        self.history.push(sample);

        if self.feature_history.len() > self.max_stored {
            self.feature_history.remove(0);
            self.history.remove(0);
        }
    }

    /// Find the nearest neighbor to a query sample. Returns (similarity, neighbor_vote).
    /// similarity in [-1, 1] where 1 = identical direction.
    pub fn nearest(&self, sample: &PulseSample) -> (f64, i8) {
        if self.feature_history.is_empty() {
            return (0.0, 0);
        }

        let query = sample.to_ternary_features();
        let mut best_sim = f64::NEG_INFINITY;
        let mut best_vote = 0i8;

        for (i, stored) in self.feature_history.iter().enumerate() {
            let sim = cosine_similarity_i8(&query, stored);
            if sim > best_sim {
                best_sim = sim;
                best_vote = self.history[i].ternary_vote;
            }
        }

        (best_sim, best_vote)
    }

    /// How many samples are stored.
    pub fn len(&self) -> usize {
        self.feature_history.len()
    }

    pub fn is_empty(&self) -> bool {
        self.feature_history.is_empty()
    }
}

/// Cosine similarity for {-1, 0, +1} vectors. Pure dot product over magnitudes.
/// Since ternary vectors have magnitude = sqrt(count_nonzero), this is
/// equivalent to normalized dot product but cheaper.
fn cosine_similarity_i8(a: &[i8], b: &[i8]) -> f64 {
    let dot: i64 = a.iter().zip(b.iter()).map(|(x, y)| *x as i64 * *y as i64).sum();
    let mag_a: f64 = (a.iter().map(|x| (*x as i64).pow(2)).sum::<i64>() as f64).sqrt();
    let mag_b: f64 = (b.iter().map(|x| (*x as i64).pow(2)).sum::<i64>() as f64).sqrt();

    if mag_a == 0.0 || mag_b == 0.0 {
        return 0.0;
    }
    (dot as f64) / (mag_a * mag_b)
}

impl Default for SearchOracle {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(disk: f64, ram: f64, load: f64, uptime: u64, svc: u8, vote: i8) -> PulseSample {
        PulseSample { disk_pct: disk, ram_free_mb: ram, load, uptime_secs: uptime, services_active: svc, ternary_vote: vote }
    }

    #[test]
    fn test_exact_match() {
        let mut oracle = SearchOracle::new();
        oracle.add(s(40.0, 16000.0, 0.5, 86400, 3, 1));
        oracle.add(s(95.0, 500.0, 15.0, 60, 0, -1));

        // Query that matches first sample
        let (sim, vote) = oracle.nearest(&s(40.0, 16000.0, 0.5, 86400, 3, 0));
        assert_eq!(vote, 1); // nearest neighbor is the +1 vote
        assert!(sim > 0.9); // very similar
    }

    #[test]
    fn test_empty() {
        let oracle = SearchOracle::new();
        let (sim, vote) = oracle.nearest(&s(50.0, 10000.0, 1.0, 7200, 3, 1));
        assert_eq!(sim, 0.0);
        assert_eq!(vote, 0);
    }

    #[test]
    fn test_identical_tracks() {
        let mut oracle = SearchOracle::new();
        oracle.add(s(40.0, 16000.0, 0.5, 86400, 3, 1));
        let (sim, vote) = oracle.nearest(&s(40.0, 16000.0, 0.5, 86400, 3, 1));
        assert_eq!(vote, 1);
        assert!((sim - 1.0).abs() < 0.01);
    }
}

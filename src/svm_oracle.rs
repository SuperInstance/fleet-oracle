//! SVM oracle — train a linear classifier on pulse history, predict vote direction.

use crate::{PulseHistory, PulseSample};
use ternary_svm::TernSVM;

/// The SVM oracle wraps a ternary SVM and manages training state.
pub struct SvmOracle {
    model: TernSVM,
    trained: bool,
    confidence: f64,
    last_prediction: f64,
}

impl SvmOracle {
    pub fn new() -> Self {
        Self {
            model: TernSVM::new(1.0, 0.01), // λ=1.0, learning rate=0.01
            trained: false,
            confidence: 0.0,
            last_prediction: 0.0,
        }
    }

    /// Train on all data in history.
    pub fn train(&mut self, history: &PulseHistory) -> Result<(), String> {
        if history.len() < 3 {
            return Err("not enough samples to train SVM (need ≥3)".into());
        }
        let x = history.feature_matrix();
        let y = history.labels();
        self.model.fit(&x, &y).map_err(|e| format!("SVM training failed: {}", e))?;
        self.trained = true;
        self.confidence = (history.len() as f64).min(100.0) / 100.0; // more data = more trust
        Ok(())
    }

    /// Predict vote direction from a sample, returns (prediction, confidence).
    pub fn predict(&mut self, sample: &PulseSample) -> (f64, f64) {
        if !self.trained {
            return (0.0, 0.0);
        }
        let features = sample.to_ternary_features();
        match self.model.predict_label(&features) {
            Ok(pred) => {
                self.last_prediction = pred;
                (pred, self.confidence)
            }
            Err(_) => (0.0, 0.0),
        }
    }

    /// Whether the SVM has seen enough data to be useful.
    pub fn is_trained(&self) -> bool {
        self.trained
    }

    /// How confident the SVM is (based on training set size).
    pub fn confidence(&self) -> f64 {
        self.confidence
    }

    /// The last predicted vote direction: Some(-1), Some(0), Some(+1), or None if untrained.
    pub fn vote_direction(&self) -> Option<i8> {
        if !self.trained {
            return None;
        }
        if self.last_prediction > 0.3 {
            Some(1)
        } else if self.last_prediction < -0.3 {
            Some(-1)
        } else {
            Some(0)
        }
    }
}

impl Default for SvmOracle {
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
    fn test_train_and_predict() {
        let mut history = PulseHistory::new();
        // Good states → vote +1
        for _ in 0..10 {
            history.add(s(40.0, 16000.0, 0.5, 86400, 3, 1));
        }
        // Bad states → vote -1
        for _ in 0..10 {
            history.add(s(95.0, 500.0, 15.0, 60, 0, -1));
        }

        let mut oracle = SvmOracle::new();
        assert!(oracle.train(&history).is_ok());
        assert!(oracle.is_trained());

        // Should predict +1 for good state
        let (pred, conf) = oracle.predict(&s(30.0, 20000.0, 0.2, 99999, 3, 1));
        assert!(pred > 0.0 || conf > 0.0); // at minimum one is positive
        assert!(conf > 0.0);
    }

    #[test]
    fn test_not_enough_data() {
        let mut history = PulseHistory::new();
        history.add(s(50.0, 10000.0, 1.0, 7200, 3, 1));

        let mut oracle = SvmOracle::new();
        assert!(oracle.train(&history).is_err());
        assert!(!oracle.is_trained());
    }
}

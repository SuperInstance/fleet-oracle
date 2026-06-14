//! Decision engine — combines all four oracles into a single recommendation.
//!
//! The decision engine produces:
//! 1. A **confidence** score in [0, 1] — how sure the local system is
//! 2. A **surprise** flag — whether this state needs API brain attention
//! 3. A **recommended action** — what to do next locally

use crate::entropy_oracle::EntropyOracle;
use crate::rhythm_oracle::RhythmOracle;
use crate::search_oracle::SearchOracle;
use crate::svm_oracle::SvmOracle;
use crate::{PulseHistory, PulseSample};

/// The output of a local decision cycle.
#[derive(Debug, Clone, serde::Serialize)]
pub struct OracleDecision {
    /// Timestamp of this decision.
    pub timestamp: String,
    /// SVM prediction (what the local model thinks the vote should be).
    pub svm_prediction: f64,
    /// How confident the SVM is in its prediction.
    pub svm_confidence: f64,
    /// Entropy surprise score [0, 1].
    pub entropy_surprise: f64,
    /// Rhythm anomaly score [0, 1].
    pub rhythm_anomaly: f64,
    /// Nearest neighbor similarity [0, 1].
    pub search_similarity: f64,
    /// Nearest neighbor's previous vote.
    pub search_vote: i8,
    /// Combined confidence [0, 1] — how much this cycle trusts local decisions.
    pub combined_confidence: f64,
    /// Whether this state is surprising enough to escalate.
    pub needs_attention: bool,
    /// Recommended action.
    pub recommendation: String,
}

/// The full oracle state — persists across decision cycles.
pub struct FleetOracle {
    pub svm: SvmOracle,
    pub entropy: EntropyOracle,
    pub search: SearchOracle,
    pub rhythm: RhythmOracle,
    pub history: PulseHistory,
    pub decision_count: u64,
}

impl FleetOracle {
    pub fn new() -> Self {
        Self {
            svm: SvmOracle::new(),
            entropy: EntropyOracle::new(),
            search: SearchOracle::new(),
            rhythm: RhythmOracle::new(),
            history: PulseHistory::new(),
            decision_count: 0,
        }
    }

    /// Run one decision cycle on a new pulse sample.
    /// Returns the decision and updates internal state.
    pub fn decide(&mut self, sample: PulseSample) -> OracleDecision {
        self.decision_count += 1;

        // 1. Add to history
        self.history.add(sample.clone());
        self.search.add(sample.clone());

        // 2. Train SVM if we have enough data (every 5 decisions)
        if self.decision_count % 5 == 0 {
            let _ = self.svm.train(&self.history);
        }

        // 3. Run all oracles
        let (svm_pred, svm_conf) = self.svm.predict(&sample);
        let entropy_surprise = self.entropy.evaluate(&sample, &self.history);
        let (search_sim, search_vote) = self.search.nearest(&sample);
        let rhythm_anomaly = self.rhythm.analyze(&sample, &self.history);

        // 4. Compute combined confidence
        // Factors: SVM confidence, entropy (inverse), anomaly (inverse), search similarity
        let entropy_confidence = 1.0 - entropy_surprise;
        let rhythm_confidence = 1.0 - rhythm_anomaly;
        let search_confidence = search_sim.max(0.0); // clamp negative

        let combined = if self.svm.is_trained() {
            // Once SVM is trained, weight it more heavily
            (svm_conf * 0.4) + (entropy_confidence * 0.2) + (rhythm_confidence * 0.2) + (search_confidence * 0.2)
        } else {
            // Before SVM training: entropy + rhythm + search based
            (entropy_confidence * 0.4) + (rhythm_confidence * 0.3) + (search_confidence * 0.3)
        };

        let needs_attention = entropy_surprise > 0.7 || rhythm_anomaly > 0.7 || combined < 0.3;

        let recommendation = if needs_attention {
            if entropy_surprise > 0.7 {
                format!("HIGH SURPRISE: state is anomalous (entropy={:.2}). Escalate to API brain.", entropy_surprise)
            } else if rhythm_anomaly > 0.7 {
                format!("RHYTHM ANOMALY: pulse pattern disrupted (anomaly={:.2}). Investigate.", rhythm_anomaly)
            } else {
                format!("LOW CONFIDENCE: combined={:.2}. SVM needs more data or state is unusual.", combined)
            }
        } else {
            let dir = self.svm.vote_direction();
            if dir == Some(1) {
                format!("LOCAL CONSENSUS: system healthy. continue monitoring. (conf={:.2})", combined)
            } else if dir == Some(0) {
                format!("LOCAL CONSENSUS: neutral. business as usual. (conf={:.2})", combined)
            } else if dir == Some(-1) {
                format!("WARNING: system degraded. confidence={:.2}. recommend maintenance.", combined)
            } else {
                format!("BUILDING CONFIDENCE: need more data. ({}/5), entropy={:.2}", self.decision_count.min(5), entropy_surprise)
            }
        };

        OracleDecision {
            timestamp: chrono::Utc::now().to_rfc3339(),
            svm_prediction: svm_pred,
            svm_confidence: svm_conf,
            entropy_surprise,
            rhythm_anomaly,
            search_similarity: search_sim,
            search_vote,
            combined_confidence: combined,
            needs_attention,
            recommendation,
        }
    }

    /// How many decisions we've made.
    pub fn count(&self) -> u64 {
        self.decision_count
    }

    /// Export the full state as JSON for persistence.
    pub fn export_state(&self) -> String {
        #[derive(serde::Serialize)]
        struct Export {
            decision_count: u64,
            history_len: usize,
            svm_trained: bool,
            svm_confidence: f64,
            last_entropy_surprise: f64,
            last_rhythm_anomaly: f64,
        }
        serde_json::to_string(&Export {
            decision_count: self.decision_count,
            history_len: self.history.len(),
            svm_trained: self.svm.is_trained(),
            svm_confidence: self.svm.confidence(),
            last_entropy_surprise: self.entropy.last_surprise(),
            last_rhythm_anomaly: self.rhythm.last_anomaly(),
        })
        .unwrap_or_default()
    }
}

impl Default for FleetOracle {
    fn default() -> Self {
        Self::new()
    }
}

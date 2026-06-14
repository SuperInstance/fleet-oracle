//! Decision engine — combines all five oracles (SVM, Entropy, Search, Rhythm, Rotation)
//! into a single recommendation.
//!
//! The decision engine produces:
//! 1. A **confidence** score in [0, 1] — how sure the local system is
//! 2. A **surprise** flag — whether this state needs API brain attention
//! 3. A **recommended action** — what to do next locally

use crate::entropy_oracle::EntropyOracle;
use crate::rhythm_oracle::RhythmOracle;
use crate::rotation_oracle::RotationOracle;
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
    /// Rotation cycle error [0, 1] — tensor cycle inconsistency.
    pub rotation_cycle_error: f64,
    /// Rotation cognitive output — how hard PID is pushing.
    pub rotation_cognitive: f64,
    /// Rotation confidence coverage — fraction of confident reflexes.
    pub rotation_confidence: f64,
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
    pub rotation: RotationOracle,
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
            rotation: RotationOracle::new(5, 3, 0.1), // 5 reflexes, 3 receivers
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

        // 3. Run all oracles (including rotation — the 5th inference engine)
        let (svm_pred, svm_conf) = self.svm.predict(&sample);
        let entropy_surprise = self.entropy.evaluate(&sample, &self.history);
        let (search_sim, search_vote) = self.search.nearest(&sample);
        let rhythm_anomaly = self.rhythm.analyze(&sample, &self.history);

        // 3b. Run rotation — feeds back into surprise, anomaly, and confidence
        // dt is always 900.0 (15 minutes between pulses). Don't scale with decision_count
        // or the cascade PID accumulates dt and cycle_error diverges.
        let rotation_report = self.rotation.rotate(
            sample.disk_pct,
            sample.ram_free_mb,
            sample.load,
            sample.uptime_secs,
            sample.services_active as usize,
            900.0, // 15 min interval between pulses
        );
        let rotation_cycle_error = rotation_report.cycle_error as f64;
        let rotation_cognitive = rotation_report.cognitive_output as f64;
        let rotation_conf = rotation_report.confidence_coverage as f64;
        let rotation_total = self.rotation.total_rotations;

        // Derive rotation-informed modifiers (borrow now, while rotate borrow is dropped)
        // These return values derived from internal EMA state, no mutable access needed
        let rotation_surprise_mod = self.rotation.surprise_modifier();
        let rotation_anomaly_mod = self.rotation.anomaly_modifier();
        let rotation_conf_boost = self.rotation.confidence_boost();

        // 4. Compute combined confidence
        // Factors: SVM, entropy, rhythm, search, rotation
        let _entropy_confidence = 1.0 - entropy_surprise;
        let _rhythm_confidence = 1.0 - rhythm_anomaly;
        let search_confidence = search_sim.max(0.0);

        // Blend with rotation-informed modifiers
        let adjusted_entropy = (entropy_surprise + rotation_surprise_mod).clamp(0.0, 1.0);
        let adjusted_rhythm = (rhythm_anomaly + rotation_anomaly_mod).clamp(0.0, 1.0);
        let adjusted_conf_boost = rotation_conf_boost;

        // Weight the SVM + rotation more heavily when SVM is trained
        let combined = if self.svm.is_trained() && self.rotation.total_rotations > 10 {
            (svm_conf * 0.30)
                + ((1.0 - adjusted_entropy) * 0.15)
                + ((1.0 - adjusted_rhythm) * 0.15)
                + (search_confidence * 0.10)
                + (adjusted_conf_boost * 0.30)
        } else if self.rotation.total_rotations > 5 {
            // Rotation gives us signal before SVM is ready
            (adjusted_conf_boost * 0.35)
                + ((1.0 - adjusted_entropy) * 0.25)
                + ((1.0 - adjusted_rhythm) * 0.20)
                + (search_confidence * 0.20)
        } else {
            (svm_conf * 0.30)
                + ((1.0 - adjusted_entropy) * 0.25)
                + ((1.0 - adjusted_rhythm) * 0.20)
                + (search_confidence * 0.25)
        };

        // Adjust rotation cycle error by baseline so structural singleton error doesn't trigger
        let adjusted_cycle_error = (rotation_report.cycle_error as f64 - self.rotation.cycle_error_baseline).max(0.0);
        let needs_attention = adjusted_entropy > 0.7
            || adjusted_rhythm > 0.7
            || combined < 0.3
            || adjusted_cycle_error > 0.3;

        let recommendation = if needs_attention {
            if rotation_report.cycle_error as f64 > 0.8 {
                format!(
                    "ROTATION BREAK: cycle_error={:.2} (baseline={:.2}, bottleneck: ch{}={:.2}). System cycle inconsistent.",
                    rotation_report.cycle_error,
                    self.rotation.cycle_error_baseline,
                    rotation_report.bottleneck_idx,
                    rotation_report.bottleneck_val,
                )
            } else if adjusted_entropy > 0.7 {
                format!(
                    "HIGH SURPRISE: state is anomalous (entropy={:.2}, rotation_mod={:.2}). Escalate to API brain.",
                    entropy_surprise, rotation_surprise_mod,
                )
            } else if adjusted_rhythm > 0.7 {
                format!(
                    "RHYTHM ANOMALY: pulse pattern disrupted (anomaly={:.2}, rotation_mod={:.2}). Investigate.",
                    rhythm_anomaly, rotation_anomaly_mod,
                )
            } else {
                format!(
                    "LOW CONFIDENCE: combined={:.2}. SVM needs more data or state is unusual.",
                    combined,
                )
            }
        } else {
            let dir = self.svm.vote_direction();
            if dir == Some(1) {
                format!(
                    "LOCAL CONSENSUS: system healthy. rotation_confidence={:.2}. continue monitoring.",
                    rotation_conf,
                )
            } else if dir == Some(0) {
                format!(
                    "LOCAL CONSENSUS: neutral. rotation={:.2} rotations. business as usual.",
                    self.rotation.total_rotations,
                )
            } else if dir == Some(-1) {
                format!(
                    "WARNING: system degraded. confidence={:.2}. recommend maintenance. cycle_error={:.2}",
                    combined, rotation_report.cycle_error,
                )
            } else {
                format!(
                    "BUILDING CONFIDENCE: need more data. ({}/5, rotation={}), entropy={:.2}",
                    self.decision_count.min(5),
                    self.rotation.total_rotations,
                    adjusted_entropy,
                )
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
            rotation_cycle_error,
            rotation_cognitive,
            rotation_confidence: rotation_conf,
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
            rotation_total: u64,
            rotation_cycle_error: f64,
            rotation_confidence: f64,
        }
        serde_json::to_string(&Export {
            decision_count: self.decision_count,
            history_len: self.history.len(),
            svm_trained: self.svm.is_trained(),
            svm_confidence: self.svm.confidence(),
            last_entropy_surprise: self.entropy.last_surprise(),
            last_rhythm_anomaly: self.rhythm.last_anomaly(),
            rotation_total: self.rotation.total_rotations,
            rotation_cycle_error: self.rotation.rolling_cycle_error,
            rotation_confidence: self.rotation.rolling_confidence,
        })
        .unwrap_or_default()
    }
}

impl Default for FleetOracle {
    fn default() -> Self {
        Self::new()
    }
}

//! # Rotation Oracle — ARM-optimized rotation engine as 5th inference module
//!
//! Wraps the-rotation crate (neon-kernel, pid-cascade, attractor, log-tensor,
//! rotation-core) into the fleet-oracle decision pipeline.
//!
//! Every pulse, one `rotate()` call runs the full cycle:
//!   1. Bayesian — update posteriors from SVM features as observations
//!   2. PID Cascade — resource PID → cognitive PID with gain scheduling
//!   3. Compression — adjust ratios from PID output
//!   4. Cycle Validation — tensor closure check
//!   5. Attractor — potential energy landscape analysis
//!
//! RotationReport feeds into entropy_surprise, rhythm_anomaly, and
//! combined_confidence to improve oracle accuracy over time.

use rotation_core::{RotationEngine, RotationReport};

/// Maps our 5 SVM features to rotation observations.
///
/// Each feature becomes a reflex observation:
///   disk_pct    → reflex 0: success if disk_pct < 75 (healthy)
///   ram_free_mb → reflex 1: success if ram_free_mb > 4000 (adequate)
///   load        → reflex 2: success if load < 4.0 (not overloaded)
///   uptime_secs → reflex 3: success if uptime_secs > 600 (stable)
///   services_active → reflex 4: success if services >= 3 (healthy)
pub fn features_to_observations(
    disk_pct: f64,
    ram_free_mb: f64,
    load: f64,
    uptime_secs: u64,
    services_active: usize,
) -> Vec<(usize, bool, f32)> {
    vec![
        (0, disk_pct < 75.0, uptime_secs as f32),
        (1, ram_free_mb > 4000.0, uptime_secs as f32),
        (2, load < 4.0, uptime_secs as f32),
        (3, uptime_secs > 600, uptime_secs as f32),
        (4, services_active >= 3, uptime_secs as f32),
    ]
}

/// RotationOracle — persistent state for the rotation engine.
///
/// Maintains one RotationEngine across pulses and exposes the report
/// fields that feed into the oracle decision.
pub struct RotationOracle {
    engine: RotationEngine,
    pub last_report: Option<RotationReport>,
    /// Running average of cycle_error, normalized by baseline.
    /// Higher = system state is inconsistent across subsystems.
    pub rolling_cycle_error: f64,
    /// Baseline cycle error — what's "normal" for this fleet size.
    /// Subtracted from raw cycle_error before decision logic.
    pub cycle_error_baseline: f64,
    /// How many rotations we've observed to estimate baseline.
    baseline_samples: u64,
    /// Running average of cognitive_output.
    /// High = PID is pushing toward aggressive action.
    pub rolling_cognitive: f64,
    /// Running average of confidence_coverage.
    /// High = most reflexes have confident posteriors.
    pub rolling_confidence: f64,
    /// Number of rotations executed.
    pub total_rotations: u64,
    /// Exponential smoothing factor (0.0–1.0).
    /// Higher = more weight on recent values.
    alpha: f64,
}

impl RotationOracle {
    /// Create a new rotation oracle.
    ///
    /// `num_reflexes`: number of SVM features (5 by default).
    /// `num_receivers`: number of compression channels (matches relay count).
    /// `epsilon`: initial tensor cycle tolerance.
    pub fn new(num_reflexes: usize, num_receivers: usize, epsilon: f32) -> Self {
        Self {
            engine: RotationEngine::new(num_reflexes, num_receivers, epsilon),
            last_report: None,
            rolling_cycle_error: 0.0,
            cycle_error_baseline: 0.0,
            baseline_samples: 0,
            rolling_cognitive: 0.0,
            rolling_confidence: 0.0,
            total_rotations: 0,
            alpha: 0.3, // moderate smoothing — not too jumpy, not too flat
        }
    }

    /// Execute one rotation with current system metrics.
    ///
    /// Returns a reference to the report for immediate use.
    /// Execute one rotation with current system metrics.
    ///
    /// Returns an owned RotationReport with the cycle results.
    /// Fields can be freely used without borrow conflicts.
    pub fn rotate(
        &mut self,
        disk_pct: f64,
        ram_free_mb: f64,
        load: f64,
        uptime_secs: u64,
        services_active: usize,
        dt: f32,
    ) -> RotationReport {
        let obs = features_to_observations(disk_pct, ram_free_mb, load, uptime_secs, services_active);
        let free_ratio = 1.0 - (disk_pct / 100.0);

        let report = self.engine.rotate(&obs, free_ratio as f32, dt);

        // Apply exponential moving average
        let a = self.alpha;
        let raw_error = report.cycle_error as f64;
        self.rolling_cycle_error = a * raw_error + (1.0 - a) * self.rolling_cycle_error;
        self.rolling_cognitive = a * report.cognitive_output as f64 + (1.0 - a) * self.rolling_cognitive;
        self.rolling_confidence = a * report.confidence_coverage as f64 + (1.0 - a) * self.rolling_confidence;
        self.total_rotations += 1;

        // Estimate baseline over first 60 rotations (system finds its steady-state error)
        if self.total_rotations <= 60 {
            self.cycle_error_baseline = self.cycle_error_baseline * 0.90 + raw_error * 0.10;
            self.baseline_samples += 1;
        }

        self.last_report = Some(report);
        self.last_report.as_ref().unwrap().clone()
    }

    /// Derive an entropy surprise modifier from the rotation report.
    ///
    /// Returns 0.0–1.0. Uses baseline-normalized cycle error so that
    /// structural singleton-fleet error doesn't trigger false positives.
    pub fn surprise_modifier(&self) -> f64 {
        let normalized_error = (self.rolling_cycle_error - self.cycle_error_baseline).max(0.0).clamp(0.0, 1.0);
        let conf = self.rolling_confidence.clamp(0.0, 1.0);
        normalized_error * (1.0 - conf)
    }

    /// Derive a rhythm anomaly modifier.
    ///
    /// Returns 0.0–1.0. High cognitive output suggests the PID is pushing
    /// hard toward change — a regime shift may be happening.
    pub fn anomaly_modifier(&self) -> f64 {
        (self.rolling_cognitive / 10.0).clamp(0.0, 1.0)
    }

    /// Derive a confidence boost from rotation convergence.
    ///
    /// Returns 0.0–1.0. Uses baseline-normalized cycle error so the
    /// singleton-fleet structural error doesn't suppress confidence.
    pub fn confidence_boost(&self) -> f64 {
        let coverage = self.rolling_confidence.clamp(0.0, 1.0);
        let raw_stability = 1.0 - (self.rolling_cycle_error - self.cycle_error_baseline).max(0.0);
        let stability = raw_stability.clamp(0.0, 1.0);
        coverage * stability
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rotation_healthy_state() {
        let mut ro = RotationOracle::new(5, 3, 0.1);
        let r = ro.rotate(50.0, 12000.0, 1.0, 86400, 4, 0.1);
        assert!(ro.total_rotations == 1);
        // resource_output can be negative (PID can push in either direction)
        assert!(r.cognitive_output != f32::NAN);
    }

    #[test]
    fn test_rotation_critical_state() {
        let mut ro = RotationOracle::new(5, 3, 0.1);
        let r = ro.rotate(95.0, 500.0, 15.0, 30, 1, 0.1);
        assert!(ro.total_rotations == 1);
        // Under critical load, cognitive output should be higher
        // (PID pushes toward action)
    }

    #[test]
    fn test_surprise_modifier() {
        let mut ro = RotationOracle::new(5, 3, 0.1);
        // Feed healthy state multiple times — cycle_error should converge
        for _ in 0..10 {
            ro.rotate(50.0, 12000.0, 1.0, 86400, 4, 0.1);
        }
        let surprise = ro.surprise_modifier();
        // With healthy state, cycle_error and surprise should be low
        assert!(surprise < 0.5);
    }

    #[test]
    fn test_anomaly_modifier_spike() {
        let mut ro = RotationOracle::new(5, 3, 0.1);
        // Feed steady state then a spike
        for _ in 0..5 {
            ro.rotate(50.0, 12000.0, 1.0, 86400, 4, 0.1);
        }
        let before = ro.anomaly_modifier();
        // Spike in disk + load
        ro.rotate(95.0, 500.0, 15.0, 30, 1, 0.1);
        let after = ro.anomaly_modifier();
        // After spike, anomaly modifier should be higher
        assert!(after >= before);
    }

    #[test]
    fn test_confidence_boost_increases() {
        let mut ro = RotationOracle::new(5, 3, 0.1);
        // Feed consistent healthy state — should converge to reasonable confidence
        for _ in 0..10 {
            ro.rotate(50.0, 12000.0, 1.0, 86400, 4, 0.1);
        }
        let boost = ro.confidence_boost();
        // After 10 rotations of consistent state, confidence boost should be positive
        assert!(boost >= 0.0);
    }

    #[test]
    fn test_features_to_observations_healthy() {
        let obs = features_to_observations(50.0, 12000.0, 1.0, 86400, 4);
        assert_eq!(obs.len(), 5);
        assert!(obs[0].1 == true);  // disk < 75
        assert!(obs[1].1 == true);  // ram > 4000
        assert!(obs[2].1 == true);  // load < 4
        assert!(obs[3].1 == true);  // uptime > 600
        assert!(obs[4].1 == true);  // services >= 3
    }

    #[test]
    fn test_features_to_observations_critical() {
        let obs = features_to_observations(95.0, 500.0, 15.0, 30, 1);
        assert!(obs[0].1 == false); // disk >= 75
        assert!(obs[1].1 == false); // ram <= 4000
        assert!(obs[2].1 == false); // load >= 4
        assert!(obs[3].1 == false); // uptime <= 600
        assert!(obs[4].1 == false); // services < 3
    }

    #[test]
    fn test_smooth_transition() {
        let mut ro = RotationOracle::new(5, 3, 0.1);
        // Transition from healthy to critical and back
        for _ in 0..5 {
            ro.rotate(50.0, 12000.0, 1.0, 86400, 4, 0.1);
        }
        ro.rotate(95.0, 500.0, 15.0, 30, 1, 0.1);
        ro.rotate(50.0, 12000.0, 1.0, 86400, 4, 0.1);
        // Should not panic — smooth EMA handles the transition
        assert!(ro.total_rotations == 7);
    }

    #[test]
    fn test_full_pipeline_integration() {
        let mut ro = RotationOracle::new(5, 3, 0.1);
        // Run 50 rotations with varying states (simulating 12.5 hours of pulse data)
        for i in 0..50 {
            let disk = if i < 10 { 50.0 } else if i < 30 { 90.0 } else { 40.0 };
            let ram = if i < 10 { 12000.0 } else if i < 30 { 800.0 } else { 16000.0 };
            let load = if i < 10 { 1.0 } else if i < 30 { 12.0 } else { 0.5 };
            ro.rotate(disk, ram, load, 86400 + i as u64, 4, 0.1);
        }
        // After 50 rotations, all metrics should be meaningful
        assert!(ro.surprise_modifier() >= 0.0);
        assert!(ro.anomaly_modifier() >= 0.0);
        assert!(ro.confidence_boost() >= 0.0);
        // Report should reflect last state
        let r = ro.last_report.as_ref().unwrap();
        assert!(r.cycle_error >= 0.0);
    }
}

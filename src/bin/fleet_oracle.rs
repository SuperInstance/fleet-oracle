//! fleet-oracle binary — local decision engine as an HTTP service on :8795.
//!
//! Endpoints:
//!   POST /api/decide — ingest a pulse sample and get a local decision
//!   GET  /api/status — current oracle state
//!   GET  /api/health — service health

use axum::{
    extract::State,
    http::StatusCode,
    response::Json,
    routing::{get, post},
    Router,
};
use fleet_oracle::decision::FleetOracle;
use fleet_oracle::PulseSample;
use std::sync::Arc;
use tokio::sync::Mutex;

#[derive(Clone)]
struct AppState {
    oracle: Arc<Mutex<FleetOracle>>,
}

async fn handle_decide(
    State(state): State<AppState>,
    Json(sample): Json<PulseSample>,
) -> Json<serde_json::Value> {
    let mut oracle = state.oracle.lock().await;
    let decision = oracle.decide(sample);

    Json(serde_json::json!({
        "decision": {
            "svm_prediction": decision.svm_prediction,
            "svm_confidence": decision.svm_confidence,
            "entropy_surprise": decision.entropy_surprise,
            "rhythm_anomaly": decision.rhythm_anomaly,
            "search_similarity": decision.search_similarity,
            "search_vote": decision.search_vote,
            "rotation_cycle_error": decision.rotation_cycle_error,
            "rotation_cognitive": decision.rotation_cognitive,
            "rotation_confidence": decision.rotation_confidence,
            "combined_confidence": decision.combined_confidence,
            "needs_attention": decision.needs_attention,
            "recommendation": decision.recommendation,
        },
        "oracle_status": {
            "decision_count": oracle.count(),
            "history_len": oracle.history.len(),
            "svm_trained": oracle.svm.is_trained(),
            "rotation_total": oracle.rotation.total_rotations,
        }
    }))
}

async fn handle_status(State(state): State<AppState>) -> Json<serde_json::Value> {
    let oracle = state.oracle.lock().await;
    let state_str = oracle.export_state();
    let parsed: serde_json::Value = serde_json::from_str(&state_str).unwrap_or(serde_json::json!({"error": "serialization failed"}));

    Json(serde_json::json!({
        "oracle": parsed,
        "service": "fleet-oracle",
        "version": "0.3.0",
    }))
}

async fn handle_health() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "healthy",
        "service": "fleet-oracle",
        "version": "0.3.0",
    }))
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    let port: u16 = std::env::var("PORT")
        .unwrap_or_else(|_| "8795".into())
        .parse()
        .expect("PORT must be a number");

    let state = AppState {
        oracle: Arc::new(Mutex::new(FleetOracle::new())),
    };

    let app = Router::new()
        .route("/api/decide", post(handle_decide))
        .route("/api/status", get(handle_status))
        .route("/api/health", get(handle_health))
        .with_state(state);

    let addr = format!("0.0.0.0:{}", port);
    println!("fleet-oracle v0.3.0 listening on {}", addr);

    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

//! Worker Management Module
//!
//! Provides worker lifecycle operations and fan-out request utilities.

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::response::{IntoResponse, Response};
use futures::{
    future,
    stream::{self, FuturesUnordered, StreamExt},
};
use http::StatusCode;
use serde_json::Value;
use tokio::{
    sync::{watch, Mutex},
    task::JoinHandle,
};
use tracing::{debug, info, warn};

use crate::{
    core::{
        metrics_aggregator::MetricPack, ConnectionMode, DecodeLoadSnapshot, Worker, WorkerRegistry,
        WorkerType,
    },
    policies::PolicyRegistry,
    protocols::worker_spec::{FlushCacheResult, WorkerLoadInfo, WorkerLoadsResult},
};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_CONCURRENT: usize = 32;

/// Result of a fan-out request to a single worker
struct WorkerResponse {
    url: String,
    result: Result<reqwest::Response, reqwest::Error>,
}

/// Fan out requests to workers in parallel
async fn fan_out(
    workers: &[Arc<dyn Worker>],
    client: &reqwest::Client,
    endpoint: &str,
    method: reqwest::Method,
) -> Vec<WorkerResponse> {
    let futures: Vec<_> = workers
        .iter()
        .map(|worker| {
            let client = client.clone();
            let url = worker.url().to_string();
            let full_url = format!("{}/{}", worker.management_url(), endpoint);
            let api_key = worker.api_key().clone();
            let method = method.clone();

            async move {
                let mut req = client.request(method, &full_url).timeout(REQUEST_TIMEOUT);
                if let Some(key) = api_key {
                    req = req.bearer_auth(key);
                }
                WorkerResponse {
                    url,
                    result: req.send().await,
                }
            }
        })
        .collect();

    stream::iter(futures)
        .buffer_unordered(MAX_CONCURRENT)
        .collect()
        .await
}

pub enum EngineMetricsResult {
    Ok(String),
    Err(String),
}

impl IntoResponse for EngineMetricsResult {
    fn into_response(self) -> Response {
        match self {
            Self::Ok(text) => (StatusCode::OK, text).into_response(),
            Self::Err(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg).into_response(),
        }
    }
}

pub struct WorkerManager;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkerLoadMetrics {
    pub token_usage: f64,
}

impl WorkerManager {
    /// Fetch peak token usage across all DP ranks.
    pub async fn get_worker_load_metrics(
        worker: &dyn Worker,
        client: &reqwest::Client,
    ) -> Result<WorkerLoadMetrics, String> {
        let load_url = format!("{}/v1/loads?include=core", worker.management_url());
        let mut req = client.get(&load_url).timeout(REQUEST_TIMEOUT);
        if let Some(key) = worker.api_key() {
            req = req.bearer_auth(key);
        }

        let response = req
            .send()
            .await
            .map_err(|e| format!("request failed: {e}"))?;
        if !response.status().is_success() {
            return Err(format!("HTTP {}", response.status()));
        }

        let json: Value = response
            .json()
            .await
            .map_err(|e| format!("invalid JSON: {e}"))?;
        let ranks = json
            .get("loads")
            .and_then(Value::as_array)
            .ok_or_else(|| "expected a loads array of per-DP-rank metrics".to_string())?;
        if ranks.is_empty() {
            return Err("expected at least one per-DP-rank load metric".to_string());
        }

        let mut token_usage = 0.0f64;
        for rank in ranks {
            let rank_token_usage = rank
                .get("token_usage")
                .and_then(Value::as_f64)
                .ok_or_else(|| "missing numeric token_usage".to_string())?;
            if !rank_token_usage.is_finite() || !(0.0..=1.0).contains(&rank_token_usage) {
                return Err("token_usage must be finite and between 0 and 1".to_string());
            }
            token_usage = token_usage.max(rank_token_usage);
        }

        Ok(WorkerLoadMetrics { token_usage })
    }

    pub fn get_worker_urls(registry: &Arc<WorkerRegistry>) -> Vec<String> {
        registry
            .get_all()
            .iter()
            .map(|w| w.url().to_string())
            .collect()
    }

    pub async fn flush_cache_all(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
    ) -> FlushCacheResult {
        let workers = worker_registry.get_all();
        let total_workers = workers.len();

        let http_workers: Vec<_> = workers
            .into_iter()
            .filter(|w| matches!(w.connection_mode(), ConnectionMode::Http))
            .collect();

        if http_workers.is_empty() {
            return FlushCacheResult {
                successful: vec![],
                failed: vec![],
                total_workers,
                http_workers: 0,
                message: "No HTTP workers available for cache flush".to_string(),
            };
        }

        info!(
            "Flushing cache on {} HTTP workers (out of {} total)",
            http_workers.len(),
            total_workers
        );

        let responses = fan_out(&http_workers, client, "flush_cache", reqwest::Method::POST).await;

        let mut successful = Vec::new();
        let mut failed = Vec::new();

        for resp in responses {
            match resp.result {
                Ok(r) if r.status().is_success() => successful.push(resp.url),
                Ok(r) => failed.push((resp.url, format!("HTTP {}", r.status()))),
                Err(e) => failed.push((resp.url, e.to_string())),
            }
        }

        let message = if failed.is_empty() {
            format!(
                "Successfully flushed cache on all {} HTTP workers",
                successful.len()
            )
        } else {
            format!(
                "Cache flush: {} succeeded, {} failed",
                successful.len(),
                failed.len()
            )
        };

        info!("{}", message);

        FlushCacheResult {
            successful,
            failed,
            total_workers,
            http_workers: http_workers.len(),
            message,
        }
    }

    pub async fn get_all_worker_loads(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
    ) -> WorkerLoadsResult {
        let workers = worker_registry.get_all();
        let total_workers = workers.len();

        let futures: Vec<_> = workers
            .iter()
            .map(|worker| {
                let url = worker.url().to_string();
                let management_url = worker.management_url().to_string();
                let api_key = worker.api_key().clone();
                let worker_type = match worker.worker_type() {
                    WorkerType::Regular => None,
                    WorkerType::Prefill { .. } => Some("prefill".to_string()),
                    WorkerType::Decode => Some("decode".to_string()),
                };
                let is_http = matches!(worker.connection_mode(), ConnectionMode::Http);
                let client = client.clone();

                async move {
                    let load = if is_http {
                        Self::parse_load_response(&client, &management_url, api_key.as_deref())
                            .await
                    } else {
                        -1
                    };
                    WorkerLoadInfo {
                        worker: url,
                        worker_type,
                        load,
                    }
                }
            })
            .collect();

        let loads = future::join_all(futures).await;
        let successful = loads.iter().filter(|l| l.load >= 0).count();
        let failed = loads.iter().filter(|l| l.load < 0).count();

        WorkerLoadsResult {
            loads,
            total_workers,
            successful,
            failed,
        }
    }

    async fn parse_load_response(
        client: &reqwest::Client,
        url: &str,
        api_key: Option<&str>,
    ) -> isize {
        let load_url = format!("{}/get_load", url);
        let mut req = client.get(&load_url).timeout(REQUEST_TIMEOUT);
        if let Some(key) = api_key {
            req = req.bearer_auth(key);
        }

        match req.send().await {
            Ok(r) if r.status().is_success() => match r.json::<Value>().await {
                Ok(json) if json.is_array() => json
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|e| e.get("num_tokens").and_then(|v| v.as_i64()))
                    .sum::<i64>() as isize,
                _ => -1,
            },
            _ => -1,
        }
    }

    pub async fn get_engine_metrics(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
    ) -> EngineMetricsResult {
        let workers = worker_registry.get_all();

        if workers.is_empty() {
            return EngineMetricsResult::Err("No available workers".to_string());
        }

        let responses = fan_out(&workers, client, "metrics", reqwest::Method::GET).await;

        let mut metric_packs = Vec::new();
        for resp in responses {
            if let Ok(r) = resp.result {
                if r.status().is_success() {
                    if let Ok(text) = r.text().await {
                        metric_packs.push(MetricPack {
                            labels: vec![("worker_addr".into(), resp.url)],
                            metrics_text: text,
                        });
                    }
                }
            }
        }

        if metric_packs.is_empty() {
            return EngineMetricsResult::Err("All backend requests failed".to_string());
        }

        match crate::core::metrics_aggregator::aggregate_metrics(metric_packs) {
            Ok(text) => EngineMetricsResult::Ok(text),
            Err(e) => EngineMetricsResult::Err(format!("Failed to aggregate metrics: {}", e)),
        }
    }
}

/// Load monitoring service that periodically fetches worker loads
pub struct LoadMonitor {
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    client: reqwest::Client,
    interval: Duration,
    decode_interval: Option<Duration>,
    tx: watch::Sender<HashMap<String, isize>>,
    rx: watch::Receiver<HashMap<String, isize>>,
    monitor_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl LoadMonitor {
    pub fn new(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        client: reqwest::Client,
        interval_secs: u64,
        decode_interval_ms: Option<u64>,
    ) -> Self {
        let (tx, rx) = watch::channel(HashMap::new());

        Self {
            worker_registry,
            policy_registry,
            client,
            interval: Duration::from_secs(interval_secs),
            decode_interval: decode_interval_ms.map(Duration::from_millis),
            tx,
            rx,
            monitor_handle: Arc::new(Mutex::new(None)),
        }
    }

    pub async fn start(&self) {
        let mut handle_guard = self.monitor_handle.lock().await;
        if handle_guard.is_some() {
            debug!("Load monitoring already running");
            return;
        }

        info!(
            "Starting load monitoring with interval: {:?}",
            self.interval
        );

        let worker_registry = Arc::clone(&self.worker_registry);
        let policy_registry = Arc::clone(&self.policy_registry);
        let client = self.client.clone();
        let interval = self.interval;
        let decode_interval = self.decode_interval;
        let tx = self.tx.clone();

        let handle = tokio::spawn(async move {
            let policy_monitor = Self::monitor_loop(
                Arc::clone(&worker_registry),
                policy_registry,
                client.clone(),
                interval,
                tx,
            );
            if let Some(decode_interval) = decode_interval {
                tokio::join!(
                    policy_monitor,
                    Self::decode_monitor_loop(worker_registry, client, decode_interval)
                );
            } else {
                policy_monitor.await;
            }
        });

        *handle_guard = Some(handle);
    }

    pub async fn stop(&self) {
        let mut handle_guard = self.monitor_handle.lock().await;
        if let Some(handle) = handle_guard.take() {
            info!("Stopping load monitoring");
            handle.abort();
            let _ = handle.await; // Wait for task to finish
        }
    }

    pub fn subscribe(&self) -> watch::Receiver<HashMap<String, isize>> {
        self.rx.clone()
    }

    async fn monitor_loop(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        client: reqwest::Client,
        interval: Duration,
        tx: watch::Sender<HashMap<String, isize>>,
    ) {
        let mut interval_timer = tokio::time::interval(interval);

        loop {
            interval_timer.tick().await;

            let power_of_two_policies = policy_registry.get_all_power_of_two_policies();

            if power_of_two_policies.is_empty() {
                debug!("No PowerOfTwo policies found, skipping load fetch");
                continue;
            }

            let result = WorkerManager::get_all_worker_loads(&worker_registry, &client).await;

            let mut loads = HashMap::new();
            for load_info in result.loads {
                loads.insert(load_info.worker, load_info.load);
            }

            if !loads.is_empty() {
                debug!(
                    "Fetched loads from {} workers, updating {} PowerOfTwo policies",
                    loads.len(),
                    power_of_two_policies.len()
                );
                for policy in &power_of_two_policies {
                    policy.update_loads(&loads);
                }
                let _ = tx.send(loads);
            } else {
                warn!("No loads fetched from workers");
            }
        }
    }

    async fn decode_monitor_loop(
        worker_registry: Arc<WorkerRegistry>,
        client: reqwest::Client,
        interval: Duration,
    ) {
        info!(?interval, "Starting decode load monitoring");
        let mut interval_timer = tokio::time::interval(interval);

        loop {
            interval_timer.tick().await;
            Self::refresh_decode_loads_once(Arc::clone(&worker_registry), client.clone()).await;
        }
    }

    async fn refresh_decode_loads_once(
        worker_registry: Arc<WorkerRegistry>,
        client: reqwest::Client,
    ) {
        let workers = worker_registry
            .get_decode_workers()
            .into_iter()
            .filter(|worker| worker.is_available())
            .collect::<Vec<_>>();

        let mut observations = FuturesUnordered::new();
        for worker in workers {
            let client = client.clone();
            observations.push(async move {
                let result = WorkerManager::get_worker_load_metrics(worker.as_ref(), &client).await;
                (worker, result, Instant::now())
            });
        }

        while let Some((worker, result, observed_at)) = observations.next().await {
            match result {
                Ok(load) => worker_registry.update_decode_load(
                    worker.url(),
                    DecodeLoadSnapshot {
                        token_usage: load.token_usage,
                        observed_at,
                    },
                ),
                Err(error) => warn!(
                    worker = %worker.url(),
                    %error,
                    "Failed to refresh decode worker load; retaining previous snapshot"
                ),
            }
        }
    }

    pub async fn is_running(&self) -> bool {
        let handle_guard = self.monitor_handle.lock().await;
        handle_guard.is_some()
    }
}

impl Drop for LoadMonitor {
    fn drop(&mut self) {
        if let Ok(mut handle_guard) = self.monitor_handle.try_lock() {
            if let Some(handle) = handle_guard.take() {
                handle.abort();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::{
        routing::{get, post},
        Json, Router,
    };
    use serde_json::json;

    use super::*;
    use crate::core::{BasicWorkerBuilder, WorkerRegistry};

    #[tokio::test]
    async fn get_load_uses_management_url_and_preserves_worker_identity() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let management_url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new()
                    .route(
                        "/get_load",
                        get(|| async { Json(json!([{"num_tokens": 7}, {"num_tokens": 5}])) }),
                    )
                    .route(
                        "/v1/loads",
                        get(|| async {
                            Json(json!({
                                "loads": [
                                    {"num_running_reqs": 2, "num_waiting_reqs": 1, "token_usage": 0.75},
                                    {"num_running_reqs": 3, "num_waiting_reqs": 1, "token_usage": 0.9}
                                ]
                            }))
                        }),
                    )
                    .route("/metrics", get(|| async { "worker_metric 1\n" }))
                    .route("/flush_cache", post(|| async { Json(json!({"ok": true})) })),
            )
            .await
            .unwrap();
        });

        let inference_url = "http://127.0.0.1:1";
        let worker = Arc::new(
            BasicWorkerBuilder::new(inference_url)
                .management_url(management_url)
                .worker_type(WorkerType::Decode)
                .build(),
        );
        let registry = Arc::new(WorkerRegistry::new());
        registry.register(worker);

        let result = WorkerManager::get_all_worker_loads(&registry, &reqwest::Client::new()).await;

        assert_eq!(result.successful, 1);
        assert_eq!(result.failed, 0);
        assert_eq!(result.loads[0].worker, inference_url);
        assert_eq!(result.loads[0].load, 12);

        let worker = registry.get_all().pop().unwrap();
        let load = WorkerManager::get_worker_load_metrics(worker.as_ref(), &reqwest::Client::new())
            .await
            .unwrap();
        assert_eq!(load.token_usage, 0.9);

        let workers = registry.get_all();
        let metrics = fan_out(
            &workers,
            &reqwest::Client::new(),
            "metrics",
            reqwest::Method::GET,
        )
        .await;
        assert!(metrics[0].result.as_ref().unwrap().status().is_success());
        assert_eq!(metrics[0].url, inference_url);

        let flush = fan_out(
            &workers,
            &reqwest::Client::new(),
            "flush_cache",
            reqwest::Method::POST,
        )
        .await;
        assert!(flush[0].result.as_ref().unwrap().status().is_success());
        assert_eq!(flush[0].url, inference_url);

        let monitor = LoadMonitor::new(
            Arc::clone(&registry),
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin)),
            reqwest::Client::new(),
            60,
            Some(10),
        );
        monitor.start().await;
        let snapshot = tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if let Some(snapshot) = registry.get_decode_load(inference_url) {
                    break snapshot;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(snapshot.token_usage, 0.9);
        monitor.stop().await;

        server.abort();
    }

    #[tokio::test]
    async fn decode_load_snapshot_is_published_without_waiting_for_slow_worker() {
        let fast_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let fast_management_url = format!("http://{}", fast_listener.local_addr().unwrap());
        let fast_server = tokio::spawn(async move {
            axum::serve(
                fast_listener,
                Router::new().route(
                    "/v1/loads",
                    get(|| async { Json(json!({"loads": [{"token_usage": 0.4}]})) }),
                ),
            )
            .await
            .unwrap();
        });

        let release_slow_worker = Arc::new(tokio::sync::Notify::new());
        let slow_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let slow_management_url = format!("http://{}", slow_listener.local_addr().unwrap());
        let slow_notify = Arc::clone(&release_slow_worker);
        let slow_server = tokio::spawn(async move {
            axum::serve(
                slow_listener,
                Router::new().route(
                    "/v1/loads",
                    get(move || {
                        let slow_notify = Arc::clone(&slow_notify);
                        async move {
                            slow_notify.notified().await;
                            Json(json!({"loads": [{"token_usage": 0.8}]}))
                        }
                    }),
                ),
            )
            .await
            .unwrap();
        });

        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::new(
            BasicWorkerBuilder::new("http://fast-inference")
                .management_url(fast_management_url)
                .worker_type(WorkerType::Decode)
                .build(),
        ));
        registry.register(Arc::new(
            BasicWorkerBuilder::new("http://slow-inference")
                .management_url(slow_management_url)
                .worker_type(WorkerType::Decode)
                .build(),
        ));

        let refresh_registry = Arc::clone(&registry);
        let refresh = tokio::spawn(async move {
            LoadMonitor::refresh_decode_loads_once(refresh_registry, reqwest::Client::new()).await;
        });

        let fast_snapshot = tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if let Some(snapshot) = registry.get_decode_load("http://fast-inference") {
                    break snapshot;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(fast_snapshot.token_usage, 0.4);
        assert!(!refresh.is_finished());

        release_slow_worker.notify_one();
        refresh.await.unwrap();
        assert_eq!(
            registry
                .get_decode_load("http://slow-inference")
                .unwrap()
                .token_usage,
            0.8
        );

        fast_server.abort();
        slow_server.abort();
    }
}

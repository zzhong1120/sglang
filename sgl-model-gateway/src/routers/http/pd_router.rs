use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;
use memchr::memmem;
use reqwest::Client;
use serde::Serialize;
use serde_json::{json, Value};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tracing::{debug, error, info, warn};

use super::pd_types::api_path;
use crate::{
    config::types::RetryConfig,
    core::{
        is_retryable_status, DecodeInFlightGuard, HashRing, RetryExecutor, Worker, WorkerLoadGuard,
        WorkerRegistry, WorkerType, UNKNOWN_MODEL_ID,
    },
    observability::{
        events::{self, Event},
        metrics::{bool_to_static_str, metrics_labels, Metrics},
        otel_trace::inject_trace_context_http,
    },
    policies::{LoadBalancingPolicy, PolicyRegistry, SelectWorkerInfo},
    protocols::{
        chat::{ChatCompletionRequest, ChatMessage, MessageContent},
        classify::ClassifyRequest,
        common::{InputIds, StringOrArray},
        completion::CompletionRequest,
        embedding::EmbeddingRequest,
        generate::GenerateRequest,
        rerank::RerankRequest,
    },
    routers::{
        error,
        grpc::utils::{error_type_from_status, route_to_endpoint},
        header_utils, RouterTrait,
    },
};

#[derive(Debug)]
pub struct PDRouter {
    pub worker_registry: Arc<WorkerRegistry>,
    pub policy_registry: Arc<PolicyRegistry>,
    pub client: Client,
    pub retry_config: RetryConfig,
    pub api_key: Option<String>,
    pub enable_igw: bool,
    pub decode_only_routing: bool,
    pub decode_pushback_max_active_requests: Option<usize>,
    pub decode_pushback_max_token_usage: Option<f64>,
    pub decode_pushback_snapshot_ttl: Duration,
}

#[derive(Clone)]
struct PDRequestContext<'a> {
    route: &'a str,
    batch_size: Option<usize>,
    is_stream: bool,
    return_logprob: bool,
    request_text: Option<String>,
    model_id: Option<&'a str>,
    headers: Option<HeaderMap>,
}

#[derive(Clone, Debug)]
struct PDRetryExclusions {
    prefill_url: String,
    decode_url: String,
}

#[derive(Clone, Debug)]
struct WorkerPushbackLoad {
    worker: String,
    inflight_requests: usize,
    token_usage: Option<f64>,
    snapshot_age_ms: Option<u128>,
    overloaded: bool,
    error: Option<String>,
}

#[derive(Debug)]
struct PDWorkerSelection {
    prefill: Arc<dyn Worker>,
    decode: Arc<dyn Worker>,
    decode_inflight_guard: Option<DecodeInFlightGuard>,
}

#[derive(Debug)]
enum PDSelectionError {
    Unavailable(String),
    Pushback {
        max_active_requests: Option<usize>,
        max_token_usage: Option<f64>,
        worker_loads: Vec<WorkerPushbackLoad>,
    },
}

impl std::fmt::Display for PDSelectionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(message) => f.write_str(message),
            Self::Pushback {
                max_active_requests,
                max_token_usage,
                worker_loads: _,
            } => write!(
                f,
                "all available decode workers reached a configured load limit (active_requests={max_active_requests:?}, token_usage={max_token_usage:?})"
            ),
        }
    }
}

impl PDRouter {
    fn is_worker_outcome_success(result: &Result<reqwest::Response, reqwest::Error>) -> bool {
        match result {
            Ok(response) => {
                let status = response.status();
                status.is_success() || status.is_client_error()
            }
            Err(_) => false,
        }
    }

    fn record_dual_dispatch_outcomes(
        prefill: &Arc<dyn Worker>,
        prefill_success: bool,
        decode: &Arc<dyn Worker>,
        decode_success: bool,
    ) {
        prefill.record_outcome(prefill_success);
        decode.record_outcome(decode_success);
    }

    fn record_decode_only_outcome(decode: &Arc<dyn Worker>, decode_success: bool) {
        decode.record_outcome(decode_success);
    }

    async fn proxy_to_first_prefill_worker(
        &self,
        endpoint: &str,
        headers: Option<Vec<(String, String)>>,
    ) -> Response {
        let workers = self.worker_registry.get_prefill_workers();
        let first_worker_url = workers.first().map(|w| w.url().to_string());

        if let Some(worker_url) = first_worker_url {
            self.proxy_to_worker(worker_url, endpoint, headers).await
        } else {
            error::service_unavailable("no_prefill_servers", "No prefill servers available")
        }
    }

    async fn proxy_to_worker(
        &self,
        worker_url: String,
        endpoint: &str,
        headers: Option<Vec<(String, String)>>,
    ) -> Response {
        let url = format!("{}/{}", worker_url, endpoint);
        let mut request_builder = self.client.get(&url);

        if let Some(headers) = headers {
            for (name, value) in headers {
                request_builder = request_builder.header(name, value);
            }
        }

        match request_builder.send().await {
            Ok(res) if res.status().is_success() => {
                let response_headers = header_utils::preserve_response_headers(res.headers());

                match res.bytes().await {
                    Ok(body) => {
                        let mut response = Response::new(Body::from(body));
                        *response.status_mut() = StatusCode::OK;
                        *response.headers_mut() = response_headers;
                        response
                    }
                    Err(e) => {
                        error!("Failed to read response body: {}", e);
                        error::internal_error(
                            "read_response_body_failed",
                            format!("Failed to read response body: {}", e),
                        )
                    }
                }
            }
            Ok(res) => {
                let status = StatusCode::from_u16(res.status().as_u16())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                // Use the status code to determine which error function to use
                match status {
                    StatusCode::BAD_REQUEST => error::bad_request(
                        "server_bad_request",
                        format!("Server returned status: {}", res.status()),
                    ),
                    StatusCode::NOT_FOUND => error::not_found(
                        "server_not_found",
                        format!("Server returned status: {}", res.status()),
                    ),
                    StatusCode::INTERNAL_SERVER_ERROR => error::internal_error(
                        "server_internal_error",
                        format!("Server returned status: {}", res.status()),
                    ),
                    StatusCode::SERVICE_UNAVAILABLE => error::service_unavailable(
                        "server_unavailable",
                        format!("Server returned status: {}", res.status()),
                    ),
                    StatusCode::BAD_GATEWAY => error::bad_gateway(
                        "server_bad_gateway",
                        format!("Server returned status: {}", res.status()),
                    ),
                    _ => error::internal_error(
                        "server_error",
                        format!("Server returned status: {}", res.status()),
                    ),
                }
            }
            Err(e) => {
                error!("Failed to proxy request server: {}", e);
                error::internal_error(
                    "proxy_request_failed",
                    format!("Failed to proxy request: {}", e),
                )
            }
        }
    }

    pub async fn new(ctx: &Arc<crate::app_context::AppContext>) -> Result<Self, String> {
        Ok(PDRouter {
            worker_registry: Arc::clone(&ctx.worker_registry),
            policy_registry: Arc::clone(&ctx.policy_registry),
            client: ctx.client.clone(),
            retry_config: ctx.router_config.effective_retry_config(),
            api_key: ctx.router_config.api_key.clone(),
            enable_igw: ctx.router_config.enable_igw,
            decode_only_routing: matches!(
                &ctx.router_config.mode,
                crate::config::types::RoutingMode::PrefillDecode {
                    decode_only_routing: true,
                    ..
                }
            ),
            decode_pushback_max_active_requests: ctx
                .router_config
                .pd_decode_pushback_max_active_requests,
            decode_pushback_max_token_usage: ctx.router_config.pd_decode_pushback_max_token_usage,
            decode_pushback_snapshot_ttl: Duration::from_millis(
                ctx.router_config
                    .pd_decode_pushback_poll_interval_ms
                    .saturating_mul(3),
            ),
        })
    }

    fn handle_server_selection_error(selection_error: PDSelectionError) -> Response {
        match selection_error {
            PDSelectionError::Unavailable(message) => {
                error!("Failed to select PD pair error={}", message);
                error::service_unavailable(
                    "server_selection_failed",
                    format!("No available servers: {message}"),
                )
            }
            PDSelectionError::Pushback {
                max_active_requests,
                max_token_usage,
                worker_loads,
            } => {
                warn!(
                    ?max_active_requests,
                    ?max_token_usage,
                    worker_loads = ?worker_loads,
                    "Decode pushback: all available decode workers are at capacity"
                );
                error::too_many_requests(
                    "pd_decode_pushback",
                    "All available decode workers reached a configured load limit",
                )
            }
        }
    }

    fn handle_serialization_error(error: impl std::fmt::Display) -> Response {
        error!("Failed to serialize request error={}", error);
        error::internal_error("serialization_failed", "Failed to serialize request")
    }

    fn get_generate_batch_size(req: &GenerateRequest) -> Option<usize> {
        // GenerateRequest doesn't support batch via arrays, only via input_ids
        if let Some(InputIds::Batch(batches)) = &req.input_ids {
            if !batches.is_empty() {
                return Some(batches.len());
            }
        }
        None
    }

    fn get_chat_batch_size(req: &ChatCompletionRequest) -> Option<usize> {
        if let Some(n) = req.n {
            if n > 1 {
                return Some(n as usize);
            }
        }
        None
    }

    fn get_completion_batch_size(req: &CompletionRequest) -> Option<usize> {
        if let StringOrArray::Array(arr) = &req.prompt {
            if !arr.is_empty() {
                return Some(arr.len());
            }
        }
        None
    }

    // Static key strings to avoid per-request allocations
    const BOOTSTRAP_HOST_KEY: &'static str = "bootstrap_host";
    const BOOTSTRAP_PORT_KEY: &'static str = "bootstrap_port";
    const BOOTSTRAP_ROOM_KEY: &'static str = "bootstrap_room";
    const REQUEST_ID_HEADER: &'static str = "x-request-id";

    fn inject_bootstrap_into_value(
        mut original: Value,
        prefill_worker: &dyn Worker,
        batch_size: Option<usize>,
    ) -> Result<Value, String> {
        let obj = original
            .as_object_mut()
            .ok_or_else(|| "Request must be a JSON object".to_string())?;

        if let Some(n) = batch_size {
            let mut hosts = Vec::with_capacity(n);
            let mut ports = Vec::with_capacity(n);
            let mut rooms = Vec::with_capacity(n);
            for _ in 0..n {
                hosts.push(prefill_worker.bootstrap_host());
                ports.push(prefill_worker.bootstrap_port());
                rooms.push(super::pd_types::generate_room_id());
            }
            // Use static string keys to avoid per-request allocations
            obj.insert(
                Self::BOOTSTRAP_HOST_KEY.to_string(),
                Value::Array(hosts.into_iter().map(Value::from).collect()),
            );
            obj.insert(
                Self::BOOTSTRAP_PORT_KEY.to_string(),
                Value::Array(
                    ports
                        .into_iter()
                        .map(|p| match p {
                            Some(v) => Value::from(v),
                            None => Value::Null,
                        })
                        .collect(),
                ),
            );
            obj.insert(
                Self::BOOTSTRAP_ROOM_KEY.to_string(),
                Value::Array(rooms.into_iter().map(Value::from).collect()),
            );
        } else {
            // Use static string keys to avoid per-request allocations
            obj.insert(
                Self::BOOTSTRAP_HOST_KEY.to_string(),
                Value::from(prefill_worker.bootstrap_host()),
            );
            obj.insert(
                Self::BOOTSTRAP_PORT_KEY.to_string(),
                match prefill_worker.bootstrap_port() {
                    Some(v) => Value::from(v),
                    None => Value::Null,
                },
            );
            obj.insert(
                Self::BOOTSTRAP_ROOM_KEY.to_string(),
                Value::from(super::pd_types::generate_room_id()),
            );
        }
        Ok(original)
    }

    fn inject_bootstrap_host_only_into_value(
        mut original: Value,
        prefill_worker: &dyn Worker,
        batch_size: Option<usize>,
    ) -> Result<Value, String> {
        let obj = original
            .as_object_mut()
            .ok_or_else(|| "Request must be a JSON object".to_string())?;

        if let Some(n) = batch_size {
            let mut hosts = Vec::with_capacity(n);
            for _ in 0..n {
                hosts.push(prefill_worker.bootstrap_host());
            }
            obj.insert(
                Self::BOOTSTRAP_HOST_KEY.to_string(),
                Value::Array(hosts.into_iter().map(Value::from).collect()),
            );
        } else {
            obj.insert(
                Self::BOOTSTRAP_HOST_KEY.to_string(),
                Value::from(prefill_worker.bootstrap_host()),
            );
        }

        Ok(original)
    }

    fn request_id_for_logs(headers: Option<&HeaderMap>) -> &str {
        headers
            .and_then(|h| h.get(Self::REQUEST_ID_HEADER))
            .and_then(|v| v.to_str().ok())
            .unwrap_or("unknown")
    }

    async fn execute_dual_dispatch<T: Serialize + Clone>(
        &self,
        headers: Option<&HeaderMap>,
        original_request: &T,
        context: PDRequestContext<'_>,
    ) -> Response {
        let start_time = Instant::now();

        let route = context.route;
        let model = context.model_id.unwrap_or(UNKNOWN_MODEL_ID);
        let endpoint = route_to_endpoint(route);

        // Record request start (Layer 2)
        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_PD,
            metrics_labels::CONNECTION_HTTP,
            model,
            endpoint,
            bool_to_static_str(context.is_stream),
        );
        // Clone request once outside the retry loop, then use Arc to share across attempts
        // This avoids O(retries) clones by sharing the same data
        let shared_request = Arc::new(original_request.clone());
        let service_unavailable_exclusions: Arc<Mutex<Option<PDRetryExclusions>>> =
            Arc::new(Mutex::new(None));
        let response = RetryExecutor::execute_response_with_retry(
            &self.retry_config,
            {
                let service_unavailable_exclusions = Arc::clone(&service_unavailable_exclusions);
                move |attempt: u32| {
                    // Clone Arc (cheap reference count increment) instead of cloning the entire request
                    let shared_request = Arc::clone(&shared_request);
                    let context = context.clone();
                    let service_unavailable_exclusions =
                        Arc::clone(&service_unavailable_exclusions);
                    async move {
                        let exclusions = service_unavailable_exclusions
                            .lock()
                            .ok()
                            .and_then(|guard| guard.clone());

                        let selection = match self
                            .select_pd_pair_for_request_excluding(
                                context.request_text.as_deref(),
                                context.model_id,
                                context.headers.as_ref(),
                                exclusions.as_ref(),
                            )
                            .await
                        {
                            Ok(pair) => pair,
                            Err(e) => {
                                return Self::handle_server_selection_error(e);
                            }
                        };
                        let PDWorkerSelection {
                            prefill,
                            decode,
                            decode_inflight_guard,
                        } = selection;

                        info!(
                            request_id = Self::request_id_for_logs(headers),
                            route = context.route,
                            attempt,
                            prefill_url = %prefill.url(),
                            decode_url = %decode.url(),
                            decode_only_routing = self.decode_only_routing,
                            is_stream = context.is_stream,
                            batch_size = context.batch_size.unwrap_or(1),
                            "selected pd workers"
                        );

                        debug!(
                            "PD retry attempt {} using prefill={} decode={}",
                            attempt,
                            prefill.url(),
                            decode.url()
                        );

                        let mut json_request = match serde_json::to_value(shared_request.as_ref()) {
                            Ok(v) => v,
                            Err(e) => return Self::handle_serialization_error(e),
                        };

                        json_request = match if self.decode_only_routing {
                            Self::inject_bootstrap_host_only_into_value(
                                json_request,
                                prefill.as_ref(),
                                context.batch_size,
                            )
                        } else {
                            Self::inject_bootstrap_into_value(
                                json_request,
                                prefill.as_ref(),
                                context.batch_size,
                            )
                        } {
                            Ok(v) => v,
                            Err(e) => return Self::handle_serialization_error(e),
                        };

                        let response = if self.decode_only_routing {
                            self.execute_decode_only_dispatch_internal(
                                headers,
                                json_request,
                                context,
                                Arc::clone(&prefill),
                                Arc::clone(&decode),
                                decode_inflight_guard,
                                start_time,
                            )
                            .await
                        } else {
                            debug_assert!(decode_inflight_guard.is_none());
                            self.execute_dual_dispatch_internal(
                                headers,
                                json_request,
                                context,
                                Arc::clone(&prefill),
                                Arc::clone(&decode),
                                start_time,
                            )
                            .await
                        };

                        let status = response.status();

                        if self.decode_only_routing {
                            if let Ok(mut guard) = service_unavailable_exclusions.lock() {
                                *guard = if status == StatusCode::SERVICE_UNAVAILABLE {
                                    Some(PDRetryExclusions {
                                        prefill_url: prefill.url().to_string(),
                                        decode_url: decode.url().to_string(),
                                    })
                                } else {
                                    None
                                };
                            }
                        }

                        // Record worker errors for server errors (5xx)
                        if status.is_server_error() {
                            let error_type = error_type_from_status(status);
                            Metrics::record_worker_error(
                                metrics_labels::WORKER_PREFILL,
                                metrics_labels::CONNECTION_HTTP,
                                error_type,
                            );
                            Metrics::record_worker_error(
                                metrics_labels::WORKER_DECODE,
                                metrics_labels::CONNECTION_HTTP,
                                error_type,
                            );
                        }

                        response
                    }
                }
            },
            |res, _attempt| {
                is_retryable_status(res.status())
                    && error::extract_error_code_from_response(res) != "pd_decode_pushback"
            },
            |delay, attempt| {
                // Layer 3 worker metrics (PD mode uses both prefill and decode workers)
                Metrics::record_worker_retry(metrics_labels::WORKER_PREFILL, endpoint);
                Metrics::record_worker_retry(metrics_labels::WORKER_DECODE, endpoint);
                Metrics::record_worker_retry_backoff(attempt, delay);
            },
            || {
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_PREFILL, endpoint);
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_DECODE, endpoint);
            },
        )
        .await;

        // Record Layer 2 metrics
        let duration = start_time.elapsed();
        if response.status().is_success() {
            Metrics::record_router_duration(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_PD,
                metrics_labels::CONNECTION_HTTP,
                model,
                endpoint,
                duration,
            );
        } else if !is_retryable_status(response.status()) {
            Metrics::record_router_error(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_PD,
                metrics_labels::CONNECTION_HTTP,
                model,
                endpoint,
                error_type_from_status(response.status()),
            );
        }

        response
    }

    async fn handle_decode_error_response(&self, res: reqwest::Response) -> Response {
        let status = res.status();

        // HTTP errors precede streaming; return JSON without reusing the worker's Content-Length.
        match res.bytes().await {
            Ok(error_body) => {
                // Try to parse error message from body, fallback to status-based error
                let error_message = if let Ok(error_json) =
                    serde_json::from_slice::<Value>(&error_body)
                {
                    if let Some(msg) = error_json
                        .get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(|m| m.as_str())
                    {
                        msg.to_string()
                    } else if let Some(msg) = error_json.get("message").and_then(|m| m.as_str()) {
                        msg.to_string()
                    } else {
                        String::from_utf8_lossy(&error_body).to_string()
                    }
                } else {
                    String::from_utf8_lossy(&error_body).to_string()
                };

                let status_code = StatusCode::from_u16(status.as_u16())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                let error_code = match status_code {
                    StatusCode::BAD_REQUEST => "decode_bad_request",
                    StatusCode::NOT_FOUND => "decode_not_found",
                    StatusCode::TOO_MANY_REQUESTS => "decode_too_many_requests",
                    StatusCode::INTERNAL_SERVER_ERROR => "decode_internal_error",
                    StatusCode::SERVICE_UNAVAILABLE => "decode_unavailable",
                    StatusCode::BAD_GATEWAY => "decode_bad_gateway",
                    _ => "decode_error",
                };

                Self::create_decode_error_response(status_code, error_code, error_message)
            }
            Err(e) => {
                let error_message = format!("Decode server error: {}", e);
                let status_code = StatusCode::from_u16(status.as_u16())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                Self::create_decode_error_response(status_code, "decode_read_failed", error_message)
            }
        }
    }

    fn create_decode_error_response(
        status_code: StatusCode,
        error_code: &str,
        error_message: String,
    ) -> Response {
        match status_code {
            StatusCode::BAD_REQUEST => error::bad_request(error_code, error_message),
            StatusCode::NOT_FOUND => error::not_found(error_code, error_message),
            StatusCode::INTERNAL_SERVER_ERROR => error::internal_error(error_code, error_message),
            StatusCode::SERVICE_UNAVAILABLE => {
                error::service_unavailable(error_code, error_message)
            }
            StatusCode::BAD_GATEWAY => error::bad_gateway(error_code, error_message),
            _ if status_code.is_client_error() || status_code.is_server_error() => {
                error::create_error(status_code, error_code, error_message)
            }
            _ => error::internal_error(error_code, error_message),
        }
    }

    // Internal method that performs the actual dual dispatch (without retry logic)
    async fn execute_dual_dispatch_internal(
        &self,
        headers: Option<&HeaderMap>,
        json_request: Value,
        context: PDRequestContext<'_>,
        prefill: Arc<dyn Worker>,
        decode: Arc<dyn Worker>,
        _start_time: Instant,
    ) -> Response {
        // For non-streaming: use guard for automatic load management
        // For streaming: load will be managed in create_streaming_response
        let _prefill_guard =
            (!context.is_stream).then(|| WorkerLoadGuard::new(prefill.clone(), headers));
        let _decode_guard =
            (!context.is_stream).then(|| WorkerLoadGuard::new(decode.clone(), headers));

        let mut headers_with_trace = headers.cloned().unwrap_or_default();
        inject_trace_context_http(&mut headers_with_trace);
        let headers = Some(&headers_with_trace);

        // Build both requests
        let prefill_request = self.build_post_with_headers(
            &self.client,
            prefill.url(),
            context.route,
            &json_request,
            headers,
            false,
        );
        let decode_request = self.build_post_with_headers(
            &self.client,
            decode.url(),
            context.route,
            &json_request,
            headers,
            false,
        );

        info!(
            request_id = Self::request_id_for_logs(headers),
            route = context.route,
            prefill_url = %prefill.url(),
            decode_url = %decode.url(),
            is_stream = context.is_stream,
            return_logprob = context.return_logprob,
            "dispatching pd request to prefill and decode workers"
        );

        // Send both requests concurrently and wait for both
        // Note: Using borrowed references avoids heap allocation
        events::RequestPDSentEvent {
            prefill_url: prefill.url(),
            decode_url: decode.url(),
        }
        .emit();

        let (prefill_result, decode_result) =
            tokio::join!(prefill_request.send(), decode_request.send());

        Self::record_dual_dispatch_outcomes(
            &prefill,
            Self::is_worker_outcome_success(&prefill_result),
            &decode,
            Self::is_worker_outcome_success(&decode_result),
        );

        events::RequestReceivedEvent {}.emit();

        // Process decode response
        match decode_result {
            Ok(res) => {
                let status = StatusCode::from_u16(res.status().as_u16())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                debug!("Decode response status: {}", status);

                if !status.is_success() {
                    error!(
                        "Decode server returned error status decode_url={} status={}",
                        decode.url(),
                        status
                    );

                    return self.handle_decode_error_response(res).await;
                }

                // Process prefill response
                let prefill_body = if context.return_logprob {
                    match self
                        .process_prefill_response(
                            prefill_result,
                            prefill.url(),
                            context.return_logprob,
                        )
                        .await
                    {
                        Ok((_, body)) => body,
                        Err(error_response) => return error_response,
                    }
                } else {
                    // Even if we don't need logprobs, we should check prefill status
                    match self
                        .process_prefill_response(prefill_result, prefill.url(), false)
                        .await
                    {
                        Ok((_, body)) => body,
                        Err(error_response) => return error_response,
                    }
                };

                if context.is_stream {
                    // Streaming response
                    let prefill_logprobs = if context.return_logprob {
                        prefill_body
                            .as_ref()
                            .and_then(|body| serde_json::from_slice::<Value>(body).ok())
                            .and_then(|json| {
                                json.pointer("/meta_info/input_token_logprobs").cloned()
                            })
                    } else {
                        None
                    };

                    let response_headers = header_utils::preserve_response_headers(res.headers());

                    self.create_streaming_response(
                        res.bytes_stream(),
                        status,
                        prefill_logprobs,
                        context.return_logprob,
                        None,
                        Some(response_headers),
                        prefill,
                        decode,
                        None,
                    )
                } else {
                    // Non-streaming response
                    if context.return_logprob {
                        self.process_non_streaming_response(
                            res,
                            status,
                            context.return_logprob,
                            prefill_body,
                        )
                        .await
                    } else {
                        // Direct passthrough when no logprobs needed
                        let response_headers =
                            header_utils::preserve_response_headers(res.headers());

                        match res.bytes().await {
                            Ok(decode_body) => {
                                let mut response = Response::new(Body::from(decode_body));
                                *response.status_mut() = status;
                                *response.headers_mut() = response_headers;
                                response
                            }
                            Err(e) => {
                                error!("Failed to read decode response: {}", e);
                                error::internal_error(
                                    "read_response_failed",
                                    "Failed to read response",
                                )
                            }
                        }
                    }
                }
            }
            Err(e) => {
                error!(
                    decode_url = %decode.url(),
                    error = %e,
                    "Decode request failed"
                );
                error::bad_gateway("decode_server_error", format!("Decode server error: {}", e))
            }
        }
    }

    // Internal method for decode-only dispatch with bootstrap_host injection.
    async fn execute_decode_only_dispatch_internal(
        &self,
        headers: Option<&HeaderMap>,
        json_request: Value,
        context: PDRequestContext<'_>,
        prefill: Arc<dyn Worker>,
        decode: Arc<dyn Worker>,
        mut decode_inflight_guard: Option<DecodeInFlightGuard>,
        _start_time: Instant,
    ) -> Response {
        let _prefill_guard =
            (!context.is_stream).then(|| WorkerLoadGuard::new(prefill.clone(), headers));
        let _decode_guard =
            (!context.is_stream).then(|| WorkerLoadGuard::new(decode.clone(), headers));

        let mut headers_with_trace = headers.cloned().unwrap_or_default();
        inject_trace_context_http(&mut headers_with_trace);
        let headers = Some(&headers_with_trace);

        let decode_request = self.build_post_with_headers(
            &self.client,
            decode.url(),
            context.route,
            &json_request,
            headers,
            false,
        );

        info!(
            request_id = Self::request_id_for_logs(headers),
            route = context.route,
            prefill_url = %prefill.url(),
            decode_url = %decode.url(),
            is_stream = context.is_stream,
            bootstrap_host = %prefill.bootstrap_host(),
            "dispatching pd decode-only request"
        );

        events::RequestPDSentEvent {
            prefill_url: prefill.url(),
            decode_url: decode.url(),
        }
        .emit();

        let decode_result = decode_request.send().await;

        // Decode-only routing does not actually send a request to the selected prefill worker.
        Self::record_decode_only_outcome(&decode, Self::is_worker_outcome_success(&decode_result));

        events::RequestReceivedEvent {}.emit();

        match decode_result {
            Ok(res) => {
                let status = StatusCode::from_u16(res.status().as_u16())
                    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                debug!("Decode-only response status: {}", status);

                if !status.is_success() {
                    error!(
                        "Decode server returned error status in decode-only mode decode_url={} status={}",
                        decode.url(),
                        status
                    );

                    return self.handle_decode_error_response(res).await;
                }

                if context.is_stream {
                    let response_headers = header_utils::preserve_response_headers(res.headers());
                    self.create_streaming_response(
                        res.bytes_stream(),
                        status,
                        None,
                        false,
                        None,
                        Some(response_headers),
                        prefill,
                        decode,
                        decode_inflight_guard.take(),
                    )
                } else {
                    let response_headers = header_utils::preserve_response_headers(res.headers());

                    match res.bytes().await {
                        Ok(decode_body) => {
                            let mut response = Response::new(Body::from(decode_body));
                            *response.status_mut() = status;
                            *response.headers_mut() = response_headers;
                            response
                        }
                        Err(e) => {
                            error!("Failed to read decode-only response: {}", e);
                            error::internal_error("read_response_failed", "Failed to read response")
                        }
                    }
                }
            }
            Err(e) => {
                error!(
                    decode_url = %decode.url(),
                    error = %e,
                    "Decode request failed in decode-only mode"
                );
                error::bad_gateway("decode_server_error", format!("Decode server error: {}", e))
            }
        }
    }

    fn policies_need_request_text(&self) -> bool {
        let prefill_policy = self.policy_registry.get_prefill_policy();
        let decode_policy = self.policy_registry.get_decode_policy();
        prefill_policy.needs_request_text() || decode_policy.needs_request_text()
    }

    async fn select_pd_pair(
        &self,
        request_text: Option<&str>,
        model_id: Option<&str>,
        headers: Option<&HeaderMap>,
    ) -> Result<(Arc<dyn Worker>, Arc<dyn Worker>), PDSelectionError> {
        self.select_pd_pair_excluding(request_text, model_id, headers, None)
            .await
    }

    async fn select_pd_pair_excluding(
        &self,
        request_text: Option<&str>,
        model_id: Option<&str>,
        headers: Option<&HeaderMap>,
        exclusions: Option<&PDRetryExclusions>,
    ) -> Result<(Arc<dyn Worker>, Arc<dyn Worker>), PDSelectionError> {
        let selection = self
            .select_pd_pair_internal(request_text, model_id, headers, exclusions, false)
            .await?;
        Ok((selection.prefill, selection.decode))
    }

    async fn select_pd_pair_for_request_excluding(
        &self,
        request_text: Option<&str>,
        model_id: Option<&str>,
        headers: Option<&HeaderMap>,
        exclusions: Option<&PDRetryExclusions>,
    ) -> Result<PDWorkerSelection, PDSelectionError> {
        self.select_pd_pair_internal(request_text, model_id, headers, exclusions, true)
            .await
    }

    async fn select_pd_pair_internal(
        &self,
        request_text: Option<&str>,
        model_id: Option<&str>,
        headers: Option<&HeaderMap>,
        exclusions: Option<&PDRetryExclusions>,
        acquire_decode_inflight: bool,
    ) -> Result<PDWorkerSelection, PDSelectionError> {
        let effective_model_id = if !self.enable_igw { None } else { model_id };

        debug!(
            "Selecting PD pair: enable_igw={}, model_id={:?}, effective_model_id={:?}",
            self.enable_igw, model_id, effective_model_id
        );

        let prefill_workers = if let Some(model) = effective_model_id {
            self.worker_registry
                .get_by_model(model)
                .iter()
                .filter(|w| matches!(w.worker_type(), WorkerType::Prefill { .. }))
                .cloned()
                .collect()
        } else {
            self.worker_registry.get_prefill_workers()
        };

        let all_decode_workers = if let Some(model) = effective_model_id {
            self.worker_registry
                .get_by_model(model)
                .iter()
                .filter(|w| matches!(w.worker_type(), WorkerType::Decode))
                .cloned()
                .collect()
        } else {
            self.worker_registry.get_decode_workers()
        };
        let mut decode_workers = self.apply_decode_pushback(&all_decode_workers).await?;

        let prefill_policy = self.policy_registry.get_prefill_policy();
        let decode_policy = self.policy_registry.get_decode_policy();

        // Get cached hash ring for consistent hashing
        let hash_ring = self
            .worker_registry
            .get_hash_ring(effective_model_id.unwrap_or(UNKNOWN_MODEL_ID));

        let prefill = Self::pick_worker_by_policy_arc(
            &prefill_workers,
            &*prefill_policy,
            request_text,
            headers,
            hash_ring.clone(),
            "prefill",
            exclusions.map(|e| e.prefill_url.as_str()),
        )
        .await
        .map_err(PDSelectionError::Unavailable)?;

        let (decode, decode_inflight_guard) = loop {
            let decode = Self::pick_worker_by_policy_arc(
                &decode_workers,
                &*decode_policy,
                request_text,
                headers,
                hash_ring.clone(),
                "decode",
                exclusions.map(|e| e.decode_url.as_str()),
            )
            .await
            .map_err(PDSelectionError::Unavailable)?;

            if !acquire_decode_inflight
                || !self.decode_only_routing
                || (self.decode_pushback_max_active_requests.is_none()
                    && self.decode_pushback_max_token_usage.is_none())
            {
                break (decode, None);
            }
            if let Some(guard) = self
                .worker_registry
                .try_acquire_decode_inflight(decode.url(), self.decode_pushback_max_active_requests)
            {
                break (decode, Some(guard));
            }

            decode_workers.retain(|worker| worker.url() != decode.url());
            if decode_workers.is_empty() {
                return match self.apply_decode_pushback(&all_decode_workers).await {
                    Err(error) => Err(error),
                    Ok(_) => Err(PDSelectionError::Unavailable(
                        "decode in-flight capacity changed concurrently".to_string(),
                    )),
                };
            }
        };

        // Record worker selection metrics (Layer 3)
        let model = model_id.unwrap_or(UNKNOWN_MODEL_ID);
        Metrics::record_worker_selection(
            metrics_labels::WORKER_PREFILL,
            metrics_labels::CONNECTION_HTTP,
            model,
            prefill_policy.name(),
        );
        Metrics::record_worker_selection(
            metrics_labels::WORKER_DECODE,
            metrics_labels::CONNECTION_HTTP,
            model,
            decode_policy.name(),
        );

        Ok(PDWorkerSelection {
            prefill,
            decode,
            decode_inflight_guard,
        })
    }

    async fn apply_decode_pushback(
        &self,
        workers: &[Arc<dyn Worker>],
    ) -> Result<Vec<Arc<dyn Worker>>, PDSelectionError> {
        if self.decode_pushback_max_active_requests.is_none()
            && self.decode_pushback_max_token_usage.is_none()
        {
            return Ok(workers.to_vec());
        }
        if !self.decode_only_routing {
            return Ok(workers.to_vec());
        }

        let available_workers = workers
            .iter()
            .filter(|worker| worker.is_available())
            .cloned()
            .collect::<Vec<_>>();
        if available_workers.is_empty() {
            return Ok(workers.to_vec());
        }

        let reports = available_workers
            .iter()
            .map(|worker| {
                let inflight_requests = self.worker_registry.decode_inflight_count(worker.url());
                let active_overloaded = self
                    .decode_pushback_max_active_requests
                    .is_some_and(|limit| inflight_requests >= limit);

                let snapshot = self.worker_registry.get_decode_load(worker.url());
                let token_usage = snapshot.as_ref().map(|snapshot| snapshot.token_usage);
                let snapshot_age = snapshot
                    .as_ref()
                    .map(|snapshot| snapshot.observed_at.elapsed());
                let token_snapshot_fresh =
                    snapshot_age.is_some_and(|age| age <= self.decode_pushback_snapshot_ttl);
                let token_overloaded = token_snapshot_fresh
                    && self
                        .decode_pushback_max_token_usage
                        .zip(token_usage)
                        .is_some_and(|(limit, usage)| usage >= limit);
                let error = self.decode_pushback_max_token_usage.and_then(|_| {
                    if snapshot.is_none() {
                        Some("decode token usage snapshot is not available yet".to_string())
                    } else if !token_snapshot_fresh {
                        Some(format!(
                            "decode token usage snapshot is stale (age={}ms, ttl={}ms)",
                            snapshot_age.unwrap().as_millis(),
                            self.decode_pushback_snapshot_ttl.as_millis()
                        ))
                    } else {
                        None
                    }
                });

                WorkerPushbackLoad {
                    worker: worker.url().to_string(),
                    inflight_requests,
                    token_usage,
                    snapshot_age_ms: snapshot_age.map(|age| age.as_millis()),
                    overloaded: active_overloaded || token_overloaded,
                    error,
                }
            })
            .collect::<Vec<_>>();

        for report in &reports {
            debug!(
                worker = %report.worker,
                inflight_requests = report.inflight_requests,
                token_usage = ?report.token_usage,
                snapshot_age_ms = ?report.snapshot_age_ms,
                overloaded = report.overloaded,
                error = ?report.error,
                "Decode pushback worker load"
            );
        }

        let overloaded_urls = reports
            .iter()
            .filter(|load| load.overloaded)
            .map(|load| load.worker.clone())
            .collect::<std::collections::HashSet<_>>();

        if overloaded_urls.len() == available_workers.len() {
            return Err(PDSelectionError::Pushback {
                max_active_requests: self.decode_pushback_max_active_requests,
                max_token_usage: self.decode_pushback_max_token_usage,
                worker_loads: reports,
            });
        }

        for report in &reports {
            if let Some(load_error) = &report.error {
                warn!(
                    worker = %report.worker,
                    error = %load_error,
                    "Decode worker load is unavailable; allowing the worker"
                );
            }
        }

        Ok(workers
            .iter()
            .filter(|worker| !overloaded_urls.contains(worker.url()))
            .cloned()
            .collect())
    }

    async fn pick_worker_by_policy_arc(
        workers: &[Arc<dyn Worker>],
        policy: &dyn LoadBalancingPolicy,
        request_text: Option<&str>,
        headers: Option<&HeaderMap>,
        hash_ring: Option<Arc<HashRing>>,
        worker_type: &str,
        excluded_url: Option<&str>,
    ) -> Result<Arc<dyn Worker>, String> {
        if workers.is_empty() {
            return Err(format!(
                "No {} workers available. Please check if {} servers are configured and healthy.",
                worker_type, worker_type
            ));
        }

        let worker_diagnostics = workers
            .iter()
            .map(|w| {
                let cb = w.circuit_breaker().stats();
                format!(
                    "{} healthy={} available={} cb_state={} cb_failures={} cb_successes={} load={}",
                    w.url(),
                    w.is_healthy(),
                    w.is_available(),
                    cb.state,
                    cb.consecutive_failures,
                    cb.consecutive_successes,
                    w.load()
                )
            })
            .collect::<Vec<_>>();

        debug!(
            worker_type,
            policy = policy.name(),
            excluded_url = excluded_url.unwrap_or("none"),
            candidates = ?worker_diagnostics,
            request_text_present = request_text.is_some(),
            "PD worker candidates before availability/exclusion filtering"
        );

        let available_workers: Vec<Arc<dyn Worker>> = workers
            .iter()
            .filter(|w| w.is_available())
            .cloned()
            .collect();

        if available_workers.is_empty() {
            let worker_diagnostics = workers
                .iter()
                .map(|w| {
                    let cb = w.circuit_breaker().stats();
                    format!(
                        "{} healthy={} cb_state={} cb_failures={} cb_successes={}",
                        w.url(),
                        w.is_healthy(),
                        cb.state,
                        cb.consecutive_failures,
                        cb.consecutive_successes
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");

            warn!(
                worker_type,
                candidate_count = workers.len(),
                candidates = %worker_diagnostics,
                "No available workers after health/circuit filtering"
            );

            return Err(format!(
                "No available {} workers (all circuits open or unhealthy)",
                worker_type
            ));
        }

        let selection_workers: Vec<Arc<dyn Worker>> = match excluded_url {
            Some(excluded_url) => {
                let filtered = available_workers
                    .iter()
                    .filter(|w| w.url() != excluded_url)
                    .cloned()
                    .collect::<Vec<_>>();

                if filtered.is_empty() {
                    available_workers
                } else {
                    filtered
                }
            }
            None => available_workers,
        };

        let available_urls = selection_workers
            .iter()
            .map(|w| w.url().to_string())
            .collect::<Vec<_>>();
        debug!(
            worker_type,
            policy = policy.name(),
            excluded_url = excluded_url.unwrap_or("none"),
            selection_count = available_urls.len(),
            selection_workers = ?available_urls,
            "PD workers after availability/exclusion filtering"
        );

        let selected_idx = policy
            .select_worker(
                &selection_workers,
                &SelectWorkerInfo {
                    request_text,
                    tokens: None, // HTTP doesn't have tokens, use gRPC for PrefixHash
                    headers,
                    hash_ring,
                },
            )
            .await
            .ok_or_else(|| {
                format!(
                    "Policy {} failed to select a {} worker",
                    policy.name(),
                    worker_type
                )
            })?;

        Ok(selection_workers[selected_idx].clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn create_streaming_response(
        &self,
        stream: impl futures_util::Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Send + 'static,
        status: StatusCode,
        prefill_logprobs: Option<Value>,
        return_logprob: bool,
        decode_url: Option<String>,
        headers: Option<HeaderMap>,
        prefill: Arc<dyn Worker>,
        decode: Arc<dyn Worker>,
        decode_inflight_guard: Option<DecodeInFlightGuard>,
    ) -> Response {
        use crate::core::AttachedBody;

        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let request_id = Self::request_id_for_logs(headers.as_ref()).to_owned();
        let decode_url_for_logs = decode.url().to_owned();

        tokio::spawn(async move {
            let stream_started_at = Instant::now();
            // The admission slot follows the upstream worker stream, not the downstream
            // response body. On client disconnect, the receiver is dropped and the next
            // send fails; the task then drops both the worker stream and this guard.
            let _decode_inflight_guard = decode_inflight_guard;
            futures_util::pin_mut!(stream);
            while let Some(chunk_result) = stream.next().await {
                match chunk_result {
                    Ok(chunk) => {
                        let is_done = memmem::find(&chunk, b"data: [DONE]").is_some();

                        let result = if return_logprob && prefill_logprobs.is_some() {
                            Self::merge_streaming_logprobs(prefill_logprobs.clone(), &chunk)
                                .unwrap_or(chunk)
                        } else {
                            chunk
                        };

                        if tx.send(Ok(result)).is_err() {
                            info!(
                                request_id = %request_id,
                                decode_url = %decode_url_for_logs,
                                elapsed_ms = stream_started_at.elapsed().as_millis(),
                                "Downstream streaming client disconnected; dropping decode upstream stream"
                            );
                            break;
                        }

                        if is_done {
                            break;
                        }
                    }
                    Err(e) => {
                        if let Some(ref url) = decode_url {
                            error!("Stream error from decode server {}: {}", url, e);
                        }
                        let _ = tx.send(Err(format!("Stream error: {}", e)));
                        break;
                    }
                }
            }
        });

        let stream = UnboundedReceiverStream::new(rx);
        let body = Body::from_stream(stream);

        let guards = vec![
            WorkerLoadGuard::new(prefill, headers.as_ref()),
            WorkerLoadGuard::new(decode, headers.as_ref()),
        ];

        let mut response = Response::new(body);
        *response.status_mut() = status;

        let mut response_headers = headers.unwrap_or_default();
        if status.is_success() {
            response_headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
        }
        *response.headers_mut() = response_headers;

        AttachedBody::wrap_response(response, guards)
    }

    // Helper to process non-streaming decode response with logprob merging
    async fn process_non_streaming_response(
        &self,
        res: reqwest::Response,
        status: StatusCode,
        return_logprob: bool,
        prefill_body: Option<bytes::Bytes>,
    ) -> Response {
        let response = res.bytes().await;
        let decode_body = match response {
            Ok(decode_body) => decode_body,
            Err(e) => {
                error!("Failed to read decode response: {}", e);
                return error::internal_error("read_response_failed", "Failed to read response");
            }
        };

        if !return_logprob {
            return (status, decode_body).into_response();
        }

        let Some(prefill_body) = prefill_body else {
            return (status, decode_body).into_response();
        };

        // Merge logprobs from prefill and decode
        let (Ok(prefill_json), Ok(mut decode_json)) = (
            serde_json::from_slice::<Value>(&prefill_body),
            serde_json::from_slice::<Value>(&decode_body),
        ) else {
            warn!("Failed to parse responses for logprob merging");
            return (status, decode_body).into_response();
        };

        Self::merge_logprobs_in_json(&prefill_json, &mut decode_json);

        // Return merged response
        match serde_json::to_vec(&decode_json) {
            Ok(body) => (status, body).into_response(),
            Err(e) => {
                error!("Failed to serialize merged response: {}", e);
                (status, decode_body).into_response()
            }
        }
    }

    // Helper to process prefill response and extract body if needed for logprobs
    async fn process_prefill_response(
        &self,
        prefill_result: Result<reqwest::Response, reqwest::Error>,
        prefill_url: &str,
        return_logprob: bool,
    ) -> Result<(StatusCode, Option<bytes::Bytes>), Response> {
        // Check prefill result first - it's critical for disaggregated mode
        let prefill_response = match prefill_result {
            Ok(response) => response,
            Err(e) => {
                error!(
                    "Prefill server failed (CRITICAL) prefill_url={} error={}. Decode will timeout without prefill KV cache.",
                    prefill_url,
                    e
                );

                // Return error immediately - don't wait for decode to timeout
                return Err(error::bad_gateway(
                    "prefill_server_error",
                    format!(
                        "Prefill server error: {}. This will cause decode timeout.",
                        e
                    ),
                ));
            }
        };

        let prefill_status = StatusCode::from_u16(prefill_response.status().as_u16())
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

        // Check if prefill succeeded
        if !prefill_status.is_success() {
            // Get error body from prefill
            let error_msg = prefill_response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown prefill error".to_string());

            error!(
                "Prefill server returned error status prefill_url={} status={} body={}",
                prefill_url, prefill_status, error_msg
            );

            // Map prefill_status to appropriate error function
            let error_response = match prefill_status {
                StatusCode::BAD_REQUEST => error::bad_request(
                    "prefill_bad_request",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
                StatusCode::NOT_FOUND => error::not_found(
                    "prefill_not_found",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
                StatusCode::INTERNAL_SERVER_ERROR => error::internal_error(
                    "prefill_internal_error",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
                StatusCode::SERVICE_UNAVAILABLE => error::service_unavailable(
                    "prefill_unavailable",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
                StatusCode::BAD_GATEWAY => error::bad_gateway(
                    "prefill_bad_gateway",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
                _ => error::internal_error(
                    "prefill_error",
                    format!("Prefill server error ({}): {}", prefill_status, error_msg),
                ),
            };
            return Err(error_response);
        }

        // Read prefill body if needed for logprob merging
        let prefill_body = if return_logprob {
            match prefill_response.bytes().await {
                Ok(body) => Some(body),
                Err(e) => {
                    warn!("Failed to read prefill response body for logprobs: {}", e);
                    None
                }
            }
        } else {
            // For non-logprob requests, just consume the response without storing
            debug!("Consuming prefill response body (non-logprob request)");
            match prefill_response.bytes().await {
                Ok(_) => debug!("Prefill response consumed successfully"),
                Err(e) => warn!("Error consuming prefill response: {}", e),
            }
            None
        };

        Ok((prefill_status, prefill_body))
    }

    fn build_post_with_headers(
        &self,
        client: &Client,
        url: &str,
        route: &str,
        json_request: &Value,
        headers: Option<&HeaderMap>,
        connection_close: bool,
    ) -> reqwest::RequestBuilder {
        let mut request = client.post(api_path(url, route)).json(json_request);
        if connection_close {
            request = request.header("Connection", "close");
        }
        if let Some(headers) = headers {
            for (name, value) in headers.iter() {
                if header_utils::should_forward_request_header(name.as_str()) {
                    if let Ok(val) = value.to_str() {
                        request = request.header(name, val);
                    }
                }
            }
        }
        request
    }

    // Helper to merge logprobs from prefill and decode responses
    // Optimized to avoid double cloning by taking ownership of decode array
    fn merge_logprobs_in_json(prefill_json: &Value, decode_json: &mut Value) -> bool {
        if let (Some(prefill_meta), Some(decode_meta)) = (
            prefill_json.get("meta_info"),
            decode_json.get_mut("meta_info"),
        ) {
            if let (Some(prefill_logprobs), Some(decode_logprobs)) = (
                prefill_meta.get("input_token_logprobs"),
                decode_meta.get_mut("input_token_logprobs"),
            ) {
                if let Some(prefill_arr) = prefill_logprobs.as_array() {
                    // Take ownership of decode array to avoid cloning it
                    let decode_arr = std::mem::take(decode_logprobs);
                    if let Value::Array(decode_vec) = decode_arr {
                        // Pre-allocate merged array with exact capacity
                        let mut merged = Vec::with_capacity(prefill_arr.len() + decode_vec.len());
                        merged.extend(prefill_arr.iter().cloned());
                        merged.extend(decode_vec);
                        decode_meta["input_token_logprobs"] = Value::Array(merged);
                        return true;
                    }
                }
            }
        }
        false
    }

    // Simple helper to merge logprobs in streaming responses
    // Optimized to reduce allocations in the merge path
    fn merge_streaming_logprobs(
        prefill_logprobs: Option<Value>,
        decode_chunk: &[u8],
    ) -> Result<bytes::Bytes, ()> {
        // Skip non-data chunks
        let chunk_str = std::str::from_utf8(decode_chunk).map_err(|_| ())?;
        if !chunk_str.starts_with("data: ") || chunk_str.contains("[DONE]") {
            return Err(());
        }

        // Parse JSON from chunk
        let json_str = chunk_str.trim_start_matches("data: ").trim();
        let mut decode_json: Value = serde_json::from_str(json_str).map_err(|_| ())?;

        // Merge prefill logprobs if available
        if let Some(ref p_logprobs) = prefill_logprobs {
            if let Some(meta) = decode_json.get_mut("meta_info") {
                if let Some(d_logprobs) = meta.get_mut("input_token_logprobs") {
                    if let Some(p_arr) = p_logprobs.as_array() {
                        // Take ownership of decode array to avoid cloning it
                        let decode_arr = std::mem::take(d_logprobs);
                        if let Value::Array(d_vec) = decode_arr {
                            // Pre-allocate merged array with exact capacity
                            let mut merged = Vec::with_capacity(p_arr.len() + d_vec.len());
                            merged.extend(p_arr.iter().cloned());
                            merged.extend(d_vec);
                            *d_logprobs = Value::Array(merged);
                        }
                    }
                }
            }
        }

        // Re-serialize
        let merged_str = format!(
            "data: {}\n\n",
            serde_json::to_string(&decode_json).unwrap_or_default()
        );
        Ok(bytes::Bytes::from(merged_str))
    }
}

#[async_trait]
impl RouterTrait for PDRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn health_generate(&self, _req: Request<Body>) -> Response {
        // Note: This endpoint actually causes the model to generate tokens, so we only test one pair

        // Select a random worker pair using the policy
        let (prefill, decode) = match self.select_pd_pair(None, None, None).await {
            Ok(pair) => pair,
            Err(e) => {
                return error::service_unavailable(
                    "no_healthy_worker_pair",
                    format!("No healthy worker pair available: {}", e),
                );
            }
        };

        let prefill_url = format!("{}/health_generate", prefill.management_url());
        let decode_url = format!("{}/health_generate", decode.management_url());
        let (prefill_result, decode_result) = tokio::join!(
            self.client.get(&prefill_url).send(),
            self.client.get(&decode_url).send()
        );

        // Check results
        let mut errors = Vec::new();

        match prefill_result {
            Ok(res) if res.status().is_success() => {
                debug!(
                    "Health generate passed for prefill server: {}",
                    prefill.url()
                );
            }
            Ok(res) => {
                errors.push(format!(
                    "Prefill {} returned status {}",
                    prefill.url(),
                    res.status()
                ));
            }
            Err(e) => {
                errors.push(format!("Prefill {} error: {}", prefill.url(), e));
            }
        }

        match decode_result {
            Ok(res) if res.status().is_success() => {
                debug!("Health generate passed for decode server: {}", decode.url());
            }
            Ok(res) => {
                errors.push(format!(
                    "Decode {} returned status {}",
                    decode.url(),
                    res.status()
                ));
            }
            Err(e) => {
                errors.push(format!("Decode {} error: {}", decode.url(), e));
            }
        }

        if errors.is_empty() {
            (
                StatusCode::OK,
                format!(
                    "Health generate passed on selected pair: prefill={}, decode={}",
                    prefill.url(),
                    decode.url()
                ),
            )
                .into_response()
        } else {
            error::service_unavailable(
                "health_generate_failed",
                format!("Health generate failed: {:?}", errors),
            )
        }
    }

    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        // Get info from the first decode server to match sglang's server info format
        // Note: We use decode workers for server info to match expected format
        self.proxy_to_first_prefill_worker("get_server_info", None)
            .await
    }

    async fn get_models(&self, req: Request<Body>) -> Response {
        // Extract headers first to avoid Send issues
        let headers = header_utils::copy_request_headers(&req);

        // Proxy to first prefill worker
        self.proxy_to_first_prefill_worker("v1/models", Some(headers))
            .await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        // Extract headers first to avoid Send issues
        let headers = header_utils::copy_request_headers(&req);

        // Proxy to first prefill worker
        self.proxy_to_first_prefill_worker("get_model_info", Some(headers))
            .await
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        body: &GenerateRequest,
        model_id: Option<&str>,
    ) -> Response {
        let is_stream = body.stream;
        let return_logprob = body.return_logprob.unwrap_or(false);

        let request_text = if self.policies_need_request_text() {
            body.text.as_deref().map(|s| s.to_string())
        } else {
            None
        };

        let batch_size = Self::get_generate_batch_size(body);

        let context = PDRequestContext {
            route: "/generate",
            batch_size,
            is_stream,
            return_logprob,
            request_text,
            model_id,
            headers: headers.cloned(),
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        let is_stream = body.stream;
        let return_logprob = body.logprobs;

        let request_text = if self.policies_need_request_text() {
            body.messages.first().and_then(|msg| match msg {
                ChatMessage::User { content, .. } => match content {
                    MessageContent::Text(text) => Some(text.clone()),
                    MessageContent::Parts(_) => None,
                },
                ChatMessage::Developer { content, .. } => match content {
                    MessageContent::Text(text) => Some(text.clone()),
                    MessageContent::Parts(_) => None,
                },
                ChatMessage::System { content, .. } => Some(content.to_simple_string()),
                _ => None,
            })
        } else {
            None
        };

        // Calculate batch size
        let batch_size = Self::get_chat_batch_size(body);

        let context = PDRequestContext {
            route: "/v1/chat/completions",
            batch_size,
            is_stream,
            return_logprob,
            request_text,
            model_id,
            headers: headers.cloned(),
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_chat_path(
        &self,
        headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        model_id: Option<&str>,
        route: &str,
    ) -> Response {
        let is_stream = body.stream;
        let return_logprob = body.logprobs;

        let request_text = if self.policies_need_request_text() {
            body.messages.first().and_then(|msg| match msg {
                ChatMessage::User { content, .. } => match content {
                    MessageContent::Text(text) => Some(text.clone()),
                    MessageContent::Parts(_) => None,
                },
                ChatMessage::Developer { content, .. } => match content {
                    MessageContent::Text(text) => Some(text.clone()),
                    MessageContent::Parts(_) => None,
                },
                ChatMessage::System { content, .. } => Some(content.to_simple_string()),
                _ => None,
            })
        } else {
            None
        };

        let batch_size = Self::get_chat_batch_size(body);

        let context = PDRequestContext {
            route,
            batch_size,
            is_stream,
            return_logprob,
            request_text,
            model_id,
            headers: headers.cloned(),
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        body: &CompletionRequest,
        model_id: Option<&str>,
    ) -> Response {
        let is_stream = body.stream;
        let return_logprob = body.logprobs.is_some();

        let request_text = if self.policies_need_request_text() {
            match &body.prompt {
                StringOrArray::String(s) => Some(s.clone()),
                StringOrArray::Array(v) => v.first().map(|s| s.to_string()),
            }
        } else {
            None
        };

        // Calculate batch size
        let batch_size = Self::get_completion_batch_size(body);

        let context = PDRequestContext {
            route: "/v1/completions",
            batch_size,
            is_stream,
            return_logprob,
            request_text,
            model_id,
            headers: headers.cloned(),
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_completion_path(
        &self,
        headers: Option<&HeaderMap>,
        body: &CompletionRequest,
        model_id: Option<&str>,
        route: &str,
    ) -> Response {
        let is_stream = body.stream;
        let return_logprob = body.logprobs.is_some();

        let request_text = if self.policies_need_request_text() {
            match &body.prompt {
                StringOrArray::String(s) => Some(s.clone()),
                StringOrArray::Array(v) => v.first().map(|s| s.to_string()),
            }
        } else {
            None
        };

        let batch_size = Self::get_completion_batch_size(body);

        let context = PDRequestContext {
            route,
            batch_size,
            is_stream,
            return_logprob,
            request_text,
            model_id,
            headers: headers.cloned(),
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_rerank(
        &self,
        headers: Option<&HeaderMap>,
        body: &RerankRequest,
        model_id: Option<&str>,
    ) -> Response {
        // Extract text for cache-aware routing
        let req_text = if self.policies_need_request_text() {
            Some(body.query.clone())
        } else {
            None
        };

        let context = PDRequestContext {
            route: "/v1/rerank",
            batch_size: None,
            is_stream: false,
            return_logprob: false,
            request_text: req_text,
            model_id,
            headers: headers.cloned(),
        };

        self.execute_dual_dispatch(headers, body, context).await
    }

    async fn route_embeddings(
        &self,
        headers: Option<&HeaderMap>,
        body: &EmbeddingRequest,
        model_id: Option<&str>,
    ) -> Response {
        let _ = (headers, body, model_id);
        warn!("PD mode does not support /v1/embeddings; returning bad request");
        error::bad_request(
            "pd_unsupported_embeddings",
            "PD mode does not support /v1/embeddings",
        )
    }

    async fn route_classify(
        &self,
        headers: Option<&HeaderMap>,
        body: &ClassifyRequest,
        model_id: Option<&str>,
    ) -> Response {
        let _ = (headers, body, model_id);
        warn!("PD mode does not support /v1/classify; returning bad request");
        error::bad_request(
            "pd_unsupported_classify",
            "PD mode does not support /v1/classify",
        )
    }

    fn router_type(&self) -> &'static str {
        "pd"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorkerBuilder, DecodeLoadSnapshot, WorkerType};
    use crate::routers::error::HEADER_X_SMG_ERROR_CODE;

    fn create_test_pd_router() -> PDRouter {
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry =
            Arc::new(PolicyRegistry::new(crate::config::PolicyConfig::RoundRobin));

        PDRouter {
            worker_registry,
            policy_registry,
            client: Client::new(),
            retry_config: RetryConfig::default(),
            api_key: Some("test_api_key".to_string()),
            enable_igw: false,
            decode_only_routing: false,
            decode_pushback_max_active_requests: None,
            decode_pushback_max_token_usage: None,
            decode_pushback_snapshot_ttl: Duration::from_secs(3),
        }
    }

    #[tokio::test]
    async fn test_decode_only_http_errors_are_complete_json_for_both_stream_modes() {
        let grok_error = r#"{"code":"invalid-argument","error":"This model does not support `reasoning_effort` value `none`."}"#;
        assert_eq!(grok_error.len(), 98);

        for (status, worker_body, expected_message, expected_code) in [
            (
                StatusCode::BAD_REQUEST,
                grok_error,
                grok_error,
                "decode_bad_request",
            ),
            (
                StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"Invalid argument"}}"#,
                "Invalid argument",
                "decode_bad_request",
            ),
            (
                StatusCode::TOO_MANY_REQUESTS,
                "Too many requests",
                "Too many requests",
                "decode_too_many_requests",
            ),
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let worker_url = format!("http://{}", listener.local_addr().unwrap());
            let app = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(move |axum::Json(body): axum::Json<Value>| async move {
                    assert_eq!(body["bootstrap_host"], "127.0.0.1");
                    assert!(body.get("bootstrap_port").is_none());
                    assert!(body.get("bootstrap_room").is_none());
                    (
                        status,
                        [
                            ("content-type", "application/json"),
                            ("content-length", &worker_body.len().to_string()),
                        ],
                        worker_body,
                    )
                        .into_response()
                }),
            );
            let worker_server =
                tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

            let router = Arc::new(create_test_pd_router());
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let router_url = format!(
                "http://{}/v1/chat/completions",
                listener.local_addr().unwrap()
            );
            let app = axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(move |axum::Json(body): axum::Json<Value>| {
                    let router = router.clone();
                    let worker_url = worker_url.clone();
                    async move {
                        let prefill: Arc<dyn Worker> = Arc::from(create_test_worker(
                            "http://127.0.0.1:1".to_string(),
                            WorkerType::Prefill {
                                bootstrap_port: None,
                            },
                            true,
                        ));
                        let decode: Arc<dyn Worker> =
                            Arc::from(create_test_worker(worker_url, WorkerType::Decode, true));
                        let context = PDRequestContext {
                            route: "/v1/chat/completions",
                            batch_size: None,
                            is_stream: body["stream"].as_bool().unwrap(),
                            return_logprob: false,
                            request_text: None,
                            model_id: None,
                            headers: None,
                        };
                        let body = PDRouter::inject_bootstrap_host_only_into_value(
                            body,
                            prefill.as_ref(),
                            None,
                        )
                        .unwrap();
                        router
                            .execute_decode_only_dispatch_internal(
                                None,
                                body,
                                context,
                                prefill,
                                decode,
                                None,
                                Instant::now(),
                            )
                            .await
                    }
                }),
            );
            let router_server =
                tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

            for stream in [false, true] {
                let response = Client::new()
                    .post(&router_url)
                    .json(&json!({
                        "model": "grok-4.6",
                        "messages": [{"role": "user", "content": "hi"}],
                        "reasoning_effort": "none",
                        "stream": stream,
                    }))
                    .send()
                    .await
                    .unwrap();
                assert_eq!(response.status(), status);
                assert_eq!(response.headers()[CONTENT_TYPE], "application/json");
                assert_eq!(response.headers()[HEADER_X_SMG_ERROR_CODE], expected_code);
                let content_length = response.content_length().unwrap();
                let body = response.bytes().await.unwrap();
                assert_eq!(content_length, body.len() as u64);
                let error: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(error["error"]["message"], expected_message);
                assert_eq!(error["error"]["code"], expected_code);
            }
            router_server.abort();
            worker_server.abort();
        }
    }

    fn create_test_worker(url: String, worker_type: WorkerType, healthy: bool) -> Box<dyn Worker> {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .build();
        worker.set_healthy(healthy);
        Box::new(worker)
    }

    fn cache_decode_load(router: &PDRouter, url: &str, token_usage: f64) {
        router.worker_registry.update_decode_load(
            url,
            DecodeLoadSnapshot {
                token_usage,
                observed_at: Instant::now(),
            },
        );
    }

    fn acquire_decode_inflight(
        router: &PDRouter,
        url: &str,
        count: usize,
    ) -> Vec<DecodeInFlightGuard> {
        (0..count)
            .map(|_| {
                router
                    .worker_registry
                    .try_acquire_decode_inflight(url, None)
                    .unwrap()
            })
            .collect()
    }

    #[tokio::test]
    async fn test_select_healthy_prefill_worker() {
        let router = create_test_pd_router();

        let healthy_worker = create_test_worker(
            "http://healthy".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let unhealthy_worker = create_test_worker(
            "http://unhealthy".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            false,
        );
        let decode_worker =
            create_test_worker("http://decode".to_string(), WorkerType::Decode, true);

        router.worker_registry.register(Arc::from(unhealthy_worker));
        router.worker_registry.register(Arc::from(healthy_worker));
        router.worker_registry.register(Arc::from(decode_worker));

        let result = router.select_pd_pair(None, None, None).await;

        assert!(result.is_ok());
        let (prefill, _decode) = result.unwrap();

        assert_eq!(prefill.url(), "http://healthy");
        assert!(prefill.is_healthy());
    }

    #[tokio::test]
    async fn test_select_pd_pair_excludes_previous_workers_when_alternatives_exist() {
        let router = create_test_pd_router();

        let prefill_1 = create_test_worker(
            "http://prefill-1".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let prefill_2 = create_test_worker(
            "http://prefill-2".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let decode_1 = create_test_worker("http://decode-1".to_string(), WorkerType::Decode, true);
        let decode_2 = create_test_worker("http://decode-2".to_string(), WorkerType::Decode, true);

        router.worker_registry.register(Arc::from(prefill_1));
        router.worker_registry.register(Arc::from(prefill_2));
        router.worker_registry.register(Arc::from(decode_1));
        router.worker_registry.register(Arc::from(decode_2));

        let (first_prefill, first_decode) = router.select_pd_pair(None, None, None).await.unwrap();
        let exclusions = PDRetryExclusions {
            prefill_url: first_prefill.url().to_string(),
            decode_url: first_decode.url().to_string(),
        };

        let (retry_prefill, retry_decode) = router
            .select_pd_pair_excluding(None, None, None, Some(&exclusions))
            .await
            .unwrap();

        assert_ne!(retry_prefill.url(), first_prefill.url());
        assert_ne!(retry_decode.url(), first_decode.url());
    }

    #[tokio::test]
    async fn test_select_pd_pair_exclusion_falls_back_when_no_alternative_exists() {
        let router = create_test_pd_router();

        let prefill = create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let decode = create_test_worker("http://decode".to_string(), WorkerType::Decode, true);

        router.worker_registry.register(Arc::from(prefill));
        router.worker_registry.register(Arc::from(decode));

        let exclusions = PDRetryExclusions {
            prefill_url: "http://prefill".to_string(),
            decode_url: "http://decode".to_string(),
        };

        let (retry_prefill, retry_decode) = router
            .select_pd_pair_excluding(None, None, None, Some(&exclusions))
            .await
            .unwrap();

        assert_eq!(retry_prefill.url(), "http://prefill");
        assert_eq!(retry_decode.url(), "http://decode");
    }

    #[tokio::test]
    async fn test_decode_pushback_excludes_worker_at_limit() {
        let mut router = create_test_pd_router();
        router.decode_only_routing = true;
        router.decode_pushback_max_active_requests = Some(2);

        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://prefill".to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                true,
            )));
        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://decode-full".to_string(),
                WorkerType::Decode,
                true,
            )));
        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://decode-open".to_string(),
                WorkerType::Decode,
                true,
            )));
        let _full_guards = acquire_decode_inflight(&router, "http://decode-full", 2);

        let (_, decode) = router.select_pd_pair(None, None, None).await.unwrap();
        assert_eq!(decode.url(), "http://decode-open");
    }

    #[tokio::test]
    async fn test_decode_pushback_uses_token_usage() {
        let mut router = create_test_pd_router();
        router.decode_only_routing = true;
        router.decode_pushback_max_token_usage = Some(0.95);

        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://prefill".to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                true,
            )));
        for url in ["http://decode-full", "http://decode-open"] {
            router
                .worker_registry
                .register(Arc::from(create_test_worker(
                    url.to_string(),
                    WorkerType::Decode,
                    true,
                )));
        }
        cache_decode_load(&router, "http://decode-full", 0.96);
        cache_decode_load(&router, "http://decode-open", 0.90);

        let (_, decode) = router.select_pd_pair(None, None, None).await.unwrap();
        assert_eq!(decode.url(), "http://decode-open");
    }

    #[tokio::test]
    async fn test_decode_pushback_counts_local_inflight_requests() {
        let mut router = create_test_pd_router();
        router.decode_only_routing = true;
        router.decode_pushback_max_active_requests = Some(2);

        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://prefill".to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                true,
            )));
        for url in ["http://decode-busy", "http://decode-open"] {
            router
                .worker_registry
                .register(Arc::from(create_test_worker(
                    url.to_string(),
                    WorkerType::Decode,
                    true,
                )));
        }

        let _busy_guards = acquire_decode_inflight(&router, "http://decode-busy", 2);

        let (_, decode) = router.select_pd_pair(None, None, None).await.unwrap();
        assert_eq!(decode.url(), "http://decode-open");
    }

    #[tokio::test]
    async fn test_decode_pushback_atomically_reserves_between_polls() {
        let mut router = create_test_pd_router();
        router.decode_only_routing = true;
        router.decode_pushback_max_active_requests = Some(2);

        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://prefill".to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                true,
            )));
        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://decode".to_string(),
                WorkerType::Decode,
                true,
            )));
        let mut selections = Vec::new();
        for _ in 0..2 {
            selections.push(
                router
                    .select_pd_pair_for_request_excluding(None, None, None, None)
                    .await
                    .unwrap(),
            );
        }
        let error = router
            .select_pd_pair_for_request_excluding(None, None, None, None)
            .await
            .unwrap_err();
        assert!(matches!(error, PDSelectionError::Pushback { .. }));
        drop(selections);
        assert_eq!(
            router
                .worker_registry
                .decode_inflight_count("http://decode"),
            0
        );
    }

    #[tokio::test]
    async fn test_decode_inflight_guard_lives_until_stream_body_completes() {
        let router = create_test_pd_router();
        let prefill: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        ));
        let decode: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://decode".to_string(),
            WorkerType::Decode,
            true,
        ));
        let guard = router
            .worker_registry
            .try_acquire_decode_inflight("http://decode", Some(1))
            .unwrap();
        let stream = futures_util::stream::iter(vec![Ok::<_, reqwest::Error>(
            bytes::Bytes::from_static(b"data: done\n\n"),
        )]);
        let response = router.create_streaming_response(
            stream,
            StatusCode::OK,
            None,
            false,
            None,
            None,
            prefill,
            decode,
            Some(guard),
        );

        assert_eq!(
            router
                .worker_registry
                .decode_inflight_count("http://decode"),
            1
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(body, "data: done\n\n");
        assert_eq!(
            router
                .worker_registry
                .decode_inflight_count("http://decode"),
            0
        );
    }

    #[tokio::test]
    async fn test_decode_inflight_guard_survives_client_disconnect_until_upstream_exits() {
        let router = create_test_pd_router();
        let prefill: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        ));
        let decode: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://decode".to_string(),
            WorkerType::Decode,
            true,
        ));
        let guard = router
            .worker_registry
            .try_acquire_decode_inflight("http://decode", Some(1))
            .unwrap();
        let (upstream_tx, upstream_rx) = tokio::sync::mpsc::unbounded_channel();
        let upstream = UnboundedReceiverStream::new(upstream_rx).map(Ok::<_, reqwest::Error>);
        let response = router.create_streaming_response(
            upstream,
            StatusCode::OK,
            None,
            false,
            None,
            None,
            prefill,
            decode,
            Some(guard),
        );

        drop(response);
        assert_eq!(
            router
                .worker_registry
                .decode_inflight_count("http://decode"),
            1
        );

        drop(upstream_tx);
        tokio::time::timeout(Duration::from_secs(1), async {
            while router
                .worker_registry
                .decode_inflight_count("http://decode")
                != 0
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_decode_pushback_fails_open_for_stale_snapshot() {
        let mut router = create_test_pd_router();
        router.decode_only_routing = true;
        router.decode_pushback_max_token_usage = Some(0.95);

        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://prefill".to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                true,
            )));
        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://decode".to_string(),
                WorkerType::Decode,
                true,
            )));
        router.worker_registry.update_decode_load(
            "http://decode",
            DecodeLoadSnapshot {
                token_usage: 1.0,
                observed_at: Instant::now() - Duration::from_secs(4),
            },
        );

        let (_, decode) = router.select_pd_pair(None, None, None).await.unwrap();
        assert_eq!(decode.url(), "http://decode");
    }

    #[tokio::test]
    async fn test_decode_pushback_returns_429_with_worker_loads() {
        let mut router = create_test_pd_router();
        router.decode_only_routing = true;
        router.decode_pushback_max_active_requests = Some(2);

        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://prefill".to_string(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
                true,
            )));
        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://decode-1".to_string(),
                WorkerType::Decode,
                true,
            )));
        router
            .worker_registry
            .register(Arc::from(create_test_worker(
                "http://decode-2".to_string(),
                WorkerType::Decode,
                true,
            )));
        let _first_guards = acquire_decode_inflight(&router, "http://decode-1", 2);
        let _second_guards = acquire_decode_inflight(&router, "http://decode-2", 2);

        let selection_error = router.select_pd_pair(None, None, None).await.unwrap_err();
        let response = PDRouter::handle_server_selection_error(selection_error);
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            response.headers().get(HEADER_X_SMG_ERROR_CODE).unwrap(),
            "pd_decode_pushback"
        );

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(body.contains("configured load limit"));
        assert!(!body.contains("http://decode-1"));
        assert!(!body.contains("http://decode-2"));
    }

    #[tokio::test]
    async fn test_empty_worker_lists() {
        let router = create_test_pd_router();

        let result = router.select_pd_pair(None, None, None).await;

        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("No prefill workers available"));
    }

    #[test]
    fn test_worker_load_metrics() {
        let prefill_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        ));
        let decode_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://decode".to_string(),
            WorkerType::Decode,
            true,
        ));

        let _prefill_guard = WorkerLoadGuard::new(prefill_worker.clone(), None);
        let _decode_guard = WorkerLoadGuard::new(decode_worker.clone(), None);

        assert_eq!(prefill_worker.load(), 1);
        assert_eq!(decode_worker.load(), 1);

        drop(_prefill_guard);
        drop(_decode_guard);

        assert_eq!(prefill_worker.load(), 0);
        assert_eq!(decode_worker.load(), 0);
    }

    #[test]
    fn test_inject_bootstrap_host_only_into_value() {
        let prefill_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: Some(9000),
            },
            true,
        ));

        let request = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}]
        });

        let updated =
            PDRouter::inject_bootstrap_host_only_into_value(request, prefill_worker.as_ref(), None)
                .unwrap();

        assert_eq!(updated["bootstrap_host"], prefill_worker.bootstrap_host());
        assert!(updated.get("bootstrap_port").is_none());
        assert!(updated.get("bootstrap_room").is_none());
    }

    #[test]
    fn test_record_dual_dispatch_outcomes_are_independent() {
        let prefill_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        ));
        let decode_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://decode".to_string(),
            WorkerType::Decode,
            true,
        ));

        PDRouter::record_dual_dispatch_outcomes(&prefill_worker, true, &decode_worker, false);

        assert_eq!(prefill_worker.circuit_breaker().consecutive_failures(), 0);
        assert_eq!(prefill_worker.circuit_breaker().consecutive_successes(), 1);
        assert_eq!(decode_worker.circuit_breaker().consecutive_failures(), 1);
        assert_eq!(decode_worker.circuit_breaker().consecutive_successes(), 0);
    }

    #[test]
    fn test_decode_only_outcome_does_not_penalize_prefill_worker() {
        let prefill_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        ));
        let decode_worker: Arc<dyn Worker> = Arc::from(create_test_worker(
            "http://decode".to_string(),
            WorkerType::Decode,
            true,
        ));

        PDRouter::record_decode_only_outcome(&decode_worker, false);

        assert_eq!(prefill_worker.circuit_breaker().consecutive_failures(), 0);
        assert_eq!(prefill_worker.circuit_breaker().consecutive_successes(), 0);
        assert_eq!(decode_worker.circuit_breaker().consecutive_failures(), 1);
        assert_eq!(decode_worker.circuit_breaker().consecutive_successes(), 0);
    }

    #[test]
    fn test_non_streaming_decode_error_preserves_429_status() {
        let response = PDRouter::create_decode_error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "decode_too_many_requests",
            "rate limited".to_string(),
        );

        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            response
                .headers()
                .get(HEADER_X_SMG_ERROR_CODE)
                .and_then(|value| value.to_str().ok()),
            Some("decode_too_many_requests")
        );
    }

    #[tokio::test]
    async fn test_streaming_load_tracking() {
        use futures_util::StreamExt;
        use tokio::time::{sleep, Duration};

        let router = create_test_pd_router();

        let prefill_worker = create_test_worker(
            "http://prefill".to_string(),
            WorkerType::Prefill {
                bootstrap_port: None,
            },
            true,
        );
        let decode_worker =
            create_test_worker("http://decode".to_string(), WorkerType::Decode, true);

        router.worker_registry.register(Arc::from(prefill_worker));
        router.worker_registry.register(Arc::from(decode_worker));

        let prefill_workers = router.worker_registry.get_prefill_workers();
        let decode_workers = router.worker_registry.get_decode_workers();

        let prefill_ref = prefill_workers[0].clone();
        let decode_ref = decode_workers[0].clone();

        assert_eq!(prefill_ref.load(), 0);
        assert_eq!(decode_ref.load(), 0);

        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let stream = UnboundedReceiverStream::new(rx);

        {
            let response = router.create_streaming_response(
                stream.map(Ok),
                StatusCode::OK,
                None,
                false,
                None,
                None,
                prefill_ref.clone(),
                decode_ref.clone(),
                None,
            );

            // Guards are now attached to response body, so load should be 1
            assert_eq!(prefill_ref.load(), 1);
            assert_eq!(decode_ref.load(), 1);

            tx.send(bytes::Bytes::from("test data")).unwrap();

            sleep(Duration::from_millis(10)).await;

            // Load still 1 while response body exists
            assert_eq!(prefill_ref.load(), 1);
            assert_eq!(decode_ref.load(), 1);

            drop(tx);

            // Response (and its body with guards) dropped here
            drop(response);
        }

        // Guards dropped when response dropped
        assert_eq!(prefill_ref.load(), 0);
        assert_eq!(decode_ref.load(), 0);
    }
}

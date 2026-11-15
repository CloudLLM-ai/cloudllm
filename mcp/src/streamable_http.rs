//! Streamable HTTP transport for standard MCP clients.
//!
//! This module implements the modern MCP transport over a single HTTP endpoint
//! that accepts JSON-RPC requests via `POST`. It returns either a single JSON
//! response (`application/json`) or, in more advanced servers, an SSE stream.
//! This implementation currently uses single-response JSON for compatibility
//! with standard MCP clients such as Codex and Claude Code.

use crate::builder_utils::{static_token_matches, IpFilter};
use crate::events::{McpEvent, McpEventHandler};
use crate::http::{BearerAuthContext, BearerTokenAuthorizer};
use crate::protocol::{ToolError, ToolProtocol};
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::stream::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::error::Error;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::broadcast;
use tokio_stream::StreamExt;

/// Current MCP protocol version supported by the streamable HTTP transport.
pub const CURRENT_MCP_PROTOCOL_VERSION: &str = "2025-11-25";

/// Legacy MCP protocol versions still accepted for compatibility.
pub const SUPPORTED_MCP_PROTOCOL_VERSIONS: &[&str] =
    &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

/// Configuration for a standard streamable HTTP MCP endpoint.
///
/// # Example
///
/// ```rust
/// use mcp::streamable_http::StreamableHttpConfig;
///
/// let config = StreamableHttpConfig::new("mentisdb", "0.1.0");
/// assert_eq!(config.endpoint_path, "/");
/// ```
#[derive(Debug, Clone)]
pub struct StreamableHttpConfig {
    /// MCP endpoint path that accepts `POST`, `GET`, and `DELETE`.
    pub endpoint_path: String,
    /// Protocol version advertised during initialization.
    pub protocol_version: String,
    /// Stable machine-readable server name.
    pub server_name: String,
    /// Optional human-friendly display title.
    pub server_title: Option<String>,
    /// Server version exposed during initialization.
    pub server_version: String,
    /// Optional instructions returned in the initialize result.
    pub instructions: Option<String>,
    /// When true, skip HTTP Origin header validation.
    /// Set this to `true` when deploying on a LAN where non-localhost
    /// origins need to connect (e.g., `http://192.168.1.x`).
    pub skip_origin_validation: bool,
    /// Accepted `Host` header values (see [`RequestGuard`](crate::http::RequestGuard)).
    /// Empty means the default: loopback names on a loopback bind, no check
    /// otherwise.
    pub allowed_hosts: Vec<String>,
    /// How long the `GET` event stream may stay silent before the server
    /// sends an SSE comment line (`: keepalive`), so clients and proxies with
    /// an idle-body timeout do not drop a stream that simply has no events.
    /// The time counts from the last frame sent, so a busy stream gets none.
    /// Spec-compliant SSE parsers ignore comment lines. `None` disables it.
    /// Default [`DEFAULT_SSE_KEEPALIVE`] (15 s).
    pub sse_keepalive: Option<std::time::Duration>,
    /// How often an open `GET` event stream re-runs the access check it
    /// passed when it opened: the IP filter, then the static bearer token
    /// or the [`BearerTokenAuthorizer`]. When the check fails (the token
    /// was revoked or rescoped, enforcement was switched on, the client's
    /// address is no longer allowed), the server reports a
    /// [`McpEvent::RequestRejected`] with reason
    /// [`SSE_ACCESS_REVOKED_REASON`] and ends the stream. Without it a
    /// stream outlives its credentials for as long as the connection does,
    /// which with keepalives is indefinitely.
    ///
    /// Events broadcast between two checks are still delivered, so a
    /// revoked subscriber can see at most one interval of events after
    /// revocation. `None` disables the re-check (the stream is authorized
    /// once, at open). Default [`DEFAULT_SSE_REAUTHORIZE`] (15 s).
    pub sse_reauthorize: Option<std::time::Duration>,
}

/// Default for [`StreamableHttpConfig::sse_keepalive`]: well under the 30-60 s
/// idle timeouts common in HTTP clients and reverse proxies.
pub const DEFAULT_SSE_KEEPALIVE: std::time::Duration = std::time::Duration::from_secs(15);

/// The SSE comment line sent on an idle `GET` stream.
pub const SSE_KEEPALIVE_FRAME: &str = ": keepalive\n\n";

/// Default for [`StreamableHttpConfig::sse_reauthorize`]: a revoked token
/// loses its event stream within 15 s. Each check is one authorizer call per
/// open stream, so the cost is negligible next to the keepalive traffic.
pub const DEFAULT_SSE_REAUTHORIZE: std::time::Duration = std::time::Duration::from_secs(15);

/// [`McpEvent::RequestRejected`] reason reported when an open `GET` event
/// stream fails its periodic access re-check and is closed.
pub const SSE_ACCESS_REVOKED_REASON: &str = "Event stream closed: access revoked";

impl StreamableHttpConfig {
    /// Build a streamable HTTP config with sane defaults.
    pub fn new(server_name: impl Into<String>, server_version: impl Into<String>) -> Self {
        Self {
            endpoint_path: "/".to_string(),
            protocol_version: CURRENT_MCP_PROTOCOL_VERSION.to_string(),
            server_name: server_name.into(),
            server_title: None,
            server_version: server_version.into(),
            instructions: None,
            skip_origin_validation: false,
            allowed_hosts: Vec::new(),
            sse_keepalive: Some(DEFAULT_SSE_KEEPALIVE),
            sse_reauthorize: Some(DEFAULT_SSE_REAUTHORIZE),
        }
    }

    /// Set how often an open `GET` event stream re-checks its access (see
    /// [`sse_reauthorize`](Self::sse_reauthorize)); `None` authorizes the
    /// stream only when it opens. A zero duration is treated as `None`.
    ///
    /// ```
    /// use std::time::Duration;
    /// use mcp::streamable_http::{StreamableHttpConfig, DEFAULT_SSE_REAUTHORIZE};
    ///
    /// let config = StreamableHttpConfig::new("mentisdb", "0.1.0");
    /// assert_eq!(config.sse_reauthorize, Some(DEFAULT_SSE_REAUTHORIZE));
    /// let every_5s = config.clone().with_sse_reauthorize(Some(Duration::from_secs(5)));
    /// assert_eq!(every_5s.sse_reauthorize, Some(Duration::from_secs(5)));
    /// let once = config.with_sse_reauthorize(Some(Duration::ZERO));
    /// assert_eq!(once.sse_reauthorize, None);
    /// ```
    pub fn with_sse_reauthorize(mut self, every: Option<std::time::Duration>) -> Self {
        self.sse_reauthorize = every.filter(|d| !d.is_zero());
        self
    }

    /// Set how long the `GET` event stream may stay idle before a keepalive
    /// comment is sent (see [`sse_keepalive`](Self::sse_keepalive)); `None`
    /// turns keepalives off. A zero duration is treated as `None`.
    ///
    /// ```
    /// use std::time::Duration;
    /// use mcp::streamable_http::StreamableHttpConfig;
    ///
    /// let config = StreamableHttpConfig::new("mentisdb", "0.1.0")
    ///     .with_sse_keepalive(Some(Duration::from_secs(20)));
    /// assert_eq!(config.sse_keepalive, Some(Duration::from_secs(20)));
    /// let off = StreamableHttpConfig::new("mentisdb", "0.1.0").with_sse_keepalive(None);
    /// assert_eq!(off.sse_keepalive, None);
    /// ```
    pub fn with_sse_keepalive(mut self, idle: Option<std::time::Duration>) -> Self {
        self.sse_keepalive = idle.filter(|d| !d.is_zero());
        self
    }

    /// Override the endpoint path.
    pub fn with_endpoint_path(mut self, endpoint_path: impl Into<String>) -> Self {
        self.endpoint_path = endpoint_path.into();
        self
    }

    /// Override the reported protocol version.
    pub fn with_protocol_version(mut self, protocol_version: impl Into<String>) -> Self {
        self.protocol_version = protocol_version.into();
        self
    }

    /// Set a human-friendly server title.
    pub fn with_server_title(mut self, server_title: impl Into<String>) -> Self {
        self.server_title = Some(server_title.into());
        self
    }

    /// Set optional instructions returned during initialization.
    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    /// Restrict the accepted `Host` header to these names (DNS-rebinding
    /// defence); port ignored. Required when serving a loopback bind through a
    /// reverse proxy that forwards the public host name.
    pub fn with_allowed_hosts<I, S>(mut self, hosts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_hosts = hosts.into_iter().map(Into::into).collect();
        self
    }

    /// Skip HTTP Origin header validation for LAN deployments.
    pub fn with_skip_origin_validation(mut self, skip: bool) -> Self {
        self.skip_origin_validation = skip;
        self
    }
}

/// An SSE message following the text/event-stream format.
#[derive(Debug, Clone, Serialize)]
pub struct SseMessage {
    /// Optional event type (defaults to "message" for MCP).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
    /// Optional unique message ID for replay/resume.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// The JSON-RPC payload or notification.
    pub data: Value,
}

impl SseMessage {
    /// Create a simple data-only SSE message (no event type or ID).
    pub fn data(data: Value) -> Self {
        Self {
            event: None,
            id: None,
            data,
        }
    }

    /// Create a typed SSE message with an event name.
    pub fn with_event(event: impl Into<String>, data: Value) -> Self {
        Self {
            event: Some(event.into()),
            id: None,
            data,
        }
    }

    /// Format as a proper text/event-stream line sequence.
    pub fn format(&self) -> String {
        let mut out = String::new();
        // `event` and `id` are single-line fields; a CR or LF would end the
        // field and let the value smuggle in extra fields or whole events.
        if let Some(ref event) = self.event {
            out.push_str(&format!("event: {}\n", strip_line_breaks(event)));
        }
        if let Some(ref id) = self.id {
            out.push_str(&format!("id: {}\n", strip_line_breaks(id)));
        }
        out.push_str(&format!(
            "data: {}\n\n",
            serde_json::to_string(&self.data).unwrap_or_default()
        ));
        out
    }
}

/// How much of a tool call an [`SseBroadcaster`] puts on the event stream.
///
/// Every subscriber sees every event, regardless of which caller (or which
/// scoped token) produced it, so raw tool arguments, tool results and error
/// text must not be broadcast unless the operator explicitly accepts that
/// every authorized subscriber may read them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SsePayloadMode {
    /// Metadata only: method / tool name, status, timing, client address and
    /// error code. Tool arguments, tool results and error messages are
    /// omitted. This is the default.
    #[default]
    Minimal,
    /// Include tool arguments, results and error messages in events. Opt in
    /// only when every subscriber is trusted with every caller's data.
    Full,
}

/// Remove CR and LF so a value cannot break out of its SSE field line.
fn strip_line_breaks(value: &str) -> String {
    value
        .chars()
        .filter(|c| !matches!(c, '\r' | '\n'))
        .collect()
}

/// Broadcast channel wrapping McpEvent for SSE streaming.
#[derive(Clone)]
pub struct SseBroadcaster {
    sender: broadcast::Sender<SseMessage>,
    payload_mode: SsePayloadMode,
}

impl SseBroadcaster {
    /// Create a new broadcaster with the given buffer size.
    ///
    /// Events carry metadata only ([`SsePayloadMode::Minimal`]); see
    /// [`with_payload_mode`](Self::with_payload_mode).
    pub fn new(buffer_size: usize) -> Self {
        let (sender, _) = broadcast::channel(buffer_size);
        Self {
            sender,
            payload_mode: SsePayloadMode::Minimal,
        }
    }

    /// Choose how much tool-call data is broadcast. Defaults to
    /// [`SsePayloadMode::Minimal`].
    pub fn with_payload_mode(mut self, mode: SsePayloadMode) -> Self {
        self.payload_mode = mode;
        self
    }

    /// The configured payload mode.
    pub fn payload_mode(&self) -> SsePayloadMode {
        self.payload_mode
    }

    /// Subscribe to the event stream.
    pub fn subscribe(&self) -> broadcast::Receiver<SseMessage> {
        self.sender.subscribe()
    }

    /// Send an event to all subscribers.
    pub fn send(&self, message: SseMessage) {
        let _ = self.sender.send(message);
    }

    /// Convert an McpEvent into an SseMessage and broadcast it.
    pub fn broadcast_mcp_event(&self, event: &McpEvent) {
        let data = match event {
            McpEvent::ServerStarted { addr } => json!({
                "event": "server_started",
                "addr": addr
            }),
            McpEvent::ToolListRequested { client_addr } => json!({
                "event": "tool_list_requested",
                "client_addr": client_addr
            }),
            McpEvent::ToolListReturned {
                client_addr,
                tool_count,
            } => json!({
                "event": "tool_list_returned",
                "client_addr": client_addr,
                "tool_count": tool_count
            }),
            McpEvent::ToolCallReceived {
                client_addr,
                tool_name,
                parameters,
            } => json!({
                "event": "tool_call_received",
                "client_addr": client_addr,
                "tool_name": tool_name,
                "parameters": parameters
            }),
            McpEvent::ToolCallCompleted {
                client_addr,
                tool_name,
                success,
                error,
                duration_ms,
            } => json!({
                "event": "tool_call_completed",
                "client_addr": client_addr,
                "tool_name": tool_name,
                "success": success,
                "error": error,
                "duration_ms": duration_ms
            }),
            McpEvent::ToolError {
                source,
                tool_name,
                error,
                duration_ms,
            } => json!({
                "event": "tool_error",
                "source": source,
                "tool_name": tool_name,
                "error": error,
                "duration_ms": duration_ms
            }),
            McpEvent::RequestRejected {
                client_addr,
                reason,
            } => json!({
                "event": "request_rejected",
                "client_addr": client_addr,
                "reason": reason
            }),
            McpEvent::ConnectionInitialized {
                endpoint,
                tool_count,
            } => json!({
                "event": "connection_initialized",
                "endpoint": endpoint,
                "tool_count": tool_count
            }),
            McpEvent::ConnectionClosed { endpoint } => json!({
                "event": "connection_closed",
                "endpoint": endpoint
            }),
            McpEvent::ToolsDiscovered {
                endpoint,
                tool_count,
                tool_names,
            } => json!({
                "event": "tools_discovered",
                "endpoint": endpoint,
                "tool_count": tool_count,
                "tool_names": tool_names
            }),
            McpEvent::CacheHit {
                endpoint,
                tool_count,
            } => json!({
                "event": "cache_hit",
                "endpoint": endpoint,
                "tool_count": tool_count
            }),
            McpEvent::CacheExpired { endpoint } => json!({
                "event": "cache_expired",
                "endpoint": endpoint
            }),
            McpEvent::RemoteToolCallStarted {
                endpoint,
                tool_name,
                parameters,
            } => json!({
                "event": "remote_tool_call_started",
                "endpoint": endpoint,
                "tool_name": tool_name,
                "parameters": parameters
            }),
            McpEvent::RemoteToolCallCompleted {
                endpoint,
                tool_name,
                success,
                error,
                duration_ms,
            } => json!({
                "event": "remote_tool_call_completed",
                "endpoint": endpoint,
                "tool_name": tool_name,
                "success": success,
                "error": error,
                "duration_ms": duration_ms
            }),
        };
        let data = self.minimize(data);
        self.send(SseMessage::with_event("mcp_event", data));
    }

    /// Strip tool arguments and free-form error text unless `Full` mode.
    fn minimize(&self, mut data: Value) -> Value {
        if self.payload_mode == SsePayloadMode::Minimal {
            if let Some(object) = data.as_object_mut() {
                object.remove("parameters");
                object.remove("error");
            }
        }
        data
    }

    /// Broadcast the outcome of a successful JSON-RPC request.
    fn broadcast_jsonrpc_result(&self, method: &str, result: &Value, addr: &SocketAddr) {
        let event_name = match method {
            "initialize" => "initialized",
            "ping" => "ping",
            "tools/list" => "tools_listed",
            "tools/call" => "tool_called",
            "resources/list" => "resources_listed",
            "resources/read" => "resource_read",
            _ => method,
        };
        let mut data = json!({
            "method": method,
            "client_addr": addr.to_string(),
        });
        if self.payload_mode == SsePayloadMode::Full {
            data["result"] = result.clone();
        }
        self.send(SseMessage::with_event(event_name, data));
    }

    /// Broadcast the outcome of a failed JSON-RPC request.
    fn broadcast_jsonrpc_error(&self, method: &str, code: i32, message: &str, addr: &SocketAddr) {
        let mut error = json!({ "code": code });
        if self.payload_mode == SsePayloadMode::Full {
            error["message"] = json!(message);
        }
        self.send(SseMessage::with_event(
            "error",
            json!({
                "method": method,
                "error": error,
                "client_addr": addr.to_string(),
            }),
        ));
    }
}

/// An event handler that bridges to an SseBroadcaster.
#[derive(Clone)]
pub struct SseEventHandler {
    broadcaster: SseBroadcaster,
}

impl SseEventHandler {
    /// Create a new SSE event handler with a broadcaster of the given size.
    ///
    /// Events carry metadata only; use
    /// [`with_payload_mode`](Self::with_payload_mode) to broadcast arguments
    /// and results as well.
    pub fn new(buffer_size: usize) -> (Self, SseBroadcaster) {
        Self::with_payload_mode(buffer_size, SsePayloadMode::Minimal)
    }

    /// Like [`new`](Self::new) with an explicit [`SsePayloadMode`].
    pub fn with_payload_mode(buffer_size: usize, mode: SsePayloadMode) -> (Self, SseBroadcaster) {
        let broadcaster = SseBroadcaster::new(buffer_size).with_payload_mode(mode);
        (
            Self {
                broadcaster: broadcaster.clone(),
            },
            broadcaster,
        )
    }
}

#[async_trait::async_trait]
impl McpEventHandler for SseEventHandler {
    async fn on_mcp_event(&self, event: &McpEvent) {
        self.broadcaster.broadcast_mcp_event(event);
    }
}

#[derive(Clone)]
struct StreamableHttpState {
    protocol: Arc<dyn ToolProtocol>,
    http_config: StreamableHttpRuntimeConfig,
    transport: StreamableHttpConfig,
    sse_broadcaster: Option<SseBroadcaster>,
}

#[derive(Clone)]
struct StreamableHttpRuntimeConfig {
    bearer_token: Option<String>,
    bearer_authorizer: Option<Arc<dyn BearerTokenAuthorizer>>,
    ip_filter: IpFilter,
    guard: crate::http::RequestGuard,
    bind_addr: SocketAddr,
    event_handler: Option<Arc<dyn McpEventHandler>>,
}

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    jsonrpc: String,
    id: Option<Value>,
    method: Option<String>,
    #[serde(default)]
    params: Option<Value>,
}

#[derive(Debug, Serialize)]
struct JsonRpcErrorObject {
    code: i32,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcErrorObject>,
}

/// Build a standard streamable HTTP MCP router.
///
/// The router serves a single MCP endpoint that accepts:
/// - `POST` for JSON-RPC requests and notifications
/// - `GET` returning an SSE stream when a broadcaster is configured, otherwise `405`
/// - `DELETE` returning `405 Method Not Allowed` because sessions are stateless
///
/// # Example
///
/// ```rust,no_run
/// use std::sync::Arc;
/// use mcp::http::HttpServerConfig;
/// use mcp::streamable_http::{streamable_http_router, StreamableHttpConfig};
/// use mcp::{IpFilter, ToolMetadata, ToolProtocol, ToolResult};
///
/// struct Demo;
///
/// #[async_trait::async_trait]
/// impl ToolProtocol for Demo {
///     async fn execute(
///         &self,
///         _tool_name: &str,
///         _parameters: serde_json::Value,
///     ) -> Result<ToolResult, Box<dyn std::error::Error + Send + Sync>> {
///         Ok(ToolResult::success(serde_json::json!({"ok": true})))
///     }
///
///     async fn list_tools(
///         &self,
///     ) -> Result<Vec<ToolMetadata>, Box<dyn std::error::Error + Send + Sync>> {
///         Ok(vec![ToolMetadata::new("demo", "Demo tool")])
///     }
///
///     async fn get_tool_metadata(
///         &self,
///         _tool_name: &str,
///     ) -> Result<ToolMetadata, Box<dyn std::error::Error + Send + Sync>> {
///         Ok(ToolMetadata::new("demo", "Demo tool"))
///     }
///
///     fn protocol_name(&self) -> &str {
///         "demo"
///     }
/// }
///
/// let router = streamable_http_router(
///     &HttpServerConfig {
///         addr: std::net::SocketAddr::from(([127, 0, 0, 1], 9471)),
///         bearer_token: None,
///         bearer_authorizer: None,
///         ip_filter: IpFilter::new(),
///         event_handler: None,
///     },
///     &StreamableHttpConfig::new("demo", "0.1.0"),
///     Arc::new(Demo),
/// );
/// let _ = router;
/// ```
pub fn streamable_http_router(
    http_config: &crate::http::HttpServerConfig,
    transport: &StreamableHttpConfig,
    protocol: Arc<dyn ToolProtocol>,
) -> Router {
    streamable_http_router_with_sse(http_config, transport, protocol, None)
}

/// Build a streamable HTTP MCP router with optional SSE support.
///
/// When `sse_broadcaster` is `Some`, the `GET` endpoint returns a
/// `text/event-stream` response that emits server-side events as they occur.
///
/// # Example
///
/// ```rust,no_run
/// use std::sync::Arc;
/// use mcp::http::HttpServerConfig;
/// use mcp::streamable_http::{streamable_http_router_with_sse, SseBroadcaster, StreamableHttpConfig};
/// use mcp::{IpFilter, ToolMetadata, ToolProtocol, ToolResult};
///
/// struct Demo;
///
/// #[async_trait::async_trait]
/// impl ToolProtocol for Demo {
///     async fn execute(
///         &self,
///         _tool_name: &str,
///         _parameters: serde_json::Value,
///     ) -> Result<ToolResult, Box<dyn std::error::Error + Send + Sync>> {
///         Ok(ToolResult::success(serde_json::json!({"ok": true})))
///     }
///
///     async fn list_tools(
///         &self,
///     ) -> Result<Vec<ToolMetadata>, Box<dyn std::error::Error + Send + Sync>> {
///         Ok(vec![ToolMetadata::new("demo", "Demo tool")])
///     }
///
///     async fn get_tool_metadata(
///         &self,
///         _tool_name: &str,
///     ) -> Result<ToolMetadata, Box<dyn std::error::Error + Send + Sync>> {
///         Ok(ToolMetadata::new("demo", "Demo tool"))
///     }
///
///     fn protocol_name(&self) -> &str {
///         "demo"
///     }
/// }
///
/// let broadcaster = SseBroadcaster::new(256);
/// let router = streamable_http_router_with_sse(
///     &HttpServerConfig {
///         addr: std::net::SocketAddr::from(([127, 0, 0, 1], 9471)),
///         bearer_token: None,
///         bearer_authorizer: None,
///         ip_filter: IpFilter::new(),
///         event_handler: None,
///     },
///     &StreamableHttpConfig::new("demo", "0.1.0"),
///     Arc::new(Demo),
///     Some(broadcaster),
/// );
/// let _ = router;
/// ```
pub fn streamable_http_router_with_sse(
    http_config: &crate::http::HttpServerConfig,
    transport: &StreamableHttpConfig,
    protocol: Arc<dyn ToolProtocol>,
    sse_broadcaster: Option<SseBroadcaster>,
) -> Router {
    let state = Arc::new(StreamableHttpState {
        protocol,
        http_config: StreamableHttpRuntimeConfig {
            bearer_token: http_config.bearer_token.clone(),
            bearer_authorizer: http_config.bearer_authorizer.clone(),
            ip_filter: http_config.ip_filter.clone(),
            guard: crate::http::RequestGuard::new()
                .with_allowed_hosts(&transport.allowed_hosts)
                .with_skip_origin_validation(transport.skip_origin_validation),
            bind_addr: http_config.addr,
            event_handler: http_config.event_handler.clone(),
        },
        transport: transport.clone(),
        sse_broadcaster,
    });

    Router::new()
        .route(
            transport.endpoint_path.as_str(),
            post(streamable_http_post_handler)
                .get(streamable_http_get_handler)
                .delete(streamable_http_delete_handler),
        )
        .route(
            "/{*rest}",
            get(method_not_allowed_handler)
                .post(method_not_allowed_handler)
                .delete(method_not_allowed_handler),
        )
        .with_state(state)
}

async fn streamable_http_post_handler(
    State(state): State<Arc<StreamableHttpState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(message): Json<JsonRpcRequest>,
) -> Response {
    if let Some(rejection) = check_access(
        &state,
        &headers,
        addr,
        message.method.clone().unwrap_or_default(),
        message.params.clone(),
    )
    .await
    {
        return rejection;
    }

    if let Some(protocol_version) = headers
        .get("MCP-Protocol-Version")
        .and_then(|v| v.to_str().ok())
    {
        if !SUPPORTED_MCP_PROTOCOL_VERSIONS.contains(&protocol_version) {
            return json_error_response(
                StatusCode::BAD_REQUEST,
                message.id.clone(),
                -32602,
                format!("Unsupported MCP protocol version: {}", protocol_version),
                None,
            );
        }
    }

    if message.jsonrpc != "2.0" {
        return json_error_response(
            StatusCode::BAD_REQUEST,
            message.id.clone(),
            -32600,
            "Invalid JSON-RPC version".to_string(),
            None,
        );
    }

    if message.method.is_none() {
        return StatusCode::ACCEPTED.into_response();
    }

    let method = message.method.as_deref().unwrap_or_default();

    if message.id.is_none() {
        if method == "notifications/initialized" {
            return StatusCode::ACCEPTED.into_response();
        }
        return StatusCode::ACCEPTED.into_response();
    }

    let id = message.id.clone().unwrap_or(Value::Null);
    let params = message.params.unwrap_or(Value::Object(Default::default()));

    match handle_jsonrpc_request(&state, method, params).await {
        Ok(result) => {
            if let Some(ref broadcaster) = state.sse_broadcaster {
                broadcaster.broadcast_jsonrpc_result(method, &result, &addr);
            }
            json_success_response(id, result)
        }
        Err((status, code, error_message, data)) => {
            if let Some(ref broadcaster) = state.sse_broadcaster {
                broadcaster.broadcast_jsonrpc_error(method, code, &error_message, &addr);
            }
            json_error_response(status, Some(id), code, error_message, data)
        }
    }
}

/// Authenticate (IP filter + bearer) and validate the Origin of a request.
///
/// Every route that can reveal data or run a tool goes through this single
/// function so the POST and GET paths cannot drift apart again. Returns
/// `Some(response)` to reject the request, `None` to let it proceed.
async fn check_access(
    state: &StreamableHttpState,
    headers: &HeaderMap,
    client_addr: SocketAddr,
    action: String,
    payload: Option<Value>,
) -> Option<Response> {
    let cfg = &state.http_config;

    if !cfg.guard.host_allowed(cfg.bind_addr, headers) {
        reject_event(cfg, client_addr, "Host not allowed").await;
        return Some(json_error_response(
            StatusCode::FORBIDDEN,
            None,
            -32002,
            "Forbidden host".to_string(),
            None,
        ));
    }

    if !authorize(
        cfg,
        headers,
        BearerAuthContext {
            client_addr,
            route: state.transport.endpoint_path.clone(),
            action,
            payload,
        },
    ) {
        reject_event(cfg, client_addr, "Unauthorized").await;
        return Some(json_error_response(
            StatusCode::UNAUTHORIZED,
            None,
            -32001,
            crate::http::BEARER_TOKEN_REQUIRED_MESSAGE.to_string(),
            Some(json!({
                "error_description": crate::http::BEARER_TOKEN_REQUIRED_MESSAGE,
                "hint": "Send `Authorization: Bearer <token>` with a token issued by the server operator.",
            })),
        ));
    }

    if !cfg.guard.origin_allowed(headers) {
        reject_event(cfg, client_addr, "Origin not allowed").await;
        return Some(json_error_response(
            StatusCode::FORBIDDEN,
            None,
            -32002,
            "Forbidden origin".to_string(),
            None,
        ));
    }

    None
}

/// Report a rejected request to the event handler (never includes the token).
async fn reject_event(cfg: &StreamableHttpRuntimeConfig, client_addr: SocketAddr, reason: &str) {
    if let Some(handler) = &cfg.event_handler {
        handler
            .on_mcp_event(&McpEvent::RequestRejected {
                client_addr: client_addr.ip().to_string(),
                reason: reason.to_string(),
            })
            .await;
    }
}

/// `BearerAuthContext::action` reported to authorizers for the SSE `GET`.
pub const SSE_SUBSCRIBE_ACTION: &str = "events/subscribe";

async fn streamable_http_get_handler(
    State(state): State<Arc<StreamableHttpState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> Response {
    if let Some(rejection) = check_access(
        &state,
        &headers,
        addr,
        SSE_SUBSCRIBE_ACTION.to_string(),
        None,
    )
    .await
    {
        return rejection;
    }

    let Some(broadcaster) = state.sse_broadcaster.clone() else {
        return (
            StatusCode::METHOD_NOT_ALLOWED,
            [("content-type", "application/json")],
            Json(json!({"error": "SSE stream is not enabled on this endpoint"})),
        )
            .into_response();
    };

    // The re-check runs the same IP + bearer test as `check_access`, with the
    // headers the stream opened with. Host and Origin cannot change on an open
    // connection, so they are not re-checked.
    let recheck = state.transport.sse_reauthorize.map(|every| {
        let state = Arc::clone(&state);
        let still_allowed: SseAccessCheck = Arc::new(move || {
            let state = Arc::clone(&state);
            let headers = headers.clone();
            Box::pin(async move {
                let cfg = &state.http_config;
                let allowed = authorize(
                    cfg,
                    &headers,
                    BearerAuthContext {
                        client_addr: addr,
                        route: state.transport.endpoint_path.clone(),
                        action: SSE_SUBSCRIBE_ACTION.to_string(),
                        payload: None,
                    },
                );
                if !allowed {
                    reject_event(cfg, addr, SSE_ACCESS_REVOKED_REASON).await;
                }
                allowed
            })
        });
        SseRecheck {
            every,
            still_allowed,
        }
    });
    let stream = sse_event_stream(broadcaster, state.transport.sse_keepalive, recheck);

    (
        StatusCode::OK,
        [
            ("content-type", "text/event-stream"),
            ("cache-control", "no-cache"),
            ("connection", "keep-alive"),
            ("MCP-Protocol-Version", CURRENT_MCP_PROTOCOL_VERSION),
        ],
        axum::body::Body::from_stream(stream),
    )
        .into_response()
}

/// Async access test an open event stream re-runs (see [`SseRecheck`]):
/// resolves to `false` when the subscriber has lost access.
pub(crate) type SseAccessCheck =
    Arc<dyn Fn() -> Pin<Box<dyn std::future::Future<Output = bool> + Send>> + Send + Sync>;

/// Periodic access re-check for an open event stream
/// ([`StreamableHttpConfig::sse_reauthorize`]).
pub(crate) struct SseRecheck {
    /// Time between checks; the first runs `every` after the stream opens.
    pub every: std::time::Duration,
    /// The check itself; the stream ends as soon as it resolves to `false`.
    pub still_allowed: SseAccessCheck,
}

/// The `GET` event stream: each broadcast event as an SSE frame, a `warning`
/// event when this subscriber lagged and missed some, and, when `keepalive`
/// is set, an SSE comment line ([`SSE_KEEPALIVE_FRAME`]) whenever nothing has
/// been sent for that long. Without the keepalive an idle stream sends no
/// bytes at all, and clients or proxies with an idle-body timeout drop it and
/// reconnect over and over (issue #57).
///
/// The idle timer restarts after every frame, so a stream that is busy never
/// carries a keepalive, and the first one on an idle stream comes `keepalive`
/// after the last event (or after the stream opened).
///
/// When `recheck` is set, the stream re-runs its access check every
/// `recheck.every` and ends, without a final frame, the first time the check
/// fails. A due check wins over a pending event, so nothing is delivered
/// after a failed check. Checks do not count as frames: they never restart
/// the keepalive timer.
pub(crate) fn sse_event_stream(
    broadcaster: SseBroadcaster,
    keepalive: Option<std::time::Duration>,
    recheck: Option<SseRecheck>,
) -> Pin<Box<dyn Stream<Item = Result<String, std::convert::Infallible>> + Send>> {
    use tokio::time::{sleep_until, Instant};

    fn frame(
        msg: Result<SseMessage, tokio_stream::wrappers::errors::BroadcastStreamRecvError>,
    ) -> String {
        match msg {
            Ok(sse_msg) => sse_msg.format(),
            Err(tokio_stream::wrappers::errors::BroadcastStreamRecvError::Lagged(missed)) => {
                format!(
                    "event: warning\ndata: {}\n\n",
                    json!({"message": "SSE subscriber lagged; events were dropped", "missed": missed})
                )
            }
        }
    }

    /// Loop state carried between frames by `unfold`.
    struct Live {
        events: tokio_stream::wrappers::BroadcastStream<SseMessage>,
        idle: Option<std::time::Duration>,
        /// When the next keepalive is due; moved forward after every frame.
        idle_deadline: Instant,
        recheck: Option<SseRecheck>,
        /// When the next access check is due.
        check_deadline: Instant,
    }

    let events = tokio_stream::wrappers::BroadcastStream::new(broadcaster.subscribe());
    let idle = keepalive.filter(|d| !d.is_zero());
    let recheck = recheck.filter(|r| !r.every.is_zero());
    if idle.is_none() && recheck.is_none() {
        return Box::pin(events.map(|msg| Ok(frame(msg))));
    }

    let now = Instant::now();
    let live = Live {
        events,
        idle,
        idle_deadline: now + idle.unwrap_or_default(),
        check_deadline: now + recheck.as_ref().map(|r| r.every).unwrap_or_default(),
        recheck,
    };
    // Fused, so polling again after a revocation ended it yields `None`
    // instead of panicking inside `unfold`.
    Box::pin(futures::StreamExt::fuse(futures::stream::unfold(
        live,
        |mut live| async move {
            loop {
                let text = tokio::select! {
                    biased;
                    () = sleep_until(live.check_deadline), if live.recheck.is_some() => {
                        let recheck = live.recheck.as_ref()?;
                        if !(recheck.still_allowed)().await {
                            return None;
                        }
                        live.check_deadline = Instant::now() + recheck.every;
                        continue;
                    }
                    // `None` only when the broadcaster is gone: end the stream.
                    msg = live.events.next() => frame(msg?),
                    () = sleep_until(live.idle_deadline), if live.idle.is_some() => {
                        SSE_KEEPALIVE_FRAME.to_string()
                    }
                };
                if let Some(idle) = live.idle {
                    live.idle_deadline = Instant::now() + idle;
                }
                return Some((Ok(text), live));
            }
        },
    )))
}

async fn streamable_http_delete_handler(
    ConnectInfo(_addr): ConnectInfo<SocketAddr>,
    _headers: HeaderMap,
) -> Response {
    (
        StatusCode::METHOD_NOT_ALLOWED,
        [("content-type", "application/json")],
        Json(json!({"error": "Session termination is not implemented on this endpoint"})),
    )
        .into_response()
}

async fn method_not_allowed_handler(Path(_rest): Path<String>) -> Response {
    (
        StatusCode::METHOD_NOT_ALLOWED,
        [("content-type", "application/json")],
        Json(json!({"error": "Method not allowed"})),
    )
        .into_response()
}

async fn handle_jsonrpc_request(
    state: &StreamableHttpState,
    method: &str,
    params: Value,
) -> Result<Value, (StatusCode, i32, String, Option<Value>)> {
    match method {
        "initialize" => Ok(json!({
            "protocolVersion": negotiate_protocol_version(&state.transport.protocol_version),
            "capabilities": server_capabilities(state.protocol.supports_resources()),
            "serverInfo": server_info(&state.transport),
            "instructions": state.transport.instructions.clone(),
        })),
        "ping" => Ok(json!({})),
        "tools/list" => {
            let tools = state
                .protocol
                .list_tools()
                .await
                .map_err(server_error_from)?;
            Ok(json!({
                "tools": tools.into_iter().map(tool_to_mcp_json).collect::<Vec<_>>()
            }))
        }
        "tools/call" => {
            let object = params.as_object().ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    -32602,
                    "tools/call params must be an object".to_string(),
                    None,
                )
            })?;
            let tool_name = object.get("name").and_then(Value::as_str).ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    -32602,
                    "tools/call requires params.name".to_string(),
                    None,
                )
            })?;
            let arguments = object
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let result = state
                .protocol
                .execute(tool_name, arguments)
                .await
                .map_err(tool_protocol_error_from)?;
            Ok(tool_result_to_mcp_json(result))
        }
        "resources/list" => {
            if !state.protocol.supports_resources() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    -32601,
                    "resources/list is not supported".to_string(),
                    None,
                ));
            }
            let resources = state
                .protocol
                .list_resources()
                .await
                .map_err(server_error_from)?;
            Ok(json!({ "resources": resources }))
        }
        "resources/read" => {
            if !state.protocol.supports_resources() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    -32601,
                    "resources/read is not supported".to_string(),
                    None,
                ));
            }
            let object = params.as_object().ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    -32602,
                    "resources/read params must be an object".to_string(),
                    None,
                )
            })?;
            let uri = object.get("uri").and_then(Value::as_str).ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    -32602,
                    "resources/read requires params.uri".to_string(),
                    None,
                )
            })?;
            let content = state
                .protocol
                .read_resource(uri)
                .await
                .map_err(server_error_from)?;
            Ok(json!({
                "contents": [
                    {
                        "uri": uri,
                        "text": content
                    }
                ]
            }))
        }
        _ => Err((
            StatusCode::BAD_REQUEST,
            -32601,
            format!("Method not found: {}", method),
            None,
        )),
    }
}

fn authorize(
    config: &StreamableHttpRuntimeConfig,
    headers: &HeaderMap,
    context: BearerAuthContext,
) -> bool {
    if !config.ip_filter.is_allowed(context.client_addr.ip()) {
        return false;
    }

    if config.bearer_token.is_none() && config.bearer_authorizer.is_none() {
        return true;
    }

    let Some(provided) = headers
        .get("Authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
    else {
        return config
            .bearer_authorizer
            .as_ref()
            .is_some_and(|auth| auth.allow_missing_bearer_token(&context));
    };

    if let Some(expected) = config.bearer_token.as_deref() {
        if static_token_matches(expected, provided) {
            return true;
        }
    }

    config
        .bearer_authorizer
        .as_ref()
        .is_some_and(|auth| auth.authorize_bearer_token(provided, &context))
}

fn negotiate_protocol_version(server_protocol_version: &str) -> &str {
    if SUPPORTED_MCP_PROTOCOL_VERSIONS.contains(&server_protocol_version) {
        server_protocol_version
    } else {
        CURRENT_MCP_PROTOCOL_VERSION
    }
}

fn server_capabilities(include_resources: bool) -> Value {
    let mut capabilities = serde_json::Map::new();
    capabilities.insert("tools".to_string(), json!({"listChanged": false}));
    if include_resources {
        capabilities.insert(
            "resources".to_string(),
            json!({"subscribe": false, "listChanged": false}),
        );
    }
    Value::Object(capabilities)
}

fn server_info(config: &StreamableHttpConfig) -> Value {
    let mut info = serde_json::Map::from_iter([
        (
            "name".to_string(),
            Value::String(config.server_name.clone()),
        ),
        (
            "version".to_string(),
            Value::String(config.server_version.clone()),
        ),
    ]);
    if let Some(title) = &config.server_title {
        info.insert("title".to_string(), Value::String(title.clone()));
    }
    Value::Object(info)
}

fn tool_to_mcp_json(tool: crate::protocol::ToolMetadata) -> Value {
    let definition = tool.to_tool_definition();
    let mut object = serde_json::Map::from_iter([
        ("name".to_string(), Value::String(definition.name)),
        (
            "description".to_string(),
            Value::String(definition.description),
        ),
        ("inputSchema".to_string(), definition.parameters_schema),
    ]);
    if let Some(title) = tool
        .protocol_metadata
        .get("title")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
    {
        object.insert("title".to_string(), Value::String(title));
    }
    if let Some(output_schema) = tool.protocol_metadata.get("outputSchema") {
        object.insert("outputSchema".to_string(), output_schema.clone());
    }
    if let Some(annotations) = tool.protocol_metadata.get("annotations") {
        object.insert("annotations".to_string(), annotations.clone());
    }
    // 2025-11-25: execution object with taskSupport (defaults to "optional" for tools that
    // support async execution via the MCP task mechanism).
    object.insert("execution".to_string(), json!({"taskSupport": "optional"}));
    Value::Object(object)
}

fn tool_result_to_mcp_json(result: crate::protocol::ToolResult) -> Value {
    let text = if let Some(error) = &result.error {
        error.clone()
    } else if result.output.is_string() {
        result.output.as_str().unwrap_or_default().to_string()
    } else {
        serde_json::to_string_pretty(&result.output).unwrap_or_else(|_| result.output.to_string())
    };

    let mut object = serde_json::Map::from_iter([
        (
            "content".to_string(),
            Value::Array(vec![json!({
                "type": "text",
                "text": text
            })]),
        ),
        ("isError".to_string(), Value::Bool(!result.success)),
    ]);

    if result.output.is_object() {
        object.insert("structuredContent".to_string(), result.output);
    }

    Value::Object(object)
}

fn json_success_response(id: Value, result: Value) -> Response {
    let response = JsonRpcResponse {
        jsonrpc: "2.0",
        id,
        result: Some(result),
        error: None,
    };
    (
        StatusCode::OK,
        [
            ("content-type", HeaderValue::from_static("application/json")),
            (
                "MCP-Protocol-Version",
                HeaderValue::from_static(CURRENT_MCP_PROTOCOL_VERSION),
            ),
        ],
        Json(response),
    )
        .into_response()
}

fn json_error_response(
    status: StatusCode,
    id: Option<Value>,
    code: i32,
    message: String,
    data: Option<Value>,
) -> Response {
    let response = JsonRpcResponse {
        jsonrpc: "2.0",
        id: id.unwrap_or(Value::Null),
        result: None,
        error: Some(JsonRpcErrorObject {
            code,
            message,
            data,
        }),
    };
    (
        status,
        [
            ("content-type", HeaderValue::from_static("application/json")),
            (
                "MCP-Protocol-Version",
                HeaderValue::from_static(CURRENT_MCP_PROTOCOL_VERSION),
            ),
        ],
        Json(response),
    )
        .into_response()
}

fn server_error_from(
    error: Box<dyn Error + Send + Sync>,
) -> (StatusCode, i32, String, Option<Value>) {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        -32603,
        crate::http::internal_error_message("jsonrpc", &error),
        None,
    )
}

fn tool_protocol_error_from(
    error: Box<dyn Error + Send + Sync>,
) -> (StatusCode, i32, String, Option<Value>) {
    if let Some(tool_error) = error.downcast_ref::<ToolError>() {
        match tool_error {
            ToolError::NotFound(message) => {
                (StatusCode::BAD_REQUEST, -32602, message.clone(), None)
            }
            ToolError::InvalidParameters(message) => {
                (StatusCode::BAD_REQUEST, -32602, message.clone(), None)
            }
            ToolError::ExecutionFailed(message) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                -32603,
                message.clone(),
                None,
            ),
            ToolError::ProtocolError(message) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                -32603,
                message.clone(),
                None,
            ),
        }
    } else {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            -32603,
            crate::http::internal_error_message("tools/call", &error),
            None,
        )
    }
}

#[cfg(test)]
mod sse_keepalive_tests {
    //! The `GET` event stream's idle keepalive (issue #57), on a paused clock:
    //! `tokio::time` advances only when every task is idle, so intervals of
    //! seconds run instantly and the timings asserted are exact.
    use super::*;
    use std::time::Duration;
    use tokio::time::Instant;

    const IDLE: Duration = Duration::from_secs(15);

    async fn next(
        stream: &mut Pin<Box<dyn Stream<Item = Result<String, std::convert::Infallible>> + Send>>,
    ) -> Option<String> {
        stream.next().await.map(|item| match item {
            Ok(text) => text,
            Err(never) => match never {},
        })
    }

    /// An idle stream sends a comment line after exactly the idle interval,
    /// and keeps sending one per interval while it stays idle.
    #[tokio::test(start_paused = true)]
    async fn an_idle_stream_sends_a_keepalive_comment_each_interval() {
        let broadcaster = SseBroadcaster::new(16);
        let mut stream = sse_event_stream(broadcaster.clone(), Some(IDLE), None);
        let start = Instant::now();
        assert_eq!(
            next(&mut stream).await.as_deref(),
            Some(SSE_KEEPALIVE_FRAME)
        );
        assert_eq!(start.elapsed(), IDLE);
        assert_eq!(
            next(&mut stream).await.as_deref(),
            Some(SSE_KEEPALIVE_FRAME)
        );
        assert_eq!(start.elapsed(), 2 * IDLE);
        assert!(SSE_KEEPALIVE_FRAME.starts_with(':') && SSE_KEEPALIVE_FRAME.ends_with("\n\n"));
    }

    /// The timer restarts after every frame: events closer together than the
    /// interval are never interleaved with keepalives, and the first keepalive
    /// comes one interval after the last event.
    #[tokio::test(start_paused = true)]
    async fn a_busy_stream_carries_no_keepalives() {
        let broadcaster = SseBroadcaster::new(16);
        let mut stream = sse_event_stream(broadcaster.clone(), Some(IDLE), None);
        let sender = broadcaster.clone();
        tokio::spawn(async move {
            for i in 0..4 {
                tokio::time::sleep(Duration::from_secs(10)).await;
                sender.send(SseMessage::with_event("tick", json!({ "i": i })));
            }
        });
        for i in 0..4 {
            let frame = next(&mut stream).await.unwrap();
            assert!(frame.starts_with("event: tick\n"), "frame {i}: {frame:?}");
        }
        let last_event = Instant::now();
        assert_eq!(
            next(&mut stream).await.as_deref(),
            Some(SSE_KEEPALIVE_FRAME)
        );
        assert_eq!(last_event.elapsed(), IDLE);
    }

    /// With keepalives off the stream stays silent while idle, as before.
    #[tokio::test(start_paused = true)]
    async fn keepalive_off_leaves_an_idle_stream_silent() {
        let broadcaster = SseBroadcaster::new(16);
        for off in [None, Some(Duration::ZERO)] {
            let mut stream = sse_event_stream(broadcaster.clone(), off, None);
            let waited = tokio::time::timeout(Duration::from_secs(3600), next(&mut stream)).await;
            assert!(
                waited.is_err(),
                "{off:?}: something was sent on an idle stream"
            );
        }
    }

    /// A subscriber that falls behind still gets the lag warning, with a
    /// keepalive configured.
    #[tokio::test(start_paused = true)]
    async fn a_lagging_subscriber_still_gets_the_warning() {
        let broadcaster = SseBroadcaster::new(2);
        let mut stream = sse_event_stream(broadcaster.clone(), Some(IDLE), None);
        for i in 0..5 {
            broadcaster.send(SseMessage::data(json!({ "i": i })));
        }
        let frame = next(&mut stream).await.unwrap();
        assert!(frame.starts_with("event: warning\n"), "{frame:?}");
        assert!(frame.contains("\"missed\":3"), "{frame:?}");
    }

    /// The default config keeps idle streams alive at 15 s; the builder
    /// changes or disables it, and treats zero as off.
    #[test]
    fn the_config_defaults_to_fifteen_seconds() {
        let config = StreamableHttpConfig::new("s", "1");
        assert_eq!(config.sse_keepalive, Some(DEFAULT_SSE_KEEPALIVE));
        assert_eq!(DEFAULT_SSE_KEEPALIVE, Duration::from_secs(15));
        assert_eq!(
            config
                .clone()
                .with_sse_keepalive(Some(Duration::ZERO))
                .sse_keepalive,
            None
        );
        assert_eq!(config.with_sse_keepalive(None).sse_keepalive, None);
    }
}

#[cfg(test)]
mod sse_reauthorize_tests {
    //! The `GET` event stream's periodic access re-check
    //! ([`StreamableHttpConfig::sse_reauthorize`]), on a paused clock so the
    //! timings asserted are exact.
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;
    use tokio::time::Instant;

    const EVERY: Duration = Duration::from_secs(10);

    type TestStream = Pin<Box<dyn Stream<Item = Result<String, std::convert::Infallible>> + Send>>;

    /// A re-check driven by `allowed`, counting how often it runs.
    fn recheck(allowed: &Arc<AtomicBool>, calls: &Arc<AtomicUsize>) -> SseRecheck {
        let (allowed, calls) = (Arc::clone(allowed), Arc::clone(calls));
        SseRecheck {
            every: EVERY,
            still_allowed: Arc::new(move || {
                calls.fetch_add(1, Ordering::SeqCst);
                let allowed = allowed.load(Ordering::SeqCst);
                Box::pin(async move { allowed })
            }),
        }
    }

    async fn next(stream: &mut TestStream) -> Option<String> {
        stream.next().await.map(|item| match item {
            Ok(text) => text,
            Err(never) => match never {},
        })
    }

    /// Revoking access ends the stream at the next check, not before and
    /// not later, and the stream sends nothing more. The subscriber is kept
    /// polling (as hyper does with a response body) by a task that records
    /// when the stream ended.
    #[tokio::test(start_paused = true)]
    async fn a_revoked_subscriber_loses_the_stream_at_the_next_check() {
        let allowed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let broadcaster = SseBroadcaster::new(16);
        let mut stream =
            sse_event_stream(broadcaster.clone(), None, Some(recheck(&allowed, &calls)));
        let start = Instant::now();

        broadcaster.send(SseMessage::data(json!({"n": 1})));
        assert!(next(&mut stream)
            .await
            .is_some_and(|f| f.contains("\"n\":1")));

        let reader = tokio::spawn(async move {
            let rest = next(&mut stream).await;
            (rest, Instant::now(), next(&mut stream).await)
        });
        tokio::time::sleep(Duration::from_secs(25)).await;
        allowed.store(false, Ordering::SeqCst);
        let (rest, ended_at, after) = reader.await.unwrap();
        assert_eq!(rest, None);
        // Checks ran at 10 s and 20 s (allowed) and at 30 s (refused).
        assert_eq!(ended_at - start, 3 * EVERY);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(after, None, "an ended stream stays ended");
    }

    /// A check that is due wins over an event waiting at the same moment, so
    /// nothing is delivered once access is gone.
    #[tokio::test(start_paused = true)]
    async fn a_due_check_runs_before_a_pending_event() {
        let allowed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let broadcaster = SseBroadcaster::new(16);
        let mut stream =
            sse_event_stream(broadcaster.clone(), None, Some(recheck(&allowed, &calls)));

        tokio::time::sleep(EVERY).await;
        allowed.store(false, Ordering::SeqCst);
        broadcaster.send(SseMessage::data(json!({"secret": true})));
        assert_eq!(next(&mut stream).await, None);
    }

    /// While access holds, checks are invisible: keepalives keep their exact
    /// cadence (checks do not restart the idle timer) and the stream lives on.
    #[tokio::test(start_paused = true)]
    async fn passing_checks_do_not_disturb_keepalives() {
        let allowed = Arc::new(AtomicBool::new(true));
        let calls = Arc::new(AtomicUsize::new(0));
        let broadcaster = SseBroadcaster::new(16);
        let idle = Duration::from_secs(15);
        let mut stream = sse_event_stream(
            broadcaster.clone(),
            Some(idle),
            Some(recheck(&allowed, &calls)),
        );
        let start = Instant::now();
        for n in 1..=4u32 {
            assert_eq!(
                next(&mut stream).await.as_deref(),
                Some(SSE_KEEPALIVE_FRAME)
            );
            assert_eq!(start.elapsed(), n * idle);
        }
        // 60 s elapsed: checks at 10, 20, ..., 60 s.
        assert_eq!(calls.load(Ordering::SeqCst), 6);
    }

    /// With keepalives on, a revoked stream still ends at its check rather
    /// than at the next keepalive.
    #[tokio::test(start_paused = true)]
    async fn revocation_ends_a_keepalive_stream_at_the_check() {
        let allowed = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let broadcaster = SseBroadcaster::new(16);
        let mut stream = sse_event_stream(
            broadcaster.clone(),
            Some(Duration::from_secs(15)),
            Some(recheck(&allowed, &calls)),
        );
        let start = Instant::now();
        assert_eq!(next(&mut stream).await, None);
        assert_eq!(start.elapsed(), EVERY);
    }

    /// The default config re-checks every 15 s; zero or `None` turns it off.
    #[test]
    fn the_config_defaults_to_fifteen_seconds() {
        let config = StreamableHttpConfig::new("mentisdb", "0.1.0");
        assert_eq!(config.sse_reauthorize, Some(DEFAULT_SSE_REAUTHORIZE));
        assert_eq!(DEFAULT_SSE_REAUTHORIZE, Duration::from_secs(15));
        assert_eq!(
            config.clone().with_sse_reauthorize(None).sse_reauthorize,
            None
        );
        assert_eq!(
            config
                .with_sse_reauthorize(Some(Duration::ZERO))
                .sse_reauthorize,
            None
        );
    }
}

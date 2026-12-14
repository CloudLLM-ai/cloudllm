//! HTTP client protocol for talking to MCP-compatible legacy tool servers.

use crate::events::{McpEvent, McpEventHandler};
use crate::protocol::{ToolError, ToolMetadata, ToolProtocol, ToolResult};
use async_trait::async_trait;
use serde_json::Value as JsonValue;
use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{Mutex, OnceCell};
use tokio::time::Instant;

/// Default cap on a response body read by [`McpClientProtocol`]: 10 MiB.
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 10 * 1024 * 1024;

/// Build the HTTP client. Redirects are never followed: an MCP endpoint is
/// configured explicitly, and a server that answers with a redirect could
/// otherwise steer requests (with tool arguments in the body) to a host the
/// operator never chose, including internal addresses.
fn build_http_client(timeout_secs: u64) -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(timeout_secs))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("Failed to build HTTP client")
}

/// Read a JSON response body, refusing to buffer more than `max` bytes.
///
/// Checks `Content-Length` up front and counts streamed bytes for chunked
/// bodies that declare none.
async fn read_json_capped(
    mut response: reqwest::Response,
    max: usize,
) -> Result<serde_json::Value, Box<dyn Error + Send + Sync>> {
    let too_large = || {
        Box::new(ToolError::ProtocolError(format!(
            "MCP server response exceeds the {max} byte limit"
        ))) as Box<dyn Error + Send + Sync>
    };
    if response
        .content_length()
        .is_some_and(|len| len > max as u64)
    {
        return Err(too_large());
    }
    let mut body: Vec<u8> = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if body.len() + chunk.len() > max {
            return Err(too_large());
        }
        body.extend_from_slice(&chunk);
    }
    Ok(serde_json::from_slice(&body)?)
}

#[derive(Default)]
struct Discovery {
    result: OnceCell<(Instant, Vec<ToolMetadata>)>,
    announced: AtomicBool,
    expired: bool,
}

/// HTTP client adapter for MCP-compatible tool servers.
pub struct McpClientProtocol {
    endpoint: String,
    client: reqwest::Client,
    tools_cache: Mutex<Arc<Discovery>>,
    cache_ttl_secs: u64,
    event_handler: Option<Arc<dyn McpEventHandler>>,
    max_response_bytes: usize,
}

impl McpClientProtocol {
    /// Create a new client for a remote endpoint.
    pub fn new(endpoint: String) -> Self {
        Self {
            endpoint,
            client: build_http_client(30),
            tools_cache: Mutex::default(),
            cache_ttl_secs: 300,
            event_handler: None,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
        }
    }

    /// Override the request timeout.
    pub fn with_timeout(mut self, timeout_secs: u64) -> Self {
        self.client = build_http_client(timeout_secs);
        self
    }

    /// Cap the size of any response body the client will read (default
    /// [`DEFAULT_MAX_RESPONSE_BYTES`]). A server that sends more is treated as
    /// hostile and the call fails instead of buffering the body in memory.
    pub fn with_max_response_bytes(mut self, max: usize) -> Self {
        self.max_response_bytes = max;
        self
    }

    /// Override the metadata cache TTL in seconds. Zero disables reuse.
    pub fn with_cache_ttl(mut self, ttl_secs: u64) -> Self {
        self.cache_ttl_secs = ttl_secs;
        self
    }

    /// Attach an event handler.
    pub fn with_event_handler(mut self, handler: Arc<dyn McpEventHandler>) -> Self {
        self.event_handler = Some(handler);
        self
    }

    async fn fetch_tools(&self) -> Result<Vec<ToolMetadata>, Box<dyn Error + Send + Sync>> {
        let response = self
            .client
            .post(format!("{}/tools/list", self.endpoint))
            .json(&serde_json::json!({}))
            .send()
            .await?;

        if !response.status().is_success() {
            return Err(Box::new(ToolError::ProtocolError(format!(
                "MCP server returned status: {}",
                response.status()
            ))));
        }

        let mut body = read_json_capped(response, self.max_response_bytes).await?;
        let tools = match body.get_mut("tools") {
            Some(value) => value.take(),
            None => body,
        };
        serde_json::from_value(tools).map_err(|e| {
            Box::new(ToolError::ProtocolError(format!(
                "Failed to deserialize tool list from MCP server: {e}"
            ))) as Box<dyn Error + Send + Sync>
        })
    }

    async fn discover(
        &self,
        force: bool,
    ) -> Result<Vec<ToolMetadata>, Box<dyn Error + Send + Sync>> {
        let discovery = {
            let mut cache = self.tools_cache.lock().await;
            let ttl = std::time::Duration::from_secs(self.cache_ttl_secs);
            let expired = cache
                .result
                .get()
                .is_some_and(|(at, _)| at.elapsed() >= ttl);
            if force || expired || ttl.is_zero() {
                *cache = Arc::new(Discovery {
                    expired: expired && !force,
                    ..Discovery::default()
                });
            }
            Arc::clone(&cache)
        };

        // Share one fetch per generation. Cancellation leaves the cell available
        // for another caller to initialize. Neither I/O nor observers hold the lock.
        let mut fetched_here = false;
        let result = discovery
            .result
            .get_or_try_init(|| async {
                fetched_here = true;
                self.fetch_tools()
                    .await
                    .map(|tools| (Instant::now(), tools))
            })
            .await;
        if let Some(eh) = &self.event_handler {
            if fetched_here && discovery.expired {
                eh.on_mcp_event(&McpEvent::CacheExpired {
                    endpoint: self.endpoint.clone(),
                })
                .await;
            }
            let (_, tools) = result?;
            if fetched_here {
                eh.on_mcp_event(&McpEvent::ToolsDiscovered {
                    endpoint: self.endpoint.clone(),
                    tool_count: tools.len(),
                    tool_names: tools.iter().map(|t| t.name.clone()).collect(),
                })
                .await;
                discovery.announced.store(true, Ordering::Release);
            } else if discovery.announced.load(Ordering::Acquire) {
                // Readers during the discovery callback share its result, including
                // reentrant observers. Only subsequent reads count as cache hits.
                eh.on_mcp_event(&McpEvent::CacheHit {
                    endpoint: self.endpoint.clone(),
                    tool_count: tools.len(),
                })
                .await;
            }
            return Ok(tools.clone());
        }
        result.map(|(_, tools)| tools.clone())
    }

    async fn call_tool(
        &self,
        tool_name: &str,
        parameters: JsonValue,
    ) -> Result<ToolResult, Box<dyn Error + Send + Sync>> {
        let resp = self
            .client
            .post(format!("{}/tools/execute", self.endpoint))
            .json(&serde_json::json!({"tool": tool_name, "parameters": parameters}))
            .send()
            .await?;
        if !resp.status().is_success() {
            return Err(Box::new(ToolError::ExecutionFailed(format!(
                "MCP server returned status: {}",
                resp.status()
            ))));
        }
        let mut body = read_json_capped(resp, self.max_response_bytes).await?;
        let result = match body.get_mut("result") {
            Some(value) => value.take(),
            None => body,
        };
        serde_json::from_value(result).map_err(|e| {
            Box::new(ToolError::ProtocolError(format!(
                "Failed to deserialize tool result from MCP server: {e}"
            ))) as Box<dyn Error + Send + Sync>
        })
    }
}

#[async_trait]
impl ToolProtocol for McpClientProtocol {
    async fn execute(
        &self,
        tool_name: &str,
        parameters: JsonValue,
    ) -> Result<ToolResult, Box<dyn Error + Send + Sync>> {
        if let Some(ref eh) = self.event_handler {
            eh.on_mcp_event(&McpEvent::RemoteToolCallStarted {
                endpoint: self.endpoint.clone(),
                tool_name: tool_name.to_string(),
                parameters: parameters.clone(),
            })
            .await;
        }

        let call_start = std::time::Instant::now();

        let result = self.call_tool(tool_name, parameters).await;
        if let Some(eh) = &self.event_handler {
            let duration_ms = call_start.elapsed().as_millis() as u64;
            let event = match &result {
                Ok(value) => McpEvent::RemoteToolCallCompleted {
                    endpoint: self.endpoint.clone(),
                    tool_name: tool_name.to_owned(),
                    success: value.success,
                    error: value.error.clone(),
                    duration_ms,
                },
                Err(error) => McpEvent::ToolError {
                    source: self.endpoint.clone(),
                    tool_name: tool_name.to_owned(),
                    error: error.to_string(),
                    duration_ms,
                },
            };
            eh.on_mcp_event(&event).await;
        }
        result
    }

    async fn list_tools(&self) -> Result<Vec<ToolMetadata>, Box<dyn Error + Send + Sync>> {
        self.discover(false).await
    }

    async fn get_tool_metadata(
        &self,
        tool_name: &str,
    ) -> Result<ToolMetadata, Box<dyn Error + Send + Sync>> {
        let tools = self.list_tools().await?;
        tools
            .into_iter()
            .find(|t| t.name == tool_name)
            .ok_or_else(|| {
                Box::new(ToolError::NotFound(tool_name.to_string())) as Box<dyn Error + Send + Sync>
            })
    }

    fn protocol_name(&self) -> &str {
        "mcp"
    }

    async fn initialize(&mut self) -> Result<(), Box<dyn Error + Send + Sync>> {
        let tool_count = self.discover(true).await?.len();
        if let Some(ref eh) = self.event_handler {
            eh.on_mcp_event(&McpEvent::ConnectionInitialized {
                endpoint: self.endpoint.clone(),
                tool_count,
            })
            .await;
        }

        Ok(())
    }

    async fn shutdown(&mut self) -> Result<(), Box<dyn Error + Send + Sync>> {
        if let Some(ref eh) = self.event_handler {
            eh.on_mcp_event(&McpEvent::ConnectionClosed {
                endpoint: self.endpoint.clone(),
            })
            .await;
        }
        *self.tools_cache.get_mut() = Arc::default();
        Ok(())
    }
}

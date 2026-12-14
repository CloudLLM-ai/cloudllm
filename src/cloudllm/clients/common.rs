//! Shared utilities used across provider client implementations.
//!
//! The helpers in this module are useful when implementing additional providers that expose an
//! OpenAI-compatible HTTP surface.  They provide a tuned [`reqwest`] client, convenience
//! functions for sending chat requests, and adapters for streaming responses.
//!
//! # Example: building a custom wrapper
//!
//! ```rust,no_run
//! use std::sync::Arc;
//!
//! use async_trait::async_trait;
//! use cloudllm::client_wrapper::{ClientWrapper, Message, Role, ToolDefinition, TokenUsage};
//! use cloudllm::clients::common::{get_shared_http_client, send_and_track};
//! use openai_rust2 as openai_rust;
//! use tokio::sync::Mutex;
//!
//! struct MyHostedClient {
//!     client: openai_rust::Client,
//!     model: String,
//!     usage: Mutex<Option<TokenUsage>>,
//! }
//!
//! impl MyHostedClient {
//!     fn new(key: &str, base_url: &str, model: &str) -> Self {
//!         Self {
//!             client: openai_rust::Client::new_with_client_and_base_url(
//!                 key,
//!                 get_shared_http_client().clone(),
//!                 base_url,
//!             ),
//!             model: model.to_owned(),
//!             usage: Mutex::new(None),
//!         }
//!     }
//! }
//!
//! #[async_trait]
//! impl ClientWrapper for MyHostedClient {
//!     fn model_name(&self) -> &str {
//!         &self.model
//!     }
//!
//!     fn provider_name(&self) -> &str {
//!         "MyHosted"
//!     }
//!
//!     async fn send_message(
//!         &self,
//!         messages: &[Message],
//!         _tools: Option<&[ToolDefinition]>,
//!     ) -> Result<Message, Box<dyn std::error::Error>> {
//!         let formatted = messages
//!             .iter()
//!             .map(|msg| openai_rust::chat::Message {
//!                 role: match msg.role {
//!                     Role::System => "system".into(),
//!                     Role::User => "user".into(),
//!                     Role::Assistant => "assistant".into(),
//!                     _ => "user".into(),
//!                 },
//!                 content: msg.content.as_ref().to_owned(),
//!             })
//!             .collect();
//!
//!         let reply = send_and_track(
//!             &self.client,
//!             &self.model,
//!             formatted,
//!             Some("/v1/chat/completions".to_string()),
//!             &self.usage,
//!             None,
//!         )
//!         .await?;
//!
//!         Ok(Message {
//!             role: Role::Assistant,
//!             content: Arc::<str>::from(reply),
//!             tool_calls: vec![],
//!         })
//!     }
//! }
//! ```
//!
//! The same helpers can be combined with [`chunks_to_stream`] to wire streaming support into the
//! custom client.

use crate::client_wrapper::{
    Message, MessageChunk, NativeToolCall, Role, TokenUsage, ToolDefinition,
};
use openai_rust::chat;
use openai_rust::chat::{
    GrokTool, OpenAIResponsesArguments, OpenAITool, ResponsesArguments, ResponsesMessage,
};
use openai_rust2 as openai_rust;
use std::error::Error;
use std::sync::LazyLock;
use std::time::Duration;
use tokio::sync::Mutex;

/// Shared HTTP client with persistent connection pooling.
///
/// The single client instance keeps TLS sessions and DNS lookups warm which significantly
/// reduces latency when many concurrent requests are issued to upstream providers.
static SHARED_HTTP_CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| {
    reqwest::ClientBuilder::new()
        .pool_idle_timeout(Some(Duration::from_secs(90)))
        .pool_max_idle_per_host(10)
        .tcp_keepalive(Some(Duration::from_secs(60)))
        .timeout(Duration::from_secs(300))
        .connect_timeout(Duration::from_secs(30))
        .build()
        .expect("Failed to build shared HTTP client")
});

/// Borrow the lazily initialised shared [`reqwest::Client`].
///
/// The returned reference can be cloned and reused by individual client wrappers.
pub fn get_shared_http_client() -> &'static reqwest::Client {
    &SHARED_HTTP_CLIENT
}

/// Default cap for a buffered LLM/provider response body (64 MiB).
///
/// Large enough for base64-encoded images from the image endpoints, small
/// enough that a misbehaving or malicious endpoint (for example a custom
/// `base_url`) cannot exhaust memory by streaming an endless body into
/// `Response::text()`.
pub const MAX_RESPONSE_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Cap for error bodies that are only quoted in an error message (64 KiB).
pub const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Failure while reading a size-limited HTTP response body.
#[derive(Debug)]
pub enum BodyReadError {
    /// The body (declared by `Content-Length` or counted while streaming)
    /// exceeded the limit.
    TooLarge {
        /// The limit, in bytes, that was exceeded.
        limit: usize,
    },
    /// The transport failed while reading the body.
    Transport(reqwest::Error),
}

impl std::fmt::Display for BodyReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLarge { limit } => {
                write!(f, "response body exceeds the {} byte limit", limit)
            }
            Self::Transport(e) => write!(f, "failed to read response body: {}", e),
        }
    }
}

impl Error for BodyReadError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::TooLarge { .. } => None,
            Self::Transport(e) => Some(e),
        }
    }
}

/// Read a response body as text, failing if it exceeds `max_bytes`.
///
/// Replaces `Response::text()`, which buffers without bound. The declared
/// `Content-Length` is checked first, and the running total is checked while
/// streaming, so an oversized body is never fully buffered. Invalid UTF-8 is
/// replaced lossily, like `Response::text()`.
///
/// # Errors
///
/// [`BodyReadError::TooLarge`] when the limit is exceeded,
/// [`BodyReadError::Transport`] when reading fails.
pub async fn read_body_text(
    mut response: reqwest::Response,
    max_bytes: usize,
) -> Result<String, BodyReadError> {
    if response
        .content_length()
        .is_some_and(|len| len > max_bytes as u64)
    {
        return Err(BodyReadError::TooLarge { limit: max_bytes });
    }
    let mut body: Vec<u8> = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(BodyReadError::Transport)? {
        if body.len() + chunk.len() > max_bytes {
            return Err(BodyReadError::TooLarge { limit: max_bytes });
        }
        body.extend_from_slice(&chunk);
    }
    Ok(String::from_utf8_lossy(&body).into_owned())
}

/// Read at most `max_bytes` of an error body for quoting in an error message.
///
/// Never fails: a read error or an oversized body yields the prefix read so
/// far (marked with an ellipsis when truncated).
pub async fn read_error_body(mut response: reqwest::Response, max_bytes: usize) -> String {
    let mut body: Vec<u8> = Vec::new();
    let mut truncated = false;
    while let Ok(Some(chunk)) = response.chunk().await {
        let room = max_bytes.saturating_sub(body.len());
        if chunk.len() > room {
            body.extend_from_slice(&chunk[..room]);
            truncated = true;
            break;
        }
        body.extend_from_slice(&chunk);
    }
    let mut text = String::from_utf8_lossy(&body).into_owned();
    if truncated {
        text.push('…');
    }
    text
}

/// HTTP client for LLM completions that may think or generate for a long time.
///
/// The pooled client used by [`get_shared_http_client`] has a **300s** request
/// timeout. Reasoning models (Grok 4.6, DeepSeek V4 Pro) regularly exceed that
/// on a single Chat Completions call, which surfaces as
/// `error sending request for url (.../chat/completions)` after exactly five
/// minutes. This client keeps connect timeout + keepalive but **no** request
/// deadline.
pub fn get_long_running_http_client() -> &'static reqwest::Client {
    use std::sync::OnceLock;
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::ClientBuilder::new()
            .pool_idle_timeout(Some(Duration::from_secs(90)))
            .pool_max_idle_per_host(10)
            .tcp_keepalive(Some(Duration::from_secs(60)))
            .connect_timeout(Duration::from_secs(30))
            .build()
            .expect("Failed to build long-running HTTP client")
    })
}

/// How many times to retry a transient Chat Completions transport failure.
pub fn http_retry_attempts() -> u32 {
    std::env::var("CLOUDLLM_HTTP_RETRIES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3)
        .clamp(0, 8)
}

/// True when an error string looks like a blip worth retrying (reset, timeout, 5xx).
pub fn is_transient_llm_error(err: &str) -> bool {
    let e = err.to_ascii_lowercase();
    e.contains("error sending request")
        || e.contains("connection reset")
        || e.contains("connection closed")
        || e.contains("connection refused")
        || e.contains("broken pipe")
        || e.contains("timed out")
        || e.contains("timeout")
        || e.contains("temporarily unavailable")
        || e.contains("error decoding response")
        || e.contains("http 408")
        || e.contains("http 425")
        || e.contains("http 429")
        || e.contains("http 500")
        || e.contains("http 502")
        || e.contains("http 503")
        || e.contains("http 504")
        || e.contains("http 529")
}

fn retry_backoff(attempt: u32) -> Duration {
    Duration::from_secs(2u64.saturating_pow(attempt).min(16))
}

/// Send a chat completion request, persist token usage, and surface the assistant content.
///
/// The helper captures the common logic shared by OpenAI-compatible endpoints (OpenAI, Anthropic
/// via the Claude proxy, Gemini, xAI Grok, etc.).
pub async fn send_and_track(
    api: &openai_rust::Client,
    model: &str,
    formatted_msgs: Vec<chat::Message>,
    url_path: Option<String>,
    usage_slot: &Mutex<Option<TokenUsage>>,
    optional_grok_tools: Option<Vec<GrokTool>>,
) -> Result<String, Box<dyn Error>> {
    let mut chat_arguments = chat::ChatArguments::new(model, formatted_msgs);

    if let Some(grok_tools) = optional_grok_tools {
        chat_arguments = chat_arguments.with_grok_tools(grok_tools);
    }

    let response = api.create_chat(chat_arguments, url_path.clone()).await;

    match response {
        Ok(response) => {
            let usage = TokenUsage {
                input_tokens: response.usage.prompt_tokens as usize,
                output_tokens: response.usage.completion_tokens as usize,
                total_tokens: response.usage.total_tokens as usize,
            };

            // Store it for get_last_usage()
            *usage_slot.lock().await = Some(usage);

            // Return the assistant’s content
            response
                .choices
                .into_iter()
                .next()
                .map(|choice| choice.message.content)
                .ok_or_else(|| "chat completion returned no choices".into())
        }
        Err(err) => {
            // Log the model + URL path on top of the underlying openai-rust2
            // error so operators can tell which endpoint / model failed
            // without grepping the call site. openai-rust2 >= 1.7.4 already
            // includes the HTTP status and a truncated raw body in `err`,
            // so this gives us a fully contextualized error message.
            let endpoint = url_path
                .as_deref()
                .unwrap_or("(default /v1/chat/completions)");
            if log::log_enabled!(log::Level::Error) {
                log::error!(
                    "cloudllm::clients::common::send_and_track(...): OpenAI API Error: model={} endpoint={} error={}",
                    model,
                    endpoint,
                    err
                );
            }
            Err(err.into()) // Convert the error to Box<dyn Error>
        }
    }
}

/// Send a request to xAI's Responses API (/v1/responses) with agentic tool calling.
///
/// This function is used when grok_tools are provided, as the Responses API uses
/// a different endpoint and request/response format than Chat Completions.
pub async fn send_and_track_responses(
    api: &openai_rust::Client,
    model: &str,
    formatted_msgs: Vec<chat::Message>,
    url_path: Option<String>,
    usage_slot: &Mutex<Option<TokenUsage>>,
    grok_tools: Vec<GrokTool>,
) -> Result<String, Box<dyn Error>> {
    // Convert chat messages to ResponsesMessage format
    let input: Vec<ResponsesMessage> = formatted_msgs
        .into_iter()
        .map(|msg| ResponsesMessage {
            role: msg.role,
            content: msg.content,
        })
        .collect();

    let args = ResponsesArguments::new(model, input).with_tools(grok_tools);

    let response = api.create_responses(args, url_path).await;

    match response {
        Ok(response) => {
            let usage = TokenUsage {
                input_tokens: response.usage.input_tokens as usize,
                output_tokens: response.usage.output_tokens as usize,
                total_tokens: response.usage.total_tokens as usize,
            };

            // Store it for get_last_usage()
            *usage_slot.lock().await = Some(usage);

            // Return the assistant's content
            Ok(response.get_text_content())
        }
        Err(err) => {
            if log::log_enabled!(log::Level::Error) {
                log::error!(
                    "cloudllm::clients::common::send_and_track_responses(...): xAI Responses API Error: {}",
                    err
                );
            }
            Err(err.into())
        }
    }
}

/// Send a request to OpenAI's Responses API (/v1/responses) with agentic tool calling.
///
/// This function is used when openai_tools are provided (web_search, file_search, code_interpreter),
/// as the Responses API uses a different endpoint and request/response format than Chat Completions.
pub async fn send_and_track_openai_responses(
    api: &openai_rust::Client,
    model: &str,
    formatted_msgs: Vec<chat::Message>,
    url_path: Option<String>,
    usage_slot: &Mutex<Option<TokenUsage>>,
    openai_tools: Vec<OpenAITool>,
) -> Result<String, Box<dyn Error>> {
    // Convert chat messages to ResponsesMessage format
    let input: Vec<ResponsesMessage> = formatted_msgs
        .into_iter()
        .map(|msg| ResponsesMessage {
            role: msg.role,
            content: msg.content,
        })
        .collect();

    let args = OpenAIResponsesArguments::new(model, input).with_tools(openai_tools);

    let response = api.create_openai_responses(args, url_path).await;

    match response {
        Ok(response) => {
            let usage = TokenUsage {
                input_tokens: response.usage.input_tokens as usize,
                output_tokens: response.usage.output_tokens as usize,
                total_tokens: response.usage.total_tokens as usize,
            };

            // Store it for get_last_usage()
            *usage_slot.lock().await = Some(usage);

            // Return the assistant's content (with citations extracted)
            Ok(response.get_text_content())
        }
        Err(err) => {
            if log::log_enabled!(log::Level::Error) {
                log::error!(
                    "cloudllm::clients::common::send_and_track_openai_responses(...): OpenAI Responses API Error: {}",
                    err
                );
            }
            Err(err.into())
        }
    }
}

/// Call the OpenAI-compatible Chat Completions endpoint with native tool definitions.
///
/// Posts to `{base_url}/chat/completions` with an `Authorization: Bearer {api_key}` header.
/// The response is parsed to extract the assistant content string and any tool calls the model
/// requested.  Token usage is persisted in `usage_slot` so callers can retrieve it via
/// [`ClientWrapper::get_last_usage`](crate::client_wrapper::ClientWrapper::get_last_usage).
///
/// Compatible with OpenAI, Anthropic Claude (via its OpenAI-compatible endpoint), xAI Grok, and
/// Google Gemini.
///
/// # Message serialisation
///
/// | [`Role`] variant | Wire representation |
/// |---|---|
/// | `System` | `{"role":"system","content":"..."}` |
/// | `User` | `{"role":"user","content":"..."}` |
/// | `Assistant` with tool_calls | `{"role":"assistant","content":null,"tool_calls":[...]}` |
/// | `Assistant` without tool_calls | `{"role":"assistant","content":"..."}` |
/// | `Tool { call_id }` | `{"role":"tool","tool_call_id":"<id>","content":"..."}` |
///
/// # Example
///
/// ```rust,no_run
/// use std::sync::Arc;
/// use tokio::sync::Mutex;
/// use cloudllm::client_wrapper::{Message, Role, ToolDefinition};
/// use cloudllm::clients::common::{get_shared_http_client, send_with_native_tools};
///
/// # #[tokio::main]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let usage = Mutex::new(None);
/// let tool = ToolDefinition {
///     name: "calculator".to_string(),
///     description: "Evaluates math".to_string(),
///     parameters_schema: serde_json::json!({"type":"object","properties":{}}),
/// };
/// let msg = Message {
///     role: Role::User,
///     content: Arc::from("What is 2+2?"),
///     tool_calls: vec![],
/// };
/// let reply = send_with_native_tools(
///     "https://api.openai.com/v1",
///     &std::env::var("OPEN_AI_SECRET")?,
///     "gpt-4.1-nano",
///     &[msg],
///     &[tool],
///     get_shared_http_client(),
///     &usage,
/// ).await?;
/// println!("{}", reply.content);
/// # Ok(())
/// # }
/// ```
pub async fn send_with_native_tools(
    base_url: &str,
    api_key: &str,
    model: &str,
    messages: &[Message],
    tools: &[ToolDefinition],
    http_client: &reqwest::Client,
    usage_slot: &Mutex<Option<TokenUsage>>,
) -> Result<Message, Box<dyn Error>> {
    send_with_native_tools_and_headers(
        base_url,
        api_key,
        model,
        messages,
        tools,
        &[],
        http_client,
        usage_slot,
    )
    .await
}

/// [`send_with_native_tools`] with extra HTTP headers on every attempt.
///
/// Some OpenAI-compatible gateways refuse a request unless it carries
/// headers of their own. GitHub Copilot, for example, wants
/// `Editor-Version` and `Copilot-Integration-Id`; OpenRouter accepts
/// optional attribution headers. Pass them as `(name, value)` pairs in
/// `extra_headers`; they are added after `Authorization` and
/// `Content-Type`, and a retry re-sends them.
///
/// `tools` may be empty. The body then carries no `tools` array and the call
/// is a plain Chat Completions request, which lets a client use one code
/// path for both cases.
///
/// Everything else (retries on transient errors, token usage written to
/// `usage_slot`, parsing of `choices[0].message.tool_calls`) behaves exactly
/// as in [`send_with_native_tools`].
///
/// # Errors
///
/// Returns an error when the request fails after all retries, when the
/// server answers with a non-success status, or when the body is not a
/// Chat Completions response.
///
/// # Example
///
/// ```rust,no_run
/// use std::sync::Arc;
/// use tokio::sync::Mutex;
/// use cloudllm::client_wrapper::{Message, Role};
/// use cloudllm::clients::common::{get_shared_http_client, send_with_native_tools_and_headers};
///
/// # #[tokio::main]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let usage = Mutex::new(None);
/// let msg = Message {
///     role: Role::User,
///     content: Arc::from("Say hi"),
///     tool_calls: vec![],
/// };
/// let reply = send_with_native_tools_and_headers(
///     "https://gateway.example.com/v1",
///     "secret",
///     "some-model",
///     &[msg],
///     &[],
///     &[("X-Gateway-Tenant", "acme")],
///     get_shared_http_client(),
///     &usage,
/// )
/// .await?;
/// println!("{}", reply.content);
/// # Ok(())
/// # }
/// ```
#[allow(clippy::too_many_arguments)]
pub async fn send_with_native_tools_and_headers(
    base_url: &str,
    api_key: &str,
    model: &str,
    messages: &[Message],
    tools: &[ToolDefinition],
    extra_headers: &[(&str, &str)],
    http_client: &reqwest::Client,
    usage_slot: &Mutex<Option<TokenUsage>>,
) -> Result<Message, Box<dyn Error>> {
    let mut body = crate::clients::sse_stream::chat_completions_body(model, messages, Some(tools));
    crate::clients::sse_stream::apply_blocking_reasoning_options(&mut body, base_url);

    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    // Always use the long-running client: the caller-supplied handle may be the
    // 300s pooled client, which kills Grok/DeepSeek reasoning mid-call.
    let _ = http_client;
    let http = get_long_running_http_client();
    let retries = http_retry_attempts();

    let mut attempt = 0u32;
    let text = loop {
        let request = extra_headers.iter().fold(
            http.post(&url)
                .header("Authorization", format!("Bearer {}", api_key))
                .header("Content-Type", "application/json"),
            |request, (name, value)| request.header(*name, *value),
        );
        let send_result = request.json(&body).send().await;

        match send_result {
            Ok(resp) => {
                let status = resp.status();
                let text = read_body_text(resp, MAX_RESPONSE_BODY_BYTES)
                    .await
                    .map_err(|e| -> Box<dyn Error> { Box::new(e) })?;
                if status.is_success() {
                    break text;
                }
                let err = format!("send_with_native_tools: HTTP {} — {}", status, text);
                if log::log_enabled!(log::Level::Error) {
                    log::error!("{}", err);
                }
                if attempt < retries && is_transient_llm_error(&err) {
                    attempt += 1;
                    let wait = retry_backoff(attempt);
                    log::warn!(
                        "send_with_native_tools: retrying HTTP {} in {:?} (attempt {}/{})",
                        status,
                        wait,
                        attempt,
                        retries
                    );
                    tokio::time::sleep(wait).await;
                    continue;
                }
                return Err(err.into());
            }
            Err(e) => {
                let err = e.to_string();
                if attempt < retries && is_transient_llm_error(&err) {
                    attempt += 1;
                    let wait = retry_backoff(attempt);
                    log::warn!(
                        "send_with_native_tools: retrying transport error in {:?} (attempt {}/{}): {}",
                        wait,
                        attempt,
                        retries,
                        err
                    );
                    tokio::time::sleep(wait).await;
                    continue;
                }
                return Err(Box::new(e) as Box<dyn Error>);
            }
        }
    };

    let parsed: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| -> Box<dyn Error> { Box::new(e) })?;

    // Extract message from choices[0].message
    let choice_msg = parsed
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .ok_or_else(|| -> Box<dyn Error> {
            "send_with_native_tools: no choices in response".into()
        })?;

    let content: std::sync::Arc<str> = choice_msg
        .get("content")
        .and_then(|c| c.as_str())
        .map(std::sync::Arc::from)
        .unwrap_or_else(|| std::sync::Arc::from(""));

    // Parse native tool calls if present
    let tool_calls: Vec<NativeToolCall> = choice_msg
        .get("tool_calls")
        .and_then(|tc| tc.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|tc| {
                    let id = tc.get("id")?.as_str()?.to_string();
                    let func = tc.get("function")?;
                    let name = func.get("name")?.as_str()?.to_string();
                    let args_str = func.get("arguments")?.as_str().unwrap_or("{}");
                    let arguments: serde_json::Value = serde_json::from_str(args_str)
                        .unwrap_or(serde_json::Value::Object(serde_json::Map::new()));
                    Some(NativeToolCall {
                        id,
                        name,
                        arguments,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    *usage_slot.lock().await = parsed.get("usage").and_then(parse_usage);

    Ok(Message {
        role: Role::Assistant,
        content,
        tool_calls,
    })
}

/// Thin error wrapper used when streaming responses fail mid-flight.
#[derive(Debug, Clone)]
pub struct StreamError(pub String);

impl std::fmt::Display for StreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Error for StreamError {}

/// Convert eagerly collected message chunks into a boxed stream suitable for [`ClientWrapper`](crate::client_wrapper::ClientWrapper)
/// implementations.
pub fn chunks_to_stream(
    chunks: Vec<Result<MessageChunk, Box<dyn Error + Send>>>,
) -> crate::client_wrapper::MessageChunkStream {
    let stream = futures_util::stream::iter(
        chunks
            .into_iter()
            .map(|r| r.map_err(|e| -> Box<dyn Error + Send + Sync> { e.to_string().into() })),
    );
    Box::pin(stream)
}

/// Parse optional usage consistently across streaming and blocking clients.
pub(super) fn parse_usage(v: &serde_json::Value) -> Option<TokenUsage> {
    let input = v
        .get("prompt_tokens")
        .or_else(|| v.get("input_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0) as usize;
    let output = v
        .get("completion_tokens")
        .or_else(|| v.get("output_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0) as usize;
    let total = v.get("total_tokens").and_then(|x| x.as_u64());
    if input == 0 && output == 0 && total.is_none() {
        return None;
    }
    Some(TokenUsage {
        input_tokens: input,
        output_tokens: output,
        total_tokens: total.map_or_else(|| input.saturating_add(output), |n| n as usize),
    })
}

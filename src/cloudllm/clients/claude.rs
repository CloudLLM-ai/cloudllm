//! Anthropic Claude client wrapper built on the OpenAI-compatible transport.
//!
//! Use this module when you want to call Anthropic's Claude models through the same
//! [`ClientWrapper`] interface used by the rest of the
//! crate.  The wrapper delegates HTTP concerns to the shared OpenAI implementation, so swapping
//! from OpenAI to Claude only requires a different constructor.
//!
//! # Example
//!
//! ```rust,no_run
//! use std::sync::Arc;
//!
//! use cloudllm::client_wrapper::{ClientWrapper, Message, Role};
//! use cloudllm::clients::claude::{ClaudeClient, Model};
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let key = std::env::var("ANTHROPIC_KEY")?;
//!     let client = ClaudeClient::new_with_model_enum(&key, Model::ClaudeSonnet4);
//!     let reply = client
//!         .send_message(
//!             &[Message {
//!                 role: Role::User,
//!                 content: Arc::<str>::from("List three Claude capabilities."),
//!                 tool_calls: vec![],
//!             }],
//!             None,
//!         )
//!         .await?;
//!     println!("{}", reply.content);
//!     Ok(())
//! }
//! ```

use crate::client_wrapper::{TokenUsage, ToolDefinition};
use crate::clients::openai::OpenAIClient;
use crate::{ClientWrapper, Message};
use async_trait::async_trait;
use std::error::Error;
use tokio::sync::Mutex;

/// Client wrapper for Anthropic's Claude API routed through the OpenAI compatible surface.
pub struct ClaudeClient {
    /// Delegated client that handles the HTTP interactions.
    delegate_client: OpenAIClient,
    /// Exposed model name.
    model: String,
}

/// Anthropic Claude models available through the compatibility layer.
pub enum Model {
    /// `claude-opus-5-5` – current Opus model for long-running agentic work.
    ClaudeOpus55,
    /// `claude-opus-5` – Opus 5 flagship for complex reasoning and agentic coding.
    ClaudeOpus5,
    /// `claude-sonnet-5` – Sonnet 5 balanced intelligence / speed.
    ClaudeSonnet5,
    /// `claude-fable-5` – Claude Fable 5.
    ClaudeFable5,
    /// `claude-fable-5-1` – Fable 5.1 for demanding reasoning and long-horizon agents.
    ClaudeFable51,
    /// `claude-opus-4-8` – previous Opus flagship.
    #[deprecated(since = "0.15.11", note = "Use ClaudeOpus5 instead.")]
    ClaudeOpus48,
    /// `claude-opus-4-7` – prior Opus generation.
    #[deprecated(since = "0.15.0", note = "Use ClaudeOpus5 instead.")]
    ClaudeOpus47,
    /// `claude-sonnet-4-6` – previous Sonnet generation.
    #[deprecated(since = "0.15.11", note = "Use ClaudeSonnet5 instead.")]
    ClaudeSonnet46,
    /// `claude-haiku-4-5` – fastest model with near-frontier intelligence.
    ClaudeHaiku45,
    /// `claude-opus-4-6` – previous Opus generation with extended thinking.
    #[deprecated(since = "0.15.0", note = "Use ClaudeOpus5 instead.")]
    ClaudeOpus46,
    /// `claude-sonnet-4-5` – smartest model for complex agents and coding.
    ClaudeSonnet45,
    /// `claude-opus-4-5` – previous Opus generation with extended thinking.
    ClaudeOpus45,
    /// `claude-opus-4-1` – earlier Opus reasoning tier.
    ClaudeOpus41,
    /// `claude-sonnet-4-0` – balanced reasoning + throughput.
    #[deprecated(since = "0.15.0", note = "Use ClaudeSonnet5 instead.")]
    ClaudeSonnet4,
    /// `claude-opus-4-0` – original Opus generation.
    #[deprecated(since = "0.15.0", note = "Use ClaudeOpus5 instead.")]
    ClaudeOpus4,
    /// `claude-sonnet-3-7-sonnet-latest` – legacy Sonnet iteration.
    #[deprecated(since = "0.15.0", note = "Use ClaudeSonnet5 instead.")]
    ClaudeSonnet37,
    /// `claude-haiku-3-5-haiku-latest` – legacy Haiku iteration.
    #[deprecated(since = "0.15.0", note = "Use ClaudeHaiku45 instead.")]
    ClaudeHaiku35,
    /// `claude-fable-5-2`.
    ClaudeFable52,
    /// `claude-sonnet-5-5`.
    ClaudeSonnet55,
    /// `claude-haiku-5-5`.
    ClaudeHaiku55,
}

/// Convert a [`Model`] variant into its public string identifier.
#[allow(deprecated)]
fn model_to_string(model: Model) -> String {
    match model {
        Model::ClaudeFable52 => "claude-fable-5-2".to_string(),
        Model::ClaudeSonnet55 => "claude-sonnet-5-5".to_string(),
        Model::ClaudeHaiku55 => "claude-haiku-5-5".to_string(),
        Model::ClaudeOpus55 => "claude-opus-5-5".to_string(),
        Model::ClaudeOpus5 => "claude-opus-5".to_string(),
        Model::ClaudeSonnet5 => "claude-sonnet-5".to_string(),
        Model::ClaudeFable5 => "claude-fable-5".to_string(),
        Model::ClaudeFable51 => "claude-fable-5-1".to_string(),
        Model::ClaudeOpus48 => "claude-opus-4-8".to_string(),
        Model::ClaudeOpus47 => "claude-opus-4-7".to_string(),
        Model::ClaudeSonnet46 => "claude-sonnet-4-6".to_string(),
        Model::ClaudeHaiku45 => "claude-haiku-4-5".to_string(),
        Model::ClaudeOpus46 => "claude-opus-4-6".to_string(),
        Model::ClaudeSonnet45 => "claude-sonnet-4-5".to_string(),
        Model::ClaudeOpus45 => "claude-opus-4-5".to_string(),
        Model::ClaudeOpus41 => "claude-opus-4-1".to_string(),
        Model::ClaudeSonnet4 => "claude-sonnet-4-0".to_string(),
        Model::ClaudeOpus4 => "claude-opus-4-0".to_string(),
        Model::ClaudeSonnet37 => "claude-sonnet-3-7-sonnet-latest".to_string(),
        Model::ClaudeHaiku35 => "claude-haiku-3-5-haiku-latest".to_string(),
    }
}

impl ClaudeClient {
    /// Create a client from an API key and strongly typed model variant.
    pub fn new_with_model_enum(secret_key: &str, model: Model) -> Self {
        Self::new_with_model_str(secret_key, &model_to_string(model))
    }

    /// Create a client from an API key and explicit model string.
    pub fn new_with_model_str(secret_key: &str, model_name: &str) -> Self {
        ClaudeClient {
            // we reuse the OpenAIClient for Claude and delegate the calls to it
            delegate_client: OpenAIClient::new_with_base_url(
                secret_key,
                model_name,
                "https://api.anthropic.com/v1",
            ),
            model: model_name.to_string(),
        }
    }

    /// Create a client pointing at a custom Claude-compatible base URL.
    pub fn new_with_base_url(secret_key: &str, model_name: &str, base_url: &str) -> Self {
        ClaudeClient {
            delegate_client: OpenAIClient::new_with_base_url(secret_key, model_name, base_url),
            model: model_name.to_string(),
        }
    }

    /// Variant of [`ClaudeClient::new_with_base_url`] that accepts a [`Model`] variant.
    pub fn new_with_base_url_and_model_enum(
        secret_key: &str,
        model: Model,
        base_url: &str,
    ) -> Self {
        Self::new_with_base_url(secret_key, &model_to_string(model), base_url)
    }
}

#[async_trait]
impl ClientWrapper for ClaudeClient {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn provider_name(&self) -> &str {
        "Claude"
    }

    /// Delegates to the inner [`OpenAIClient`] (which routes to native tool calling when
    /// `tools` is non-empty).
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use std::sync::Arc;
    /// use cloudllm::client_wrapper::{ClientWrapper, Message, Role};
    /// use cloudllm::clients::claude::{ClaudeClient, Model};
    ///
    /// # #[tokio::main]
    /// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let client = ClaudeClient::new_with_model_enum(
    ///     &std::env::var("ANTHROPIC_KEY")?,
    ///     Model::ClaudeSonnet5,
    /// );
    /// let resp = client.send_message(
    ///     &[Message { role: Role::User, content: Arc::from("Hello"), tool_calls: vec![] }],
    ///     None,
    /// ).await?;
    /// println!("{}", resp.content);
    /// # Ok(())
    /// # }
    /// ```
    async fn send_message(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<Message, Box<dyn Error>> {
        self.delegate_client.send_message(messages, tools).await
    }

    fn send_message_stream<'a>(
        &'a self,
        messages: &'a [Message],
        tools: Option<&[ToolDefinition]>,
    ) -> crate::client_wrapper::MessageStreamFuture<'a> {
        self.delegate_client.send_message_stream(messages, tools)
    }

    fn usage_slot(&self) -> Option<&Mutex<Option<TokenUsage>>> {
        self.delegate_client.usage_slot()
    }
}

//! OpenRouter client wrapper, exposing the top-50 most popular models on
//! [openrouter.ai](https://openrouter.ai) through CloudLLM's [`ClientWrapper`]
//! interface.
//!
//! OpenRouter offers a single OpenAI-compatible Chat Completions endpoint at
//! `https://openrouter.ai/api/v1/chat/completions` that fronts hundreds of
//! upstream models (Anthropic, OpenAI, Google, xAI, DeepSeek, Meta, Mistral,
//! Moonshot, Z-AI, Qwen, MiniMax, and more).  This wrapper mirrors the
//! conventions established by [`crate::clients::grok::GrokClient`] and
//! [`crate::clients::gemini::GeminiClient`]: it owns its own
//! [`openai_rust2::Client`] and routes every request through the
//! OpenRouter-specific base URL + path, so the [`crate::clients::openai::OpenAIClient`]
//! (whose wire paths are hardcoded to `/v1/chat/completions`) is never
//! accidentally used against OpenRouter.
//!
//! # Authentication
//!
//! Set the `OPENROUTER_API_KEY` environment variable to a key obtained from
//! <https://openrouter.ai/keys>.  The constructor itself accepts a `&str` so
//! callers can pull the key from any source they prefer.
//!
//! # Example: chat with the MiniMax M3
//!
//! ```rust,no_run
//! use std::sync::Arc;
//!
//! use cloudllm::client_wrapper::{ClientWrapper, Message, Role};
//! use cloudllm::clients::openrouter::{Model, OpenRouterClient};
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let key = std::env::var("OPENROUTER_API_KEY")?;
//!     let client = OpenRouterClient::new_with_model_enum(&key, Model::MinimaxM3);
//!
//!     let reply = client
//!         .send_message(
//!             &[Message {
//!                 role: Role::User,
//!                 content: Arc::<str>::from("Name three real-world use cases for M3."),
//!                 tool_calls: vec![],
//!             }],
//!             None,
//!         )
//!         .await?;
//!     println!("OpenRouter reply: {}", reply.content);
//!     Ok(())
//! }
//! ```
//!
//! # Example: using an unlisted model via [`OpenRouterClient::new_with_model_str`]
//!
//! ```rust,no_run
//! use std::sync::Arc;
//!
//! use cloudllm::client_wrapper::{ClientWrapper, Message, Role};
//! use cloudllm::clients::openrouter::OpenRouterClient;
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let key = std::env::var("OPENROUTER_API_KEY")?;
//!     // Any `vendor/model` slug accepted by openrouter.ai works.
//!     let client = OpenRouterClient::new_with_model_str(&key, "openai/gpt-5.5");
//!
//!     let reply = client
//!         .send_message(
//!             &[Message {
//!                 role: Role::User,
//!                 content: Arc::<str>::from("What is Rust's ownership model?"),
//!                 tool_calls: vec![],
//!             }],
//!             None,
//!         )
//!         .await?;
//!     println!("{}", reply.content);
//!     Ok(())
//! }
//! ```
//!
//! # Notes
//!
//! - The `Model` enum below lists the top-50 most popular models on OpenRouter
//!   as of May 2026, plus [`Model::MinimaxM3`] (the M-series release CloudLLM
//!   is migrating towards because OpenAI costs are no longer sustainable).
//!   Use [`OpenRouterClient::new_with_model_str`] for anything not in the enum.
//! - OpenRouter's optional attribution headers (`HTTP-Referer`, `X-Title`)
//!   are not yet wired up in v1; add them in a follow-up if needed.

use crate::client_wrapper::{TokenUsage, ToolDefinition};
use crate::clients::common::{
    get_long_running_http_client, get_shared_http_client, http_retry_attempts,
    is_transient_llm_error, send_and_track, send_with_native_tools,
};
use crate::cloudllm::image_generation::{
    ImageData, ImageGenerationClient, ImageGenerationOptions, ImageGenerationResponse,
};
use crate::{ClientWrapper, Message, Role};
use async_trait::async_trait;
use openai_rust::chat;
use openai_rust2 as openai_rust;
use std::error::Error;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

/// Default OpenRouter base URL.  OpenRouter exposes its OpenAI-compatible API
/// under `/api/v1`, so the chat completions path we hand to `openai-rust2` is
/// `/api/v1/chat/completions` (not the plain `/v1/chat/completions` used by
/// vanilla OpenAI).
pub const OPENROUTER_DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";

/// Selected OpenRouter model IDs. Use [`OpenRouterClient::new_with_model_str`]
/// for any other slug in the provider catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum Model {
    /// `minimax/minimax-m3` – migration target.  Multimodal M3 release from
    /// MiniMax with a 1M-token context window.
    MinimaxM3,
    /// `tencent/hy3-preview` – Tencent's Mixture-of-Experts preview tuned for
    /// agentic workflows.
    TencentHy3Preview,
    /// `deepseek/deepseek-v4-flash-0731` – DeepSeek v4 Flash (2026-07-31 snapshot).
    /// Supports a **1M-token** context window on OpenRouter; raise agent/orchestration
    /// `with_max_tokens` accordingly (CloudLLM defaults to 128k).
    DeepSeekV4Flash,
    /// `anthropic/claude-opus-4.7` – Anthropic Opus 4.7.
    ClaudeOpus47,
    /// `anthropic/claude-sonnet-4.6` – Anthropic Sonnet 4.6.
    ClaudeSonnet46,
    /// `openrouter/owl-alpha` – OpenRouter's own alpha model.
    OpenRouterOwlAlpha,
    /// `xiaomi/mimo-v2.5` – Xiaomi MiMo v2.5.
    XiaomiMimoV25,
    /// `xiaomi/mimo-v2.5-pro` – Xiaomi MiMo v2.5 Pro.
    XiaomiMimoV25Pro,
    /// `xiaomi/mimo-v2.6-flash` – Xiaomi MiMo v2.6 Flash.
    XiaomiMimoV26Flash,
    /// `xiaomi/mimo-v2.6-pro` – Xiaomi MiMo v2.6 Pro.
    XiaomiMimoV26Pro,
    /// `xiaomi/mimo-v2.6-pro-ultraspeed` – Xiaomi MiMo v2.6 Pro UltraSpeed.
    XiaomiMimoV26ProUltraspeed,
    /// `deepseek/deepseek-v4-pro` – DeepSeek v4 Pro.
    DeepSeekV4Pro,
    /// `deepseek/deepseek-v3.2` – DeepSeek v3.2.
    DeepSeekV32,
    /// `google/gemini-3-flash-preview` – Google Gemini 3 Flash (preview).
    Gemini3FlashPreview,
    /// `nvidia/nemotron-3-super-120b-a12b` – NVIDIA Nemotron 3 Super 120B.
    NvidiaNemotron3Super120bA12b,
    /// `google/gemini-2.5-flash-lite` – Google Gemini 2.5 Flash Lite.
    Gemini25FlashLite,
    /// `google/gemini-2.5-flash` – Google Gemini 2.5 Flash.
    Gemini25Flash,
    /// `poolside/laguna-m.1` – Poolside Laguna M.1.
    PoolsideLagunaM1,
    /// `anthropic/claude-opus-4.6` – Anthropic Opus 4.6.
    ClaudeOpus46,
    /// `google/gemini-3.5-flash` – Google Gemini 3.5 Flash.
    Gemini35Flash,
    /// `minimax/minimax-m2.7` – MiniMax M2.7.
    MinimaxM27,
    /// `moonshotai/kimi-k2.6` – Moonshot Kimi K2.6.
    MoonshotKimiK26,
    /// `moonshotai/kimi-k2` – Moonshot Kimi K2.
    MoonshotKimiK2,
    /// `moonshotai/kimi-k2-0905` – Moonshot Kimi K2 September 5 snapshot.
    MoonshotKimiK20905,
    /// `moonshotai/kimi-k2-thinking` – Moonshot Kimi K2 Thinking.
    MoonshotKimiK2Thinking,
    /// `openai/gpt-4o-mini` – OpenAI GPT-4o mini via OpenRouter.
    GPT4oMini,
    /// `openai/gpt-5.5` – OpenAI GPT-5.5 via OpenRouter.
    GPT55,
    /// `anthropic/claude-opus-4.8` – Anthropic Opus 4.8.
    ClaudeOpus48,
    /// `openai/gpt-oss-120b` – OpenAI GPT-OSS 120B.
    GPTOSS120B,
    /// `google/gemini-3.1-flash-lite` – Google Gemini 3.1 Flash Lite.
    Gemini31FlashLite,
    /// `google/gemma-4-31b-it` – Google Gemma 4 31B IT.
    Gemma431BIt,
    /// `z-ai/glm-5.1` – Z-AI GLM 5.1.
    ZAiGlm51,
    /// `google/gemini-3.1-pro-preview` – Google Gemini 3.1 Pro preview.
    Gemini31ProPreview,
    /// `openai/gpt-5.4` – OpenAI GPT-5.4 via OpenRouter.
    GPT54,
    /// `qwen/qwen3-235b-a22b-2507` – Qwen 3 235B A22B (July 2025 snapshot).
    Qwen3235bA22b2507,
    /// `anthropic/claude-haiku-4.5` – Anthropic Haiku 4.5.
    ClaudeHaiku45,
    /// `google/gemma-4-26b-a4b-it` – Google Gemma 4 26B A4B IT.
    Gemma426bA4bIt,
    /// `stepfun/step-3.7-flash` – StepFun Step 3.7 Flash.
    StepfunStep37Flash,
    /// `google/gemini-3.1-flash-lite-preview` – Google Gemini 3.1 Flash Lite preview.
    Gemini31FlashLitePreview,
    /// `z-ai/glm-4.7` – Z-AI GLM 4.7.
    ZAiGlm47,
    /// `z-ai/glm-4.5` – Z-AI GLM 4.5.
    ZAiGlm45,
    /// `z-ai/glm-4.5v` – Z-AI GLM 4.5V vision model.
    ZAiGlm45V,
    /// `z-ai/glm-4.6` – Z-AI GLM 4.6.
    ZAiGlm46,
    /// `z-ai/glm-4.6v` – Z-AI GLM 4.6V vision model.
    ZAiGlm46V,
    /// `z-ai/glm-4.7-flash` – Z-AI GLM 4.7 Flash.
    ZAiGlm47Flash,
    /// `qwen/qwen3.6-plus` – Qwen 3.6 Plus.
    Qwen36Plus,
    /// `qwen/qwen3.7-max` – Qwen 3.7 Max.
    Qwen37Max,
    /// `qwen/qwen3.7-plus` – Qwen 3.7 Plus.
    Qwen37Plus,
    /// `minimax/minimax-m2.5` – MiniMax M2.5.
    MinimaxM25,
    /// `openai/gpt-5.4-mini` – OpenAI GPT-5.4 mini via OpenRouter.
    GPT54Mini,
    /// `openai/gpt-5-mini` – OpenAI GPT-5 mini via OpenRouter.
    GPT5Mini,
    /// `moonshotai/kimi-k2.5` – Moonshot Kimi K2.5.
    MoonshotKimiK25,
    /// `mistralai/mistral-nemo` – Mistral Nemo.
    MistralNemo,
    /// `z-ai/glm-5` – Z-AI GLM 5.
    ZAiGlm5,
    /// `z-ai/glm-5-turbo` – Z-AI GLM 5 Turbo.
    ZAiGlm5Turbo,
    /// `z-ai/glm-5.3` – Z-AI GLM 5.3.
    ZAiGlm53,
    /// `z-ai/glm-5.3-flash` – Z-AI GLM 5.3 Flash.
    ZAiGlm53Flash,
    /// `z-ai/glm-5.3-flashx` – Z-AI GLM 5.3 FlashX.
    ZAiGlm53FlashX,
    /// `z-ai/glm-5.3-prime` – Z-AI GLM 5.3 Prime.
    ZAiGlm53Prime,
    /// `z-ai/glm-5v-turbo` – Z-AI GLM 5V Turbo.
    ZAiGlm5VTurbo,
    /// `z-ai/glm-4.5-air` – Z-AI GLM 4.5 Air.
    ZAiGlm45Air,
    /// `qwen/qwen3-embedding-8b` – Qwen 3 Embedding 8B.
    Qwen3Embedding8B,
    /// `anthropic/claude-sonnet-4.5` – Anthropic Sonnet 4.5.
    ClaudeSonnet45,
    /// `qwen/qwen3.5-flash-02-23` – Qwen 3.5 Flash (Feb-23 snapshot).
    Qwen35Flash0223,
    /// `openai/gpt-5.4-nano` – OpenAI GPT-5.4 nano via OpenRouter.
    GPT54Nano,
    /// `openai/gpt-5.3-codex` – OpenAI GPT-5.3 Codex via OpenRouter.
    GPT53Codex,
    /// `poolside/laguna-xs.2` – Poolside Laguna XS.2.
    PoolsideLagunaXs2,
    /// `meta-llama/llama-3.1-8b-instruct` – Meta Llama 3.1 8B Instruct.
    Llama318bInstruct,
    /// `x-ai/grok-4.3` – xAI Grok 4.3 via OpenRouter.
    Grok43,
    /// `x-ai/grok-4.6` – xAI Grok 4.6 via OpenRouter.
    Grok46,
    /// `moonshotai/kimi-k3` – Moonshot Kimi K3.
    MoonshotKimiK3,
    /// `qwen/qwen3.8-max` – Qwen 3.8 Max.
    Qwen38Max,
    /// `qwen/qwen3.8-2.4t-a95b` – Qwen 3.8 2.4T A95B.
    Qwen3824TA95B,
    /// `qwen/qwen3.8-27b` – Qwen 3.8 27B.
    Qwen3827B,
    /// `qwen/qwen3.8-flash` – Qwen 3.8 Flash.
    Qwen38Flash,
    /// `qwen/qwen3.8-max-0902` – Qwen 3.8 Max (September 2 snapshot).
    Qwen38Max0902,
    /// `qwen/qwen3.8-max-prime` – Qwen 3.8 Max Prime.
    Qwen38MaxPrime,
    /// `qwen/qwen3.8-omni-flash` – Qwen 3.8 Omni Flash.
    Qwen38OmniFlash,
    /// `meta/muse-spark-1.2` – Meta Muse Spark 1.2.
    MetaMuseSpark12,
    /// `meta/muse-spark-1.3` – Meta Muse Spark 1.3.
    MetaMuseSpark13,
    /// `anthropic/claude-opus-5` – Anthropic Claude Opus 5.
    ClaudeOpus5,
    /// `anthropic/claude-opus-5.5` – Anthropic Claude Opus 5.5.
    ClaudeOpus55,
    /// `anthropic/claude-sonnet-5` – Anthropic Claude Sonnet 5.
    ClaudeSonnet5,
    /// `anthropic/claude-fable-5` – Anthropic Claude Fable 5.
    ClaudeFable5,
    /// `anthropic/claude-fable-5.1` – Anthropic Claude Fable 5.1.
    ClaudeFable51,
    /// `anthropic/claude-opus-5-fast` – Anthropic Claude Opus 5 (fast tier).
    ClaudeOpus5Fast,
    /// `anthropic/claude-opus-4.8-fast` – Anthropic Claude Opus 4.8 (fast tier).
    ClaudeOpus48Fast,
    /// `anthropic/claude-opus-4.7-fast` – Anthropic Claude Opus 4.7 (fast tier).
    ClaudeOpus47Fast,
    /// `deepseek/deepseek-v4-pro-0813` – DeepSeek V4 Pro GA snapshot (2026-08-13); 1M ctx.
    DeepSeekV4Pro0813,
    /// `deepseek/deepseek-v4-flash-latest` – rolling latest DeepSeek V4 Flash.
    DeepSeekV4FlashLatest,
    /// `deepseek/deepseek-v4.1-flash` – DeepSeek V4.1 Flash (1M-token context).
    DeepSeekV41Flash,
    /// `google/gemini-3.6-flash` – Gemini 3.6 Flash workhorse (Jul 2026); 1M ctx.
    Gemini36Flash,
    /// `google/gemini-3.5-flash-lite` – Gemini 3.5 Flash Lite.
    Gemini35FlashLite,
    /// `openai/gpt-5.6-sol` – OpenAI GPT-5.6 Sol flagship via OpenRouter.
    GPT56Sol,
    /// `openai/gpt-5.6-terra` – OpenAI GPT-5.6 Terra via OpenRouter.
    GPT56Terra,
    /// `openai/gpt-5.6-luna` – OpenAI GPT-5.6 Luna via OpenRouter.
    GPT56Luna,
    /// `openai/gpt-6-astra` – OpenAI GPT-6 Astra.
    GPT6Astra,
    /// `openai/gpt-6-astra-pro` – OpenAI GPT-6 Astra Pro.
    GPT6AstraPro,
    /// `openai/gpt-6-sol` – OpenAI GPT-6 Sol.
    GPT6Sol,
    /// `openai/gpt-6-sol-pro` – OpenAI GPT-6 Sol Pro.
    GPT6SolPro,
    /// `openai/gpt-6-luna` – OpenAI GPT-6 Luna.
    GPT6Luna,
    /// `openai/gpt-6-luna-pro` – OpenAI GPT-6 Luna Pro.
    GPT6LunaPro,
    /// `x-ai/grok-4.5` – SpaceXAI Grok 4.5 via OpenRouter.
    Grok45,
    /// `x-ai/grok-4.7` – xAI Grok 4.7.
    Grok47,
    /// `x-ai/grok-4.20` – xAI Grok 4.20.
    Grok420,
    /// `x-ai/grok-4.20-multi-agent` – xAI Grok 4.20 Multi-Agent.
    Grok420MultiAgent,
    /// `z-ai/glm-5.2` – Z.ai GLM 5.2 (open-weight coding/agentic).
    ZAiGlm52,
    /// `moonshotai/kimi-k2.7-code` – Moonshot Kimi K2.7 Code.
    KimiK27Code,
    /// `qwen/qwen3.7-flash` – Qwen 3.7 Flash.
    Qwen37Flash,
    /// `nvidia/nemotron-3.5-lightning` – NVIDIA Nemotron 3.5 Lightning.
    NvidiaNemotron35Lightning,
    /// `meta/muse-glimmer-30b` – Meta Muse Glimmer 30B (open-weight agentic).
    MetaMuseGlimmer30B,
    /// `bytedance-seed/seed-2.0-code` – ByteDance Seed 2.0 Code (Aug 2026).
    ByteDanceSeed20Code,
    /// `openai/gpt-6.3-astra`.
    GPT63Astra,
    /// `openai/gpt-6.2-sol`.
    GPT62Sol,
    /// `openai/gpt-6.1-terra`.
    GPT61Terra,
    /// `google/gemini-4-carbon`.
    Gemini4Carbon,
    /// `google/gemini-4-neon`.
    Gemini4Neon,
    /// `google/gemini-4-hydrogen`.
    Gemini4Hydrogen,
    /// `anthropic/claude-fable-5.2`.
    ClaudeFable52,
    /// `anthropic/claude-sonnet-5.5`.
    ClaudeSonnet55,
    /// `anthropic/claude-haiku-5.5`.
    ClaudeHaiku55,
    /// `openai/gpt-6.2-astra`.
    GPT62Astra,
    /// `openai/gpt-6.2-astra-pro`.
    GPT62AstraPro,
    /// `openai/gpt-6.2-sol-pro`.
    GPT62SolPro,
    /// `openai/gpt-6.1-terra-pro`.
    GPT61TerraPro,
    /// `openai/gpt-6.1-sol`.
    GPT61Sol,
    /// `openai/gpt-6.1-sol-pro`.
    GPT61SolPro,
    /// `qwen/qwen4-35b-a3b`.
    Qwen435BA3B,
    /// `qwen/qwen4-max`.
    Qwen4Max,
    /// `minimax/minimax-m4`.
    MinimaxM4,
    /// `z-ai/glm-5.4`.
    ZAiGlm54,
    /// `deepseek/deepseek-v4.1-flash-1017`.
    DeepSeekV41Flash1017,
}

/// Convert a [`Model`] variant into its OpenRouter `vendor/model` slug.
pub fn model_to_string(model: Model) -> String {
    match model {
        Model::GPT63Astra => "openai/gpt-6.3-astra".to_string(),
        Model::GPT62Sol => "openai/gpt-6.2-sol".to_string(),
        Model::GPT61Terra => "openai/gpt-6.1-terra".to_string(),
        Model::Gemini4Carbon => "google/gemini-4-carbon".to_string(),
        Model::Gemini4Neon => "google/gemini-4-neon".to_string(),
        Model::Gemini4Hydrogen => "google/gemini-4-hydrogen".to_string(),
        Model::ClaudeFable52 => "anthropic/claude-fable-5.2".to_string(),
        Model::ClaudeSonnet55 => "anthropic/claude-sonnet-5.5".to_string(),
        Model::ClaudeHaiku55 => "anthropic/claude-haiku-5.5".to_string(),
        Model::GPT62Astra => "openai/gpt-6.2-astra".to_string(),
        Model::GPT62AstraPro => "openai/gpt-6.2-astra-pro".to_string(),
        Model::GPT62SolPro => "openai/gpt-6.2-sol-pro".to_string(),
        Model::GPT61TerraPro => "openai/gpt-6.1-terra-pro".to_string(),
        Model::GPT61Sol => "openai/gpt-6.1-sol".to_string(),
        Model::GPT61SolPro => "openai/gpt-6.1-sol-pro".to_string(),
        Model::Qwen435BA3B => "qwen/qwen4-35b-a3b".to_string(),
        Model::Qwen4Max => "qwen/qwen4-max".to_string(),
        Model::MinimaxM4 => "minimax/minimax-m4".to_string(),
        Model::ZAiGlm54 => "z-ai/glm-5.4".to_string(),
        Model::DeepSeekV41Flash1017 => "deepseek/deepseek-v4.1-flash-1017".to_string(),
        Model::MinimaxM3 => "minimax/minimax-m3".to_string(),
        Model::TencentHy3Preview => "tencent/hy3-preview".to_string(),
        Model::DeepSeekV4Flash => "deepseek/deepseek-v4-flash-0731".to_string(),
        Model::ClaudeOpus47 => "anthropic/claude-opus-4.7".to_string(),
        Model::ClaudeSonnet46 => "anthropic/claude-sonnet-4.6".to_string(),
        Model::OpenRouterOwlAlpha => "openrouter/owl-alpha".to_string(),
        Model::XiaomiMimoV25 => "xiaomi/mimo-v2.5".to_string(),
        Model::XiaomiMimoV25Pro => "xiaomi/mimo-v2.5-pro".to_string(),
        Model::XiaomiMimoV26Flash => "xiaomi/mimo-v2.6-flash".to_string(),
        Model::XiaomiMimoV26Pro => "xiaomi/mimo-v2.6-pro".to_string(),
        Model::XiaomiMimoV26ProUltraspeed => "xiaomi/mimo-v2.6-pro-ultraspeed".to_string(),
        Model::DeepSeekV4Pro => "deepseek/deepseek-v4-pro".to_string(),
        Model::DeepSeekV32 => "deepseek/deepseek-v3.2".to_string(),
        Model::Gemini3FlashPreview => "google/gemini-3-flash-preview".to_string(),
        Model::NvidiaNemotron3Super120bA12b => "nvidia/nemotron-3-super-120b-a12b".to_string(),
        Model::Gemini25FlashLite => "google/gemini-2.5-flash-lite".to_string(),
        Model::Gemini25Flash => "google/gemini-2.5-flash".to_string(),
        Model::PoolsideLagunaM1 => "poolside/laguna-m.1".to_string(),
        Model::ClaudeOpus46 => "anthropic/claude-opus-4.6".to_string(),
        Model::Gemini35Flash => "google/gemini-3.5-flash".to_string(),
        Model::MinimaxM27 => "minimax/minimax-m2.7".to_string(),
        Model::MoonshotKimiK26 => "moonshotai/kimi-k2.6".to_string(),
        Model::MoonshotKimiK2 => "moonshotai/kimi-k2".to_string(),
        Model::MoonshotKimiK20905 => "moonshotai/kimi-k2-0905".to_string(),
        Model::MoonshotKimiK2Thinking => "moonshotai/kimi-k2-thinking".to_string(),
        Model::GPT4oMini => "openai/gpt-4o-mini".to_string(),
        Model::GPT55 => "openai/gpt-5.5".to_string(),
        Model::ClaudeOpus48 => "anthropic/claude-opus-4.8".to_string(),
        Model::GPTOSS120B => "openai/gpt-oss-120b".to_string(),
        Model::Gemini31FlashLite => "google/gemini-3.1-flash-lite".to_string(),
        Model::Gemma431BIt => "google/gemma-4-31b-it".to_string(),
        Model::ZAiGlm51 => "z-ai/glm-5.1".to_string(),
        Model::Gemini31ProPreview => "google/gemini-3.1-pro-preview".to_string(),
        Model::GPT54 => "openai/gpt-5.4".to_string(),
        Model::Qwen3235bA22b2507 => "qwen/qwen3-235b-a22b-2507".to_string(),
        Model::ClaudeHaiku45 => "anthropic/claude-haiku-4.5".to_string(),
        Model::Gemma426bA4bIt => "google/gemma-4-26b-a4b-it".to_string(),
        Model::StepfunStep37Flash => "stepfun/step-3.7-flash".to_string(),
        Model::Gemini31FlashLitePreview => "google/gemini-3.1-flash-lite-preview".to_string(),
        Model::ZAiGlm47 => "z-ai/glm-4.7".to_string(),
        Model::ZAiGlm45 => "z-ai/glm-4.5".to_string(),
        Model::ZAiGlm45V => "z-ai/glm-4.5v".to_string(),
        Model::ZAiGlm46 => "z-ai/glm-4.6".to_string(),
        Model::ZAiGlm46V => "z-ai/glm-4.6v".to_string(),
        Model::ZAiGlm47Flash => "z-ai/glm-4.7-flash".to_string(),
        Model::Qwen36Plus => "qwen/qwen3.6-plus".to_string(),
        Model::Qwen37Max => "qwen/qwen3.7-max".to_string(),
        Model::Qwen37Plus => "qwen/qwen3.7-plus".to_string(),
        Model::MinimaxM25 => "minimax/minimax-m2.5".to_string(),
        Model::GPT54Mini => "openai/gpt-5.4-mini".to_string(),
        Model::GPT5Mini => "openai/gpt-5-mini".to_string(),
        Model::MoonshotKimiK25 => "moonshotai/kimi-k2.5".to_string(),
        Model::MistralNemo => "mistralai/mistral-nemo".to_string(),
        Model::ZAiGlm5 => "z-ai/glm-5".to_string(),
        Model::ZAiGlm5Turbo => "z-ai/glm-5-turbo".to_string(),
        Model::ZAiGlm53 => "z-ai/glm-5.3".to_string(),
        Model::ZAiGlm53Flash => "z-ai/glm-5.3-flash".to_string(),
        Model::ZAiGlm53FlashX => "z-ai/glm-5.3-flashx".to_string(),
        Model::ZAiGlm53Prime => "z-ai/glm-5.3-prime".to_string(),
        Model::ZAiGlm5VTurbo => "z-ai/glm-5v-turbo".to_string(),
        Model::ZAiGlm45Air => "z-ai/glm-4.5-air".to_string(),
        Model::Qwen3Embedding8B => "qwen/qwen3-embedding-8b".to_string(),
        Model::ClaudeSonnet45 => "anthropic/claude-sonnet-4.5".to_string(),
        Model::Qwen35Flash0223 => "qwen/qwen3.5-flash-02-23".to_string(),
        Model::GPT54Nano => "openai/gpt-5.4-nano".to_string(),
        Model::GPT53Codex => "openai/gpt-5.3-codex".to_string(),
        Model::PoolsideLagunaXs2 => "poolside/laguna-xs.2".to_string(),
        Model::Llama318bInstruct => "meta-llama/llama-3.1-8b-instruct".to_string(),
        Model::Grok43 => "x-ai/grok-4.3".to_string(),
        Model::Grok46 => "x-ai/grok-4.6".to_string(),
        Model::MoonshotKimiK3 => "moonshotai/kimi-k3".to_string(),
        Model::Qwen38Max => "qwen/qwen3.8-max".to_string(),
        Model::Qwen3824TA95B => "qwen/qwen3.8-2.4t-a95b".to_string(),
        Model::Qwen3827B => "qwen/qwen3.8-27b".to_string(),
        Model::Qwen38Flash => "qwen/qwen3.8-flash".to_string(),
        Model::Qwen38Max0902 => "qwen/qwen3.8-max-0902".to_string(),
        Model::Qwen38MaxPrime => "qwen/qwen3.8-max-prime".to_string(),
        Model::Qwen38OmniFlash => "qwen/qwen3.8-omni-flash".to_string(),
        Model::MetaMuseSpark12 => "meta/muse-spark-1.2".to_string(),
        Model::MetaMuseSpark13 => "meta/muse-spark-1.3".to_string(),
        Model::ClaudeOpus5 => "anthropic/claude-opus-5".to_string(),
        Model::ClaudeOpus55 => "anthropic/claude-opus-5.5".to_string(),
        Model::ClaudeSonnet5 => "anthropic/claude-sonnet-5".to_string(),
        Model::ClaudeFable5 => "anthropic/claude-fable-5".to_string(),
        Model::ClaudeFable51 => "anthropic/claude-fable-5.1".to_string(),
        Model::ClaudeOpus5Fast => "anthropic/claude-opus-5-fast".to_string(),
        Model::ClaudeOpus48Fast => "anthropic/claude-opus-4.8-fast".to_string(),
        Model::ClaudeOpus47Fast => "anthropic/claude-opus-4.7-fast".to_string(),
        Model::DeepSeekV4Pro0813 => "deepseek/deepseek-v4-pro-0813".to_string(),
        Model::DeepSeekV4FlashLatest => "deepseek/deepseek-v4-flash-latest".to_string(),
        Model::DeepSeekV41Flash => "deepseek/deepseek-v4.1-flash".to_string(),
        Model::Gemini36Flash => "google/gemini-3.6-flash".to_string(),
        Model::Gemini35FlashLite => "google/gemini-3.5-flash-lite".to_string(),
        Model::GPT56Sol => "openai/gpt-5.6-sol".to_string(),
        Model::GPT56Terra => "openai/gpt-5.6-terra".to_string(),
        Model::GPT56Luna => "openai/gpt-5.6-luna".to_string(),
        Model::GPT6Astra => "openai/gpt-6-astra".to_string(),
        Model::GPT6AstraPro => "openai/gpt-6-astra-pro".to_string(),
        Model::GPT6Sol => "openai/gpt-6-sol".to_string(),
        Model::GPT6SolPro => "openai/gpt-6-sol-pro".to_string(),
        Model::GPT6Luna => "openai/gpt-6-luna".to_string(),
        Model::GPT6LunaPro => "openai/gpt-6-luna-pro".to_string(),
        Model::Grok45 => "x-ai/grok-4.5".to_string(),
        Model::Grok47 => "x-ai/grok-4.7".to_string(),
        Model::Grok420 => "x-ai/grok-4.20".to_string(),
        Model::Grok420MultiAgent => "x-ai/grok-4.20-multi-agent".to_string(),
        Model::ZAiGlm52 => "z-ai/glm-5.2".to_string(),
        Model::KimiK27Code => "moonshotai/kimi-k2.7-code".to_string(),
        Model::Qwen37Flash => "qwen/qwen3.7-flash".to_string(),
        Model::NvidiaNemotron35Lightning => "nvidia/nemotron-3.5-lightning".to_string(),
        Model::MetaMuseGlimmer30B => "meta/muse-glimmer-30b".to_string(),
        Model::ByteDanceSeed20Code => "bytedance-seed/seed-2.0-code".to_string(),
    }
}

/// OpenRouter client wrapper.  Holds its own [`openai_rust2::Client`] pointed at
/// the OpenRouter base URL so the wire path can be `/api/v1/chat/completions`
/// (vanilla OpenAI uses `/v1/chat/completions`).
pub struct OpenRouterClient {
    /// Underlying SDK client pointing at the OpenRouter REST endpoint.
    client: openai_rust::Client,
    /// Selected model slug, e.g. `"minimax/minimax-m3"`.
    model: String,
    /// Storage for the token usage returned by the most recent request.
    token_usage: Mutex<Option<TokenUsage>>,
    /// API key, kept for raw-`reqwest` calls (tool calling, future attribution headers).
    api_key: String,
    /// Normalized base URL, e.g. `"https://openrouter.ai/api/v1"` (no trailing slash).
    base_url: String,
    /// Optional OpenRouter reasoning effort sent on non-streaming requests.
    reasoning_effort: Option<String>,
}

impl OpenRouterClient {
    /// Construct a client from an API key and a strongly typed [`Model`].
    pub fn new_with_model_enum(secret_key: &str, model: Model) -> Self {
        Self::new_with_model_str(secret_key, &model_to_string(model))
    }

    /// Construct a client from an API key and an explicit OpenRouter model
    /// slug (e.g. `"minimax/minimax-m3"` or `"openai/gpt-5.5"`).
    ///
    /// Use this constructor for models that are not in the [`Model`] enum —
    /// OpenRouter adds new entries regularly and we cannot keep the enum
    /// perfectly in sync.
    pub fn new_with_model_str(secret_key: &str, model_name: &str) -> Self {
        Self::new_with_base_url_and_reasoning_effort(
            secret_key,
            model_name,
            OPENROUTER_DEFAULT_BASE_URL,
            crate::clients::sse_stream::reasoning_effort_from_env().as_deref(),
        )
    }

    /// Construct an OpenRouter client with an explicit reasoning effort.
    ///
    /// This is useful for applications that require structured output from a
    /// thinking model. OpenRouter may return `message.content: null` when the
    /// model spends its completion on reasoning, so callers converting content
    /// to JSON should normally pass `Some("none")`.
    pub fn new_with_model_str_and_reasoning_effort(
        secret_key: &str,
        model_name: &str,
        reasoning_effort: Option<&str>,
    ) -> Self {
        Self::new_with_base_url_and_reasoning_effort(
            secret_key,
            model_name,
            OPENROUTER_DEFAULT_BASE_URL,
            reasoning_effort,
        )
    }

    /// Construct a client targeting a custom OpenAI-compatible base URL.
    ///
    /// `base_url` should not have a trailing slash
    /// (e.g. `"https://openrouter.ai/api/v1"`).  Useful for self-hosted
    /// OpenRouter-compatible gateways.
    pub fn new_with_base_url(secret_key: &str, model_name: &str, base_url: &str) -> Self {
        Self::new_with_base_url_and_reasoning_effort(
            secret_key,
            model_name,
            base_url,
            crate::clients::sse_stream::reasoning_effort_from_env().as_deref(),
        )
    }

    /// Construct a client targeting a custom OpenAI-compatible base URL with
    /// an explicit reasoning effort.
    pub fn new_with_base_url_and_reasoning_effort(
        secret_key: &str,
        model_name: &str,
        base_url: &str,
        reasoning_effort: Option<&str>,
    ) -> Self {
        let base_url_normalized = base_url.trim_end_matches('/');
        OpenRouterClient {
            client: openai_rust::Client::new_with_client_and_base_url(
                secret_key,
                get_shared_http_client().clone(),
                &format!("{}/", base_url_normalized),
            ),
            model: model_name.to_string(),
            token_usage: Mutex::new(None),
            api_key: secret_key.to_string(),
            base_url: base_url_normalized.to_string(),
            reasoning_effort: reasoning_effort.map(str::to_owned),
        }
    }

    /// Return the configured non-streaming reasoning effort, if any.
    pub fn reasoning_effort(&self) -> Option<&str> {
        self.reasoning_effort.as_deref()
    }

    /// Convenience wrapper around [`OpenRouterClient::new_with_base_url`] for
    /// strongly typed models.
    pub fn new_with_base_url_and_model_enum(
        secret_key: &str,
        model: Model,
        base_url: &str,
    ) -> Self {
        Self::new_with_base_url(secret_key, &model_to_string(model), base_url)
    }
}

#[async_trait]
impl ClientWrapper for OpenRouterClient {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn provider_name(&self) -> &str {
        "OpenRouter"
    }

    /// Send a chat completion, routing to native tool calling when `tools` is non-empty.
    ///
    /// When `tools` is `Some` and non-empty the request is forwarded to
    /// [`send_with_native_tools`]
    /// (OpenRouter advertises native tool-calling support on the models
    /// exposed here).  Otherwise the standard Chat Completions endpoint is
    /// used with the OpenRouter-specific path.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use std::sync::Arc;
    /// use cloudllm::client_wrapper::{ClientWrapper, Message, Role};
    /// use cloudllm::clients::openrouter::{Model, OpenRouterClient};
    ///
    /// # #[tokio::main]
    /// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let client = OpenRouterClient::new_with_model_enum(
    ///     &std::env::var("OPENROUTER_API_KEY")?,
    ///     Model::MinimaxM3,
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
        if let Some(tool_defs) = tools.filter(|t| !t.is_empty()) {
            return send_with_native_tools(
                &self.base_url,
                &self.api_key,
                &self.model,
                messages,
                tool_defs,
                get_shared_http_client(),
                &self.token_usage,
            )
            .await
            .map_err(|e| {
                if log::log_enabled!(log::Level::Error) {
                    log::error!("OpenRouterClient::send_message (native tools): {}", e);
                }
                e
            });
        }

        if self.reasoning_effort.is_some() {
            return send_message_with_reasoning(self, messages).await;
        }

        let mut formatted_messages = Vec::with_capacity(messages.len());
        for msg in messages {
            formatted_messages.push(chat::Message {
                role: match &msg.role {
                    Role::System => "system".to_owned(),
                    Role::User => "user".to_owned(),
                    Role::Assistant => "assistant".to_owned(),
                    Role::Tool { .. } => "tool".to_owned(),
                },
                content: msg.content.to_string(),
            });
        }

        let result = send_and_track(
            &self.client,
            &self.model,
            formatted_messages,
            Some("/api/v1/chat/completions".to_string()),
            &self.token_usage,
            None,
        )
        .await;

        match result {
            Ok(content) => Ok(Message {
                role: Role::Assistant,
                content: Arc::from(content.as_str()),
                tool_calls: vec![],
            }),
            Err(e) => {
                if log::log_enabled!(log::Level::Error) {
                    log::error!("OpenRouterClient::send_message: API Error: {}", e);
                }
                Err(e)
            }
        }
    }

    /// Live SSE stream against OpenRouter's Chat Completions endpoint.
    ///
    /// Yields tokens as they arrive (including `delta.reasoning` /
    /// `reasoning_content` traces) instead of buffering the full completion.
    fn send_message_stream<'a>(
        &'a self,
        messages: &'a [Message],
        tools: Option<&[ToolDefinition]>,
    ) -> crate::client_wrapper::MessageStreamFuture<'a> {
        crate::clients::sse_stream::open_chat_completions_stream(
            &self.base_url,
            &self.api_key,
            &self.model,
            messages,
            tools,
            &[
                ("HTTP-Referer", "https://github.com/CloudLLM-ai/cloudllm"),
                ("X-Title", "CloudLLM"),
            ],
        )
    }

    fn usage_slot(&self) -> Option<&Mutex<Option<TokenUsage>>> {
        Some(&self.token_usage)
    }
}

async fn send_message_with_reasoning(
    client: &OpenRouterClient,
    messages: &[Message],
) -> Result<Message, Box<dyn Error>> {
    let body = build_openrouter_body(
        ClientWrapper::model_name(client),
        messages,
        client.reasoning_effort.as_deref().unwrap_or("none"),
    );
    let url = format!("{}/chat/completions", client.base_url);
    let http = get_long_running_http_client();
    let retries = http_retry_attempts();
    let mut attempt = 0;

    let text = loop {
        let result = http
            .post(&url)
            .bearer_auth(&client.api_key)
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await;
        match result {
            Ok(response) => {
                let status = response.status();
                let text = match crate::clients::common::read_body_text(
                    response,
                    crate::clients::common::MAX_RESPONSE_BODY_BYTES,
                )
                .await
                {
                    Ok(text) => text,
                    Err(source) => {
                        let error = format!(
                            "OpenRouter HTTP {} body read failed: {}",
                            status,
                            error_with_sources(&source)
                        );
                        if attempt < retries && is_transient_llm_error(&error) {
                            attempt += 1;
                            tokio::time::sleep(Duration::from_secs(
                                2u64.saturating_pow(attempt).min(16),
                            ))
                            .await;
                            continue;
                        }
                        return Err(error.into());
                    }
                };
                if status.is_success() {
                    break text;
                }
                let error = format!("OpenRouter HTTP {} body={}", status, text);
                if attempt < retries && is_transient_llm_error(&error) {
                    attempt += 1;
                    tokio::time::sleep(Duration::from_secs(2u64.saturating_pow(attempt).min(16)))
                        .await;
                    continue;
                }
                return Err(error.into());
            }
            Err(error) => {
                let message = error.to_string();
                if attempt < retries && is_transient_llm_error(&message) {
                    attempt += 1;
                    tokio::time::sleep(Duration::from_secs(2u64.saturating_pow(attempt).min(16)))
                        .await;
                    continue;
                }
                return Err(error.into());
            }
        }
    };

    let response: serde_json::Value = serde_json::from_str(&text)?;
    let content = extract_openrouter_content(&response)?;
    if let Some(usage) = response.get("usage") {
        *client.token_usage.lock().await = Some(TokenUsage {
            input_tokens: usage
                .get("prompt_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            output_tokens: usage
                .get("completion_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            total_tokens: usage
                .get("total_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
        });
    }
    Ok(Message {
        role: Role::Assistant,
        content: std::sync::Arc::from(content.as_str()),
        tool_calls: vec![],
    })
}

fn error_with_sources(error: &dyn Error) -> String {
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    message
}

/// Build a non-streaming OpenRouter Chat Completions request body.
pub fn build_openrouter_body(
    model: &str,
    messages: &[Message],
    reasoning_effort: &str,
) -> serde_json::Value {
    let mut body = crate::clients::sse_stream::chat_completions_body(model, messages, None);
    body["reasoning"] = serde_json::json!({ "effort": reasoning_effort });
    body
}

/// Extract assistant text from an OpenRouter Chat Completions response.
pub fn extract_openrouter_content(body: &serde_json::Value) -> Result<String, String> {
    let choice = body
        .get("choices")
        .and_then(|value| value.as_array())
        .and_then(|choices| choices.first())
        .ok_or_else(|| "OpenRouter response had no choices".to_string())?;
    let message = choice
        .get("message")
        .ok_or_else(|| "OpenRouter response choice had no message".to_string())?;
    match message.get("content") {
        Some(serde_json::Value::String(content)) if !content.trim().is_empty() => {
            Ok(content.clone())
        }
        Some(serde_json::Value::Null) | None => Err(format!(
            "OpenRouter returned null content (finish_reason={}, reasoning_present={})",
            choice
                .get("finish_reason")
                .and_then(|value| value.as_str())
                .unwrap_or("?"),
            message
                .get("reasoning")
                .is_some_and(|value| !value.is_null())
        )),
        Some(serde_json::Value::String(_)) => Err("OpenRouter returned empty content".to_string()),
        Some(value) => Err(format!("OpenRouter content had unexpected type: {}", value)),
    }
}

/// Default OpenRouter model for [`ImageGenerationClient`] when the factory
/// ([`crate::cloudllm::new_image_generation_client`]) is given no model.
pub const OPENROUTER_DEFAULT_IMAGE_MODEL: &str = "google/gemini-3.1-flash-lite-image";

/// Build the OpenRouter Chat Completions body that asks an image model
/// (any slug whose output modalities include `image`) for one image.
///
/// OpenRouter has no `/images/generations` endpoint: image models are called
/// through `/chat/completions` with `modalities: ["image", "text"]`, and the
/// aspect ratio goes in `image_config`. `usage.include` makes the response
/// carry the exact cost, which [`ImageGenerationClient::generate_image`] logs.
pub fn build_openrouter_image_body(
    model: &str,
    prompt: &str,
    aspect_ratio: Option<&str>,
) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": model,
        "messages": [{ "role": "user", "content": prompt }],
        "modalities": ["image", "text"],
        "usage": { "include": true },
    });
    if let Some(ratio) = aspect_ratio.map(str::trim).filter(|r| !r.is_empty()) {
        body["image_config"] = serde_json::json!({ "aspect_ratio": ratio });
    }
    body
}

/// Extract the generated images from an OpenRouter image response.
///
/// Images arrive as `choices[0].message.images[].image_url.url`, normally a
/// `data:image/...;base64,` URI (returned in [`ImageData::b64_json`], prefix
/// included, the same convention as the Gemini client) and occasionally a
/// plain `https` URL (returned in [`ImageData::url`]). A response with no
/// image is an error that quotes the model's text, which is where models
/// explain a refusal.
pub fn extract_openrouter_images(body: &serde_json::Value) -> Result<Vec<ImageData>, String> {
    if let Some(error) = body.get("error") {
        return Err(format!("OpenRouter image API error: {}", error));
    }
    let message = body
        .get("choices")
        .and_then(|value| value.as_array())
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .ok_or_else(|| "OpenRouter image response had no choices".to_string())?;
    let images: Vec<ImageData> = message
        .get("images")
        .and_then(|value| value.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.pointer("/image_url/url").and_then(|u| u.as_str()))
                .filter(|url| !url.is_empty())
                .map(|url| {
                    if url.starts_with("data:") {
                        ImageData {
                            url: None,
                            b64_json: Some(url.to_string()),
                        }
                    } else {
                        ImageData {
                            url: Some(url.to_string()),
                            b64_json: None,
                        }
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    if images.is_empty() {
        let text: String = message
            .get("content")
            .and_then(|value| value.as_str())
            .unwrap_or("")
            .chars()
            .take(300)
            .collect();
        return Err(format!(
            "OpenRouter returned no image (finish_reason={}): {}",
            body.pointer("/choices/0/finish_reason")
                .and_then(|value| value.as_str())
                .unwrap_or("?"),
            text
        ));
    }
    Ok(images)
}

#[async_trait]
impl ImageGenerationClient for OpenRouterClient {
    /// Generate images with the client's model (an OpenRouter image model
    /// such as `google/gemini-3.1-flash-lite-image`).
    ///
    /// Honors `aspect_ratio` and `num_images` (one request per image, at most
    /// 10). `response_format` and `quality` are ignored: OpenRouter returns
    /// base64 data URIs and has no quality tiers.
    async fn generate_image(
        &self,
        prompt: &str,
        options: ImageGenerationOptions,
    ) -> Result<ImageGenerationResponse, Box<dyn Error + Send + Sync>> {
        let n = options.num_images.unwrap_or(1).clamp(1, 10);
        let body =
            build_openrouter_image_body(&self.model, prompt, options.aspect_ratio.as_deref());
        let url = format!("{}/chat/completions", self.base_url);
        let http = get_long_running_http_client();
        let mut images = Vec::new();

        for _ in 0..n {
            log::info!(
                "OpenRouter image request: model={}, prompt_len={}, aspect_ratio={:?}",
                self.model,
                prompt.len(),
                options.aspect_ratio,
            );
            let response = http
                .post(&url)
                .header("Authorization", format!("Bearer {}", self.api_key))
                .json(&body)
                .send()
                .await?;
            let status = response.status();
            let text = crate::clients::common::read_body_text(
                response,
                crate::clients::common::MAX_RESPONSE_BODY_BYTES,
            )
            .await?;
            if !status.is_success() {
                let summary: String = text.chars().take(500).collect();
                return Err(
                    format!("OpenRouter image API error (HTTP {}): {}", status, summary).into(),
                );
            }
            let json: serde_json::Value = serde_json::from_str(&text)?;
            log::info!(
                "OpenRouter image response: model={}, cost={}, image_tokens={}",
                self.model,
                json.pointer("/usage/cost")
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "?".to_string()),
                json.pointer("/usage/completion_tokens_details/image_tokens")
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "?".to_string()),
            );
            images.extend(extract_openrouter_images(&json)?);
        }

        Ok(ImageGenerationResponse {
            images,
            revised_prompt: None,
        })
    }

    fn model_name(&self) -> &str {
        &self.model
    }
}

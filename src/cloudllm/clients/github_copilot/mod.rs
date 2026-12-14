//! GitHub Copilot as a CloudLLM provider: sign in with a GitHub account and
//! use the models a Copilot plan includes.
//!
//! A Copilot subscription gives access to models from several vendors (GPT,
//! Claude, Gemini and others) behind one OpenAI-compatible API. The first step
//! is a GitHub OAuth token: the user signs in once with GitHub's device flow
//! ([`GitHubDeviceFlow`]). CloudLLM shows a short code, the user types it at
//! <https://github.com/login/device>, and GitHub hands back a long-lived token
//! you can store.
//!
//! The second step trades that token for a short-lived Copilot session token
//! ([`CopilotTokenProvider`]), which also names the API host for the account.
//! The provider caches the session token and trades again before it expires.
//!
//! [`CopilotClient`] then speaks Copilot's OpenAI-compatible Chat Completions
//! API as an ordinary [`ClientWrapper`](crate::client_wrapper::ClientWrapper),
//! so it works anywhere another CloudLLM client does: in an
//! [`LLMSession`](crate::LLMSession), an [`Agent`](crate::Agent), or an
//! orchestration.
//!
//! # Which apps may use Copilot
//!
//! GitHub only issues Copilot session tokens to OAuth apps it has approved for
//! Copilot. Any app can complete the device-flow sign-in, but for an app
//! GitHub has not approved, the trade in step two fails with
//! [`CopilotAuthError::CopilotNotAvailable`] (HTTP 403, with a note about
//! GitHub's Terms of Service).
//!
//! CloudLLM's own app ([`GitHubDeviceFlow::cloudllm`]) is **not approved
//! yet**: as of November 2026 it signs users in, but Copilot refuses it. To use
//! Copilot today, pass the client ID of an app GitHub has approved to
//! [`GitHubDeviceFlow::new`], and the headers GitHub expects for it to
//! [`CopilotIdentity`]. Only use an app ID and headers you are entitled to
//! use: posing as another vendor's app breaks GitHub's terms.
//!
//! # Modules
//!
//! - [`client`]: [`CopilotClient`] and [`list_models`].
//! - [`device_flow`]: the GitHub OAuth device-flow login.
//! - [`session_token`]: session tokens and the [`CopilotIdentity`] headers.
//! - [`error`]: [`CopilotAuthError`], shared by every step.

pub mod client;
pub mod device_flow;
pub mod error;
pub mod session_token;

pub use client::{
    list_models, CopilotClient, CopilotModel, CopilotModelCapabilities, CopilotModelSupports,
};
pub use device_flow::{
    DeviceCode, GitHubDeviceFlow, GitHubOAuthToken, PollOutcome, CLOUDLLM_GITHUB_CLIENT_ID,
    DEFAULT_SCOPE, GITHUB_DEFAULT_BASE_URL,
};
pub use error::CopilotAuthError;
pub use session_token::{
    CopilotIdentity, CopilotSessionToken, CopilotTokenProvider, COPILOT_DEFAULT_API_BASE_URL,
    DEFAULT_REFRESH_MARGIN, GITHUB_API_DEFAULT_BASE_URL,
};

/// Token exchanges and the model catalog return small JSON documents.
/// Preserve transport errors separately from invalid provider responses.
async fn read_json_text(response: reqwest::Response) -> Result<String, CopilotAuthError> {
    use crate::clients::common::{read_body_text, BodyReadError, MAX_ERROR_BODY_BYTES};
    let status = response.status();
    let limit = if status.is_success() {
        4 * 1024 * 1024
    } else {
        MAX_ERROR_BODY_BYTES
    };
    read_body_text(response, limit)
        .await
        .map_err(|error| match error {
            BodyReadError::Transport(err) => err.into(),
            BodyReadError::TooLarge { .. } if !status.is_success() => {
                CopilotAuthError::http_status(status.as_u16(), "<truncated>")
            }
            BodyReadError::TooLarge { .. } => CopilotAuthError::InvalidResponse(error.to_string()),
        })
}

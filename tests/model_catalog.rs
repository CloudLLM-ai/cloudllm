//! Offline wire-ID checks. These exercise the public constructors without credentials.
use cloudllm::client_wrapper::ClientWrapper;

#[test]
fn openai_model_ids() {
    use cloudllm::clients::openai::{Model, OpenAIClient};
    for (model, id) in [
        (Model::GPT63Astra, "gpt-6.3-astra"),
        (Model::GPT62Sol, "gpt-6.2-sol"),
        (Model::GPT61Terra, "gpt-6.1-terra"),
    ] {
        assert_eq!(
            OpenAIClient::new_with_model_enum("test", model).model_name(),
            id
        );
    }
}

#[test]
fn claude_model_ids() {
    use cloudllm::clients::claude::{ClaudeClient, Model};
    for (model, id) in [
        (Model::ClaudeFable52, "claude-fable-5-2"),
        (Model::ClaudeSonnet55, "claude-sonnet-5-5"),
        (Model::ClaudeHaiku55, "claude-haiku-5-5"),
    ] {
        assert_eq!(
            ClaudeClient::new_with_model_enum("test", model).model_name(),
            id
        );
    }
}

#[test]
fn gemini_model_ids() {
    use cloudllm::clients::gemini::{GeminiClient, Model};
    for (model, id) in [
        (Model::Gemini4Carbon, "gemini-4-carbon"),
        (Model::Gemini4Neon, "gemini-4-neon"),
        (Model::Gemini4Hydrogen, "gemini-4-hydrogen"),
    ] {
        assert_eq!(
            GeminiClient::new_with_model_enum("test", model).model_name(),
            id
        );
    }
}

#[test]
fn grok_model_ids() {
    use cloudllm::clients::grok::{GrokClient, Model};
    for (model, id) in [
        (Model::Grok420Reasoning, "grok-4.20-reasoning"),
        (Model::Grok420ReasoningLatest, "grok-4.20-reasoning-latest"),
    ] {
        assert_eq!(
            GrokClient::new_with_model_enum("test", model).model_name(),
            id
        );
    }
}

use cloudllm::clients::openrouter::{Model, OpenRouterClient};

fn openrouter_cases() -> [(Model, &'static str); 20] {
    [
        (Model::GPT63Astra, "openai/gpt-6.3-astra"),
        (Model::GPT62Sol, "openai/gpt-6.2-sol"),
        (Model::GPT61Terra, "openai/gpt-6.1-terra"),
        (Model::Gemini4Carbon, "google/gemini-4-carbon"),
        (Model::Gemini4Neon, "google/gemini-4-neon"),
        (Model::Gemini4Hydrogen, "google/gemini-4-hydrogen"),
        (Model::ClaudeFable52, "anthropic/claude-fable-5.2"),
        (Model::ClaudeSonnet55, "anthropic/claude-sonnet-5.5"),
        (Model::ClaudeHaiku55, "anthropic/claude-haiku-5.5"),
        (Model::GPT62Astra, "openai/gpt-6.2-astra"),
        (Model::GPT62AstraPro, "openai/gpt-6.2-astra-pro"),
        (Model::GPT62SolPro, "openai/gpt-6.2-sol-pro"),
        (Model::GPT61TerraPro, "openai/gpt-6.1-terra-pro"),
        (Model::GPT61Sol, "openai/gpt-6.1-sol"),
        (Model::GPT61SolPro, "openai/gpt-6.1-sol-pro"),
        (Model::Qwen435BA3B, "qwen/qwen4-35b-a3b"),
        (Model::Qwen4Max, "qwen/qwen4-max"),
        (Model::MinimaxM4, "minimax/minimax-m4"),
        (Model::ZAiGlm54, "z-ai/glm-5.4"),
        (
            Model::DeepSeekV41Flash1017,
            "deepseek/deepseek-v4.1-flash-1017",
        ),
    ]
}

#[test]
fn openrouter_model_ids() {
    for (model, id) in openrouter_cases() {
        assert_eq!(
            OpenRouterClient::new_with_model_enum("test", model).model_name(),
            id
        );
    }
}

/// Independent release check. Only fetches public metadata, never runs inference.
#[tokio::test]
#[ignore = "requires the public OpenRouter catalog"]
async fn live_openrouter_catalog() -> Result<(), Box<dyn std::error::Error>> {
    let catalog: serde_json::Value = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()?
        .get("https://openrouter.ai/api/v1/models")
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let models = catalog["data"].as_array().expect("missing model catalog");
    for (model, _) in openrouter_cases() {
        let client = OpenRouterClient::new_with_model_enum("test", model);
        let id = client.model_name();
        assert!(
            models.iter().any(|item| item["id"] == id),
            "missing model {}",
            id
        );
    }
    Ok(())
}

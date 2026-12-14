//! [fal.ai](https://fal.ai) text-to-image client for
//! [`ImageGenerationProvider::Fal`](crate::cloudllm::ImageGenerationProvider::Fal).
//!
//! fal.ai is a hosted inference service that bills per generated image (per megapixel). This
//! client calls a model's **synchronous** endpoint, `POST https://fal.run/<model id>`, with
//! `Authorization: Key <FAL_KEY>`. The default model is `fal-ai/flux-2/klein/4b`.
//! Any fal text-to-image model that takes
//! `prompt`, `image_size`, `num_images` and `output_format` and answers with
//! `images[].url` works by passing its id to
//! [`new_image_generation_client_with_model`](crate::cloudllm::new_image_generation_client_with_model).
//!
//! Get a key at <https://fal.ai/dashboard/keys>.

use crate::clients::common::{
    get_long_running_http_client, read_body_text, BodyReadError, MAX_RESPONSE_BODY_BYTES,
};
use crate::cloudllm::image_generation::{
    ImageData, ImageGenerationClient, ImageGenerationOptions, ImageGenerationResponse,
};
use async_trait::async_trait;
use std::error::Error;

/// Model used when the factory is given none.
pub const FAL_DEFAULT_IMAGE_MODEL: &str = "fal-ai/flux-2/klein/4b";

/// Base URL of fal's synchronous endpoints.
pub const FAL_DEFAULT_BASE_URL: &str = "https://fal.run";

/// Most images fal returns for one request.
const FAL_MAX_IMAGES_PER_REQUEST: u32 = 4;

/// A fal.ai image client bound to one model.
#[derive(Clone)]
pub struct FalClient {
    api_key: String,
    model: String,
    base_url: String,
}

impl std::fmt::Debug for FalClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Proxy URLs may also contain credentials.
        f.debug_struct("FalClient")
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl FalClient {
    /// A client for `model` (a fal endpoint id such as `fal-ai/flux-2/klein/4b`).
    pub fn new_with_model_str(api_key: &str, model: &str) -> Self {
        Self {
            api_key: api_key.to_string(),
            model: model
                .trim_matches(|c: char| c == '/' || c.is_whitespace())
                .to_string(),
            base_url: FAL_DEFAULT_BASE_URL.to_string(),
        }
    }

    fn error_summary(&self, message: &str) -> String {
        // A proxy may echo its own query credentials in the response.
        if self.base_url.contains(['?', '@']) {
            return "<redacted>".into();
        }
        if self.api_key.is_empty() {
            return message.chars().take(500).collect();
        }
        message
            .replace(&self.api_key, "<key>")
            .chars()
            .take(500)
            .collect()
    }

    /// Points the client at another base URL (a proxy or a test server).
    pub fn with_base_url(mut self, base_url: &str) -> Self {
        self.base_url = base_url.trim_end_matches('/').to_string();
        self
    }
}

/// Maps `"16:9"`-style ratios to fal's `image_size`: a named preset when there is one, else a
/// custom `{width, height}` of about one megapixel (multiples of 16). `None` or garbage gives
/// `landscape_16_9`, the cover shape.
pub fn fal_image_size(aspect_ratio: Option<&str>) -> serde_json::Value {
    let ratio = aspect_ratio.map(str::trim).unwrap_or("");
    let preset = match ratio {
        "1:1" => Some("square_hd"),
        "4:3" => Some("landscape_4_3"),
        "16:9" | "" => Some("landscape_16_9"),
        "3:4" => Some("portrait_4_3"),
        "9:16" => Some("portrait_16_9"),
        _ => None,
    };
    if let Some(p) = preset {
        return serde_json::json!(p);
    }
    let parsed = ratio.split_once(':').and_then(|(w, h)| {
        let (w, h) = (w.trim().parse::<f64>().ok()?, h.trim().parse::<f64>().ok()?);
        (w > 0.0 && h > 0.0 && (w / h) > 0.2 && (w / h) < 5.0).then_some(w / h)
    });
    match parsed {
        Some(r) => {
            let area = 1_048_576.0_f64;
            let round16 = |v: f64| ((v / 16.0).round().max(1.0) as u32) * 16;
            serde_json::json!({ "width": round16((area * r).sqrt()), "height": round16((area / r).sqrt()) })
        }
        None => serde_json::json!("landscape_16_9"),
    }
}

/// The JSON body for one request of `n` images (`1..=4`). `b64` asks fal for data URIs
/// (`sync_mode`) instead of hosted URLs.
pub fn build_fal_image_body(
    prompt: &str,
    aspect_ratio: Option<&str>,
    n: u32,
    b64: bool,
) -> serde_json::Value {
    serde_json::json!({
        "prompt": prompt,
        "image_size": fal_image_size(aspect_ratio),
        "num_images": n.clamp(1, FAL_MAX_IMAGES_PER_REQUEST),
        "output_format": "jpeg",
        "enable_safety_checker": true,
        "sync_mode": b64,
    })
}

/// Extracts `images[].url` from a fal response. A `data:` URI goes to [`ImageData::b64_json`]
/// (prefix included, like the Gemini and OpenRouter clients), anything else to
/// [`ImageData::url`]. An image flagged in `has_nsfw_concepts` is an error: fal returns those
/// as black frames.
pub fn extract_fal_images(body: &serde_json::Value) -> Result<Vec<ImageData>, String> {
    if let Some(detail) = body.get("detail") {
        return Err(format!("fal.ai image API error: {}", detail));
    }
    let images = body
        .get("images")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "fal.ai response has no `images` array".to_string())?;
    let flags = body.get("has_nsfw_concepts").and_then(|v| v.as_array());
    let mut out = Vec::new();
    for (i, img) in images.iter().enumerate() {
        let url = img.get("url").and_then(|v| v.as_str()).unwrap_or("").trim();
        if url.is_empty() {
            continue;
        }
        if flags.and_then(|f| f.get(i)).and_then(|v| v.as_bool()) == Some(true) {
            return Err(
                "fal.ai safety checker blocked the image (returned a black frame)".to_string(),
            );
        }
        if url.starts_with("data:") {
            out.push(ImageData {
                url: None,
                b64_json: Some(url.to_string()),
            });
        } else {
            out.push(ImageData {
                url: Some(url.to_string()),
                b64_json: None,
            });
        }
    }
    if out.is_empty() {
        return Err("fal.ai returned no image".to_string());
    }
    Ok(out)
}

#[async_trait]
impl ImageGenerationClient for FalClient {
    /// Generates images with the client's model. Honors `aspect_ratio`, `num_images` (up to 10:
    /// one request per 4) and `response_format` (`"b64_json"` returns data URIs). `quality` is
    /// ignored: fal models have no quality tiers.
    async fn generate_image(
        &self,
        prompt: &str,
        options: ImageGenerationOptions,
    ) -> Result<ImageGenerationResponse, Box<dyn Error + Send + Sync>> {
        if self.model.is_empty() {
            return Err("fal.ai image generation needs a model id".into());
        }
        let wanted = options.num_images.unwrap_or(1).clamp(1, 10);
        let b64 = options.response_format.as_deref() == Some("b64_json");
        let url = format!("{}/{}", self.base_url, self.model);
        let http = get_long_running_http_client();
        let mut images: Vec<ImageData> = Vec::new();

        while (images.len() as u32) < wanted {
            let n = (wanted - images.len() as u32).min(FAL_MAX_IMAGES_PER_REQUEST);
            let body = build_fal_image_body(prompt, options.aspect_ratio.as_deref(), n, b64);
            log::info!(
                "fal.ai image request: model={}, prompt_len={}, aspect_ratio={:?}, n={}",
                self.model,
                prompt.len(),
                options.aspect_ratio,
                n
            );
            let response = http
                .post(&url)
                .header("Authorization", format!("Key {}", self.api_key))
                .json(&body)
                .send()
                .await
                .map_err(reqwest::Error::without_url)?;
            let status = response.status();
            let text = read_body_text(response, MAX_RESPONSE_BODY_BYTES)
                .await
                .map_err(|error| match error {
                    BodyReadError::Transport(e) => BodyReadError::Transport(e.without_url()),
                    other => other,
                })?;
            if !status.is_success() {
                let summary = self.error_summary(&text);
                return Err(
                    format!("fal.ai image API error (HTTP {}): {}", status, summary).into(),
                );
            }
            let json: serde_json::Value = serde_json::from_str(&text)?;
            images.extend(extract_fal_images(&json).map_err(|e| self.error_summary(&e))?);
        }
        images.truncate(wanted as usize);
        Ok(ImageGenerationResponse {
            images,
            revised_prompt: None,
        })
    }

    fn model_name(&self) -> &str {
        &self.model
    }
}

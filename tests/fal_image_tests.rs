// fal.ai image generation (ImageGenerationProvider::Fal). Offline tests cover the request body,
// aspect-ratio mapping, response parsing and the factory. The live test needs FAL_KEY (skipped
// when unset) and incurs a generation charge.

use cloudllm::clients::fal::{
    build_fal_image_body, extract_fal_images, fal_image_size, FAL_DEFAULT_IMAGE_MODEL,
};
use cloudllm::cloudllm::image_generation::ImageGenerationOptions;
use cloudllm::cloudllm::{
    new_image_generation_client, new_image_generation_client_from_str,
    new_image_generation_client_with_model, ImageGenerationProvider,
};
use serde_json::json;
use std::str::FromStr;

#[test]
fn ratios_map_to_presets_or_a_one_megapixel_custom_size() {
    assert_eq!(fal_image_size(Some("16:9")), json!("landscape_16_9"));
    assert_eq!(fal_image_size(None), json!("landscape_16_9"));
    assert_eq!(fal_image_size(Some("1:1")), json!("square_hd"));
    assert_eq!(fal_image_size(Some("9:16")), json!("portrait_16_9"));
    let custom = fal_image_size(Some("21:9"));
    let (w, h) = (
        custom["width"].as_u64().unwrap(),
        custom["height"].as_u64().unwrap(),
    );
    assert_eq!((w % 16, h % 16), (0, 0));
    assert!((w * h) as f64 > 900_000.0 && ((w * h) as f64) < 1_200_000.0);
    assert!(w > h);
    assert_eq!(fal_image_size(Some("banana")), json!("landscape_16_9"));
    assert_eq!(fal_image_size(Some("100:1")), json!("landscape_16_9"));
}

#[test]
fn body_has_the_fields_fal_expects() {
    let b = build_fal_image_body("a cat", Some("4:3"), 9, false);
    assert_eq!(b["prompt"], "a cat");
    assert_eq!(b["image_size"], "landscape_4_3");
    assert_eq!(b["num_images"], 4, "clamped to fal's maximum per request");
    assert_eq!(b["output_format"], "jpeg");
    assert_eq!(b["enable_safety_checker"], true);
    assert_eq!(b["sync_mode"], false);
    assert_eq!(build_fal_image_body("p", None, 0, true)["num_images"], 1);
    assert_eq!(build_fal_image_body("p", None, 1, true)["sync_mode"], true);
}

#[test]
fn extracts_urls_and_data_uris() {
    let body = json!({"images": [
        {"url": "https://v3.fal.media/files/a.jpg", "width": 1024, "height": 576},
        {"url": "data:image/jpeg;base64,/9j/4AAQ"},
        {"url": ""}
    ], "has_nsfw_concepts": [false, false, false], "seed": 1, "timings": {}, "prompt": "x"});
    let imgs = extract_fal_images(&body).unwrap();
    assert_eq!(imgs.len(), 2);
    assert_eq!(
        imgs[0].url.as_deref(),
        Some("https://v3.fal.media/files/a.jpg")
    );
    assert!(imgs[0].b64_json.is_none());
    assert_eq!(
        imgs[1].b64_json.as_deref(),
        Some("data:image/jpeg;base64,/9j/4AAQ")
    );
}

#[test]
fn errors_are_reported_not_swallowed() {
    assert!(extract_fal_images(&json!({"detail": "Invalid key"}))
        .unwrap_err()
        .contains("Invalid key"));
    assert!(extract_fal_images(&json!({"nope": 1})).is_err());
    assert!(extract_fal_images(&json!({"images": []})).is_err());
    let blocked = json!({"images": [{"url": "https://x/y.jpg"}], "has_nsfw_concepts": [true]});
    assert!(extract_fal_images(&blocked).unwrap_err().contains("safety"));
}

#[test]
fn provider_parses_and_the_factory_builds_a_client() {
    assert_eq!(
        ImageGenerationProvider::from_str("FAL").unwrap(),
        ImageGenerationProvider::Fal
    );
    assert_eq!(ImageGenerationProvider::Fal.as_str(), "fal");
    assert_eq!(ImageGenerationProvider::Fal.display_name(), "fal.ai");
    let c = new_image_generation_client(ImageGenerationProvider::Fal, "k").unwrap();
    assert_eq!(FAL_DEFAULT_IMAGE_MODEL, "fal-ai/flux-2/klein/4b");
    assert_eq!(c.model_name(), FAL_DEFAULT_IMAGE_MODEL);
    let c = new_image_generation_client_with_model(
        ImageGenerationProvider::Fal,
        "k",
        " /fal-ai/flux/schnell/ ",
    )
    .unwrap();
    assert_eq!(c.model_name(), "fal-ai/flux/schnell");
    assert!(
        new_image_generation_client_with_model(ImageGenerationProvider::Fal, "k", " ").is_err()
    );
    assert!(new_image_generation_client_from_str("fal", "k").is_ok());
    assert!(new_image_generation_client_from_str("nope", "k")
        .err()
        .unwrap()
        .contains("fal"));
}

#[tokio::test]
async fn live_generates_one_cover() {
    let Ok(key) = std::env::var("FAL_KEY") else {
        eprintln!("FAL_KEY not set: skipping the live fal.ai test");
        return;
    };
    let client = new_image_generation_client(ImageGenerationProvider::Fal, &key).unwrap();
    let r = client
        .generate_image(
            "A bitcoin coin on a newspaper front page, editorial illustration",
            ImageGenerationOptions {
                aspect_ratio: Some("16:9".into()),
                ..Default::default()
            },
        )
        .await
        .expect("fal.ai generation failed");
    assert_eq!(r.images.len(), 1);
    assert!(r.images[0]
        .url
        .as_deref()
        .is_some_and(|u| u.starts_with("https://")));
}

#[test]
fn debug_omits_api_key_and_proxy_credentials() {
    let client = cloudllm::clients::fal::FalClient::new_with_model_str(
        "test-secret",
        FAL_DEFAULT_IMAGE_MODEL,
    )
    .with_base_url("https://proxy.invalid/?key=proxy-secret");
    let debug = format!("{client:?}");
    assert!(debug.contains(FAL_DEFAULT_IMAGE_MODEL));
    assert!(!debug.contains("secret"));
    assert!(
        new_image_generation_client_with_model(ImageGenerationProvider::Fal, "k", " /// ").is_err()
    );
}

#[tokio::test]
async fn direct_client_normalizes_endpoints_and_omits_proxy_url_from_errors() {
    use cloudllm::clients::fal::FalClient;
    use cloudllm::cloudllm::ImageGenerationClient;
    let client = FalClient::new_with_model_str("", " / /fal-ai/x/ / ")
        .with_base_url("bad-scheme://proxy.invalid/?key=proxy-secret");
    assert_eq!(client.model_name(), "fal-ai/x");
    let err = client
        .generate_image("test", Default::default())
        .await
        .unwrap_err();
    assert!(!format!("{err:?} {err}").contains("proxy-secret"));
    let empty = FalClient::new_with_model_str("", "/ /");
    assert!(empty
        .generate_image("test", Default::default())
        .await
        .unwrap_err()
        .to_string()
        .contains("model id"));
}

//! Security regression tests for `McpClientProtocol` against hostile servers.

#![cfg(feature = "server")]

use axum::http::{header, StatusCode};
use axum::response::IntoResponse;
use axum::routing::post;
use axum::Router;
use mcp::{McpClientProtocol, ToolProtocol};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

async fn serve(app: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await });
    format!("http://{addr}")
}

#[tokio::test]
async fn client_rejects_oversized_tool_list_response() {
    // ~600 KiB of valid JSON: parses fine unless the client caps the body.
    let big = format!(
        "{{\"tools\":[{{\"name\":\"t\",\"description\":\"{}\",\"parameters\":[],\"protocol_metadata\":{{}}}}]}}",
        "A".repeat(600 * 1024)
    );
    let app = Router::new().route(
        "/tools/list",
        post(move || {
            let big = big.clone();
            async move { ([(header::CONTENT_TYPE, "application/json")], big) }
        }),
    );
    let endpoint = serve(app).await;
    let client = McpClientProtocol::new(endpoint).with_max_response_bytes(64 * 1024);
    let err = client.list_tools().await.unwrap_err().to_string();
    assert!(err.contains("exceeds"), "unexpected error: {err}");
}

#[tokio::test]
async fn client_rejects_oversized_chunked_response_without_content_length() {
    let app = Router::new().route(
        "/tools/execute",
        post(|| async {
            let chunks = (0..64).map(|_| Ok::<_, std::io::Error>(vec![b' '; 4096]));
            let body = axum::body::Body::from_stream(futures::stream::iter(chunks));
            ([(header::CONTENT_TYPE, "application/json")], body)
        }),
    );
    let endpoint = serve(app).await;
    let client = McpClientProtocol::new(endpoint).with_max_response_bytes(16 * 1024);
    let err = client
        .execute("x", serde_json::json!({}))
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("exceeds"), "unexpected error: {err}");
}

#[tokio::test]
async fn client_does_not_follow_redirects() {
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_target = hits.clone();
    let target = Router::new().route(
        "/internal",
        post(move || {
            let hits = hits_target.clone();
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                (StatusCode::OK, "{\"tools\":[]}")
            }
        }),
    );
    let target_url = serve(target).await;

    let location = format!("{target_url}/internal");
    let redirector = Router::new().route(
        "/tools/list",
        post(move || {
            let location = location.clone();
            async move {
                (
                    StatusCode::TEMPORARY_REDIRECT,
                    [(header::LOCATION, location)],
                )
                    .into_response()
            }
        }),
    );
    let endpoint = serve(redirector).await;
    let client = McpClientProtocol::new(endpoint);
    assert!(client.list_tools().await.is_err());
    assert_eq!(hits.load(Ordering::SeqCst), 0, "client followed a redirect");
}

async fn counting_discovery() -> (McpClientProtocol, Arc<AtomicUsize>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let calls = Arc::clone(&hits);
    let app = Router::new().route("/tools/list", post(move || {
        let n = calls.fetch_add(1, Ordering::SeqCst);
        async move { axum::Json(serde_json::json!({"tools": [{
            "name": format!("version-{n}"), "description": "", "parameters": [], "protocol_metadata": {}
        }]})) }
    }));
    (McpClientProtocol::new(serve(app).await), hits)
}

#[tokio::test]
async fn concurrent_discovery_shares_one_request_per_generation() {
    let (mut client, hits) = counting_discovery().await;
    for generation in 0..2 {
        let results = futures::future::join_all((0..20).map(|_| client.list_tools())).await;
        for tools in results {
            assert_eq!(tools.unwrap()[0].name, format!("version-{generation}"));
        }
        assert_eq!(hits.load(Ordering::SeqCst), generation + 1);
        client.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn zero_ttl_fetches_fresh_metadata_every_time() {
    let (client, hits) = counting_discovery().await;
    let client = client.with_cache_ttl(0);
    client.list_tools().await.unwrap();
    client.list_tools().await.unwrap();
    assert_eq!(hits.load(Ordering::SeqCst), 2);
}

#[derive(Default)]
struct CallEvents(std::sync::Mutex<Vec<&'static str>>);

#[async_trait::async_trait]
impl mcp::McpEventHandler for CallEvents {
    async fn on_mcp_event(&self, event: &mcp::McpEvent) {
        self.0.lock().unwrap().push(match event {
            mcp::McpEvent::RemoteToolCallStarted { .. } => "start",
            mcp::McpEvent::ToolError { .. } => "error",
            mcp::McpEvent::RemoteToolCallCompleted { .. } => "complete",
            _ => "other",
        });
    }
}

#[tokio::test]
async fn every_tool_response_emits_one_terminal_event() {
    for (body, expected) in [
        ("{".to_owned(), "error"),
        (r#"{"result":{}}"#.to_owned(), "error"),
        (" ".repeat(1024), "error"),
        (
            serde_json::json!({"result":mcp::ToolResult::success(serde_json::json!(42))})
                .to_string(),
            "complete",
        ),
        (
            serde_json::to_string(&mcp::ToolResult::failure("failed".into())).unwrap(),
            "complete",
        ),
    ] {
        let events = Arc::new(CallEvents::default());
        let app = Router::new().route(
            "/tools/execute",
            post(move || {
                let body = body.clone();
                async move { body }
            }),
        );
        let client = McpClientProtocol::new(serve(app).await)
            .with_max_response_bytes(512)
            .with_event_handler(events.clone());
        let result = client.execute("x", serde_json::json!({})).await;
        assert_eq!(result.is_ok(), expected == "complete");
        assert_eq!(*events.0.lock().unwrap(), ["start", expected]);
    }
}

#[derive(Default)]
struct PausedDiscovery {
    entered: tokio::sync::Notify,
    resume: tokio::sync::Notify,
    hits: AtomicUsize,
}

#[async_trait::async_trait]
impl mcp::McpEventHandler for PausedDiscovery {
    async fn on_mcp_event(&self, event: &mcp::McpEvent) {
        match event {
            mcp::McpEvent::ToolsDiscovered { .. } => {
                self.entered.notify_one();
                self.resume.notified().await;
            }
            mcp::McpEvent::CacheHit { .. } => {
                self.hits.fetch_add(1, Ordering::SeqCst);
            }
            _ => {}
        }
    }
}

#[tokio::test]
async fn concurrent_readers_can_use_discovery_before_observer_finishes() {
    let (client, requests) = counting_discovery().await;
    let events = Arc::new(PausedDiscovery::default());
    let client = Arc::new(client.with_event_handler(events.clone()));
    let first = client.clone();
    let task = tokio::spawn(async move { first.list_tools().await });
    events.entered.notified().await;
    let tools = tokio::time::timeout(std::time::Duration::from_secs(2), client.list_tools())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(events.hits.load(Ordering::SeqCst), 0);
    events.resume.notify_one();
    assert_eq!(task.await.unwrap().unwrap()[0].name, tools[0].name);
    client.list_tools().await.unwrap();
    assert_eq!(events.hits.load(Ordering::SeqCst), 1);
    assert_eq!(requests.load(Ordering::SeqCst), 1);
}

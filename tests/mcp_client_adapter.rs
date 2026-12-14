//! Verify that the public CloudLLM adapter forwards limits and lifecycle events.
use cloudllm::tool_protocol::ToolProtocol;
use cloudllm::tool_protocols::McpClientProtocol;
use cloudllm::{EventHandler, McpEvent};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Default)]
struct Observer(Mutex<Vec<&'static str>>);

#[async_trait::async_trait]
impl EventHandler for Observer {
    async fn on_mcp_event(&self, event: &McpEvent) {
        self.0.lock().unwrap().push(match event {
            McpEvent::ToolsDiscovered { .. } => "discover",
            McpEvent::ConnectionInitialized { .. } => "init",
            McpEvent::CacheHit { .. } => "hit",
            McpEvent::RemoteToolCallStarted { .. } => "start",
            McpEvent::ToolError { .. } => "error",
            McpEvent::ConnectionClosed { .. } => "close",
            _ => "other",
        });
    }
}

#[tokio::test]
async fn cloudllm_forwards_discovery_and_capped_call_errors() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        for body in ["[]", "a response longer than the configured cap"] {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut bytes = [0; 4096];
            assert!(stream.read(&mut bytes).await.unwrap() > 0);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        }
    });
    let observer = Arc::new(Observer::default());
    let mut client = McpClientProtocol::new(endpoint)
        .with_max_response_bytes(16)
        .with_timeout(3)
        .with_cache_ttl(30)
        .with_event_handler(observer.clone());
    client.initialize().await.unwrap();
    assert!(client.list_tools().await.unwrap().is_empty());
    let error = client
        .execute("example", serde_json::json!({}))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("16 byte limit"));
    client.shutdown().await.unwrap();
    server.await.unwrap();
    assert_eq!(
        *observer.0.lock().unwrap(),
        ["discover", "init", "hit", "start", "error", "close"]
    );
}

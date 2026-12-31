use async_trait::async_trait;
use cloudllm::client_wrapper::{
    ClientWrapper, Message, NativeToolCall, Role, TokenUsage, ToolDefinition,
};
use cloudllm::tool_protocol::{ToolMetadata, ToolRegistry, ToolResult};
use cloudllm::tool_protocols::CustomToolProtocol;
use cloudllm::Agent;
use mentisdb::{MentisDb, ThoughtType};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::RwLock;

struct MockClient {
    response: String,
}

#[async_trait]
impl ClientWrapper for MockClient {
    async fn send_message(
        &self,
        _messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<Message, Box<dyn std::error::Error>> {
        Ok(Message {
            role: Role::Assistant,
            content: Arc::from(self.response.as_str()),
            tool_calls: vec![],
        })
    }

    fn model_name(&self) -> &str {
        "mock"
    }

    fn provider_name(&self) -> &str {
        "mock"
    }

    async fn get_last_usage(&self) -> Option<TokenUsage> {
        None
    }
}

#[test]
fn test_agent_fork() {
    let client: Arc<dyn ClientWrapper> = Arc::new(MockClient {
        response: "test".to_string(),
    });

    let agent = Agent::new("original", "Original Agent", client)
        .with_expertise("Testing")
        .with_personality("Friendly")
        .with_metadata("key", "value");

    let forked = agent.fork();

    // Identity is cloned
    assert_eq!(forked.id, "original");
    assert_eq!(forked.name, "Original Agent");
    assert_eq!(forked.expertise, Some("Testing".to_string()));
    assert_eq!(forked.personality, Some("Friendly".to_string()));
    assert_eq!(forked.metadata.get("key"), Some(&"value".to_string()));
}

#[tokio::test]
async fn test_agent_runtime_tool_mutation() {
    let client: Arc<dyn ClientWrapper> = Arc::new(MockClient {
        response: "test".to_string(),
    });

    let protocol = Arc::new(CustomToolProtocol::new());
    protocol
        .register_tool(
            ToolMetadata::new("test_tool", "A test tool"),
            Arc::new(|_params| {
                Ok(cloudllm::tool_protocol::ToolResult::success(
                    serde_json::json!({"ok": true}),
                ))
            }),
        )
        .await;

    let agent = Agent::new("agent1", "Agent", client);

    // Initially empty
    let tools = agent.list_tools().await;
    assert!(tools.is_empty());

    // Add protocol
    agent.add_protocol("custom", protocol).await.unwrap();
    let tools = agent.list_tools().await;
    assert_eq!(tools, vec!["test_tool"]);

    // Remove protocol
    agent.remove_protocol("custom").await;
    let tools = agent.list_tools().await;
    assert!(tools.is_empty());
}

#[tokio::test]
async fn test_agent_with_mentisdb() {
    let dir = std::env::temp_dir().join(format!("cloudllm_agent_tc_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let chain = MentisDb::open_with_key(&dir, "agent1").unwrap();
    let chain = Arc::new(RwLock::new(chain));

    let client: Arc<dyn ClientWrapper> = Arc::new(MockClient {
        response: "test".to_string(),
    });

    let agent = Agent::new("agent1", "Agent", client).with_mentisdb(chain.clone());

    // Commit thoughts
    agent
        .commit(ThoughtType::Finding, "Found something")
        .await
        .unwrap();
    agent
        .commit(ThoughtType::Decision, "Decided to proceed")
        .await
        .unwrap();

    // Retrieve thoughts
    let entries = agent.thought_entries().await.unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].content, "Found something");
    assert_eq!(entries[1].thought_type, ThoughtType::Decision);

    let _ = std::fs::remove_dir_all(&dir);
}

struct MultiToolMockClient {
    requests: Mutex<Vec<Vec<Message>>>,
}

#[async_trait]
impl ClientWrapper for MultiToolMockClient {
    async fn send_message(
        &self,
        messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<Message, Box<dyn std::error::Error>> {
        let mut requests = self.requests.lock().unwrap();
        requests.push(messages.to_vec());

        match requests.len() {
            1 => Ok(Message {
                role: Role::Assistant,
                content: Arc::from(""),
                tool_calls: vec![
                    NativeToolCall {
                        id: "call_one".to_string(),
                        name: "tool_one".to_string(),
                        arguments: json!({ "value": "alpha" }),
                    },
                    NativeToolCall {
                        id: "call_two".to_string(),
                        name: "tool_two".to_string(),
                        arguments: json!({ "value": "beta" }),
                    },
                ],
            }),
            2 => Ok(Message {
                role: Role::Assistant,
                content: Arc::from("both tools handled"),
                tool_calls: vec![],
            }),
            n => panic!("unexpected mock call count: {}", n),
        }
    }

    fn model_name(&self) -> &str {
        "mock-native-tools"
    }

    fn provider_name(&self) -> &str {
        "mock"
    }

    async fn get_last_usage(&self) -> Option<TokenUsage> {
        None
    }
}

#[tokio::test]
async fn test_agent_send_handles_multiple_native_tool_calls() {
    let client = Arc::new(MultiToolMockClient {
        requests: Mutex::new(Vec::new()),
    });

    let protocol = Arc::new(CustomToolProtocol::new());
    protocol
        .register_tool(
            ToolMetadata::new("tool_one", "Returns the first mock result"),
            Arc::new(|params| {
                let value = params["value"].as_str().unwrap_or_default().to_string();
                Ok(ToolResult::success(
                    json!({ "tool": "tool_one", "value": value }),
                ))
            }),
        )
        .await;
    protocol
        .register_tool(
            ToolMetadata::new("tool_two", "Returns the second mock result"),
            Arc::new(|params| {
                let value = params["value"].as_str().unwrap_or_default().to_string();
                Ok(ToolResult::success(
                    json!({ "tool": "tool_two", "value": value }),
                ))
            }),
        )
        .await;

    let mut registry = ToolRegistry::new(protocol);
    registry.discover_tools_from_primary().await.unwrap();

    let mut agent = Agent::new(
        "agent-native-tools",
        "Native Tool Agent",
        client.clone() as Arc<dyn ClientWrapper>,
    )
    .with_tools(registry);

    let response = agent.send("Run both tools.").await.unwrap();
    assert_eq!(response.content, "both tools handled");

    let requests = client.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);

    let second_request = &requests[1];
    assert!(matches!(second_request[0].role, Role::System));
    assert!(matches!(second_request[1].role, Role::User));
    assert!(matches!(second_request[2].role, Role::Assistant));
    assert_eq!(second_request[2].tool_calls.len(), 2);

    match &second_request[3].role {
        Role::Tool { call_id } => assert_eq!(call_id, "call_one"),
        other => panic!("expected first tool response, got {:?}", other),
    }
    match &second_request[4].role {
        Role::Tool { call_id } => assert_eq!(call_id, "call_two"),
        other => panic!("expected second tool response, got {:?}", other),
    }
}

#[test]
fn agent_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Agent>();
}

#[test]
fn test_agent_creation() {
    use cloudllm::clients::openai::OpenAIClient;

    let agent = Agent::new(
        "test-agent",
        "Test Agent",
        Arc::new(OpenAIClient::new_with_model_string("test-key", "gpt-4o")),
    );

    assert_eq!(agent.id, "test-agent");
    assert_eq!(agent.name, "Test Agent");
    assert!(agent.expertise.is_none());
    assert!(agent.personality.is_none());
}

#[test]
fn test_agent_builder_pattern() {
    use cloudllm::clients::openai::OpenAIClient;

    let agent = Agent::new(
        "analyst",
        "Technical Analyst",
        Arc::new(OpenAIClient::new_with_model_string("test-key", "gpt-4o")),
    )
    .with_expertise("Cloud Architecture")
    .with_personality("Direct and analytical")
    .with_metadata("department", "Engineering");

    assert_eq!(agent.expertise, Some("Cloud Architecture".to_string()));
    assert_eq!(agent.personality, Some("Direct and analytical".to_string()));
    assert_eq!(
        agent.metadata.get("department"),
        Some(&"Engineering".to_string())
    );
}

struct MidStreamFailClient {
    usage: tokio::sync::Mutex<Option<TokenUsage>>,
    send_user_counts: tokio::sync::Mutex<Vec<usize>>,
}

impl MidStreamFailClient {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            usage: tokio::sync::Mutex::new(None),
            send_user_counts: tokio::sync::Mutex::new(Vec::new()),
        })
    }
}

#[async_trait]
impl ClientWrapper for MidStreamFailClient {
    async fn send_message(
        &self,
        messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<Message, Box<dyn std::error::Error>> {
        let users = messages
            .iter()
            .filter(|m| matches!(m.role, Role::User))
            .count();
        self.send_user_counts.lock().await.push(users);
        *self.usage.lock().await = Some(TokenUsage {
            input_tokens: 2,
            output_tokens: 2,
            total_tokens: 4,
        });
        Ok(Message {
            role: Role::Assistant,
            content: Arc::from("fallback-ok"),
            tool_calls: vec![],
        })
    }

    fn send_message_stream<'a>(
        &'a self,
        _messages: &'a [Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> cloudllm::client_wrapper::MessageStreamFuture<'a> {
        Box::pin(async {
            let s = futures_util::stream::iter(vec![Err(Box::new(std::io::Error::other(
                "mid-stream",
            ))
                as Box<dyn std::error::Error + Send + Sync>)]);
            Ok(Some(
                Box::pin(s) as cloudllm::client_wrapper::MessageChunkStream
            ))
        })
    }

    fn model_name(&self) -> &str {
        "mock"
    }

    fn provider_name(&self) -> &str {
        "mock"
    }

    fn usage_slot(&self) -> Option<&tokio::sync::Mutex<Option<TokenUsage>>> {
        Some(&self.usage)
    }
}

/// Mid-stream failure must roll back the optimistic user turn before the
/// blocking fallback re-injects it — otherwise history has two user msgs.
#[tokio::test]
async fn mid_stream_error_does_not_double_inject_user() {
    let client = MidStreamFailClient::new();
    let mut agent = Agent::new("a", "A", client.clone());
    let reply = agent.send("hello").await.expect("fallback should succeed");
    assert_eq!(reply.content, "fallback-ok");
    let counts = client.send_user_counts.lock().await.clone();
    assert_eq!(
        counts,
        vec![1],
        "blocking fallback saw one user message, not two"
    );
}

struct CapToolMockClient {
    batch_sizes: &'static [usize],
    requests: Mutex<Vec<Vec<Message>>>,
}

#[async_trait]
impl ClientWrapper for CapToolMockClient {
    async fn send_message(
        &self,
        messages: &[Message],
        _tools: Option<&[ToolDefinition]>,
    ) -> Result<Message, Box<dyn std::error::Error>> {
        let mut requests = self.requests.lock().unwrap();
        requests.push(messages.to_vec());
        let call_num = requests.len();

        let first = 1 + self.batch_sizes.iter().take(call_num - 1).sum::<usize>();
        match self.batch_sizes.get(call_num - 1) {
            Some(&size) => Ok(Message {
                role: Role::Assistant,
                content: Arc::from(""),
                tool_calls: (first..first + size)
                    .map(|step| NativeToolCall {
                        id: format!("call_{}", step),
                        name: "loop_tool".to_string(),
                        arguments: json!({ "step": step }),
                    })
                    .collect(),
            }),
            None if call_num == self.batch_sizes.len() + 1 => Ok(Message {
                role: Role::Assistant,
                content: Arc::from("recovered after cap"),
                tool_calls: vec![],
            }),
            None => panic!("unexpected mock call count: {}", call_num),
        }
    }

    fn model_name(&self) -> &str {
        "mock-cap-tools"
    }

    fn provider_name(&self) -> &str {
        "mock"
    }

    async fn get_last_usage(&self) -> Option<TokenUsage> {
        None
    }
}

#[tokio::test]
async fn agent_stays_usable_after_the_tool_iteration_cap() {
    check_send_cap(&[1; 6]).await;
}

#[tokio::test]
async fn send_caps_native_batch_midway() {
    check_send_cap(&[1, 1, 1, 1, 2]).await;
}

#[tokio::test]
async fn generate_with_tokens_caps_native_batch_midway() {
    let (agent, client, executions) = cap_agent(&[1, 1, 1, 1, 2]).await;
    let reply = agent
        .generate_with_tokens("system", "start", &[])
        .await
        .unwrap();
    assert_eq!(executions.load(Ordering::SeqCst), 5);
    assert!(reply
        .content
        .contains("[Warning: Maximum tool iterations reached]"));
    assert_eq!(client.requests.lock().unwrap().len(), 5);
}

async fn cap_agent(
    batch_sizes: &'static [usize],
) -> (Agent, Arc<CapToolMockClient>, Arc<AtomicUsize>) {
    let client = Arc::new(CapToolMockClient {
        batch_sizes,
        requests: Mutex::new(Vec::new()),
    });
    let executions = Arc::new(AtomicUsize::new(0));
    let executions_for_tool = executions.clone();

    let protocol = Arc::new(CustomToolProtocol::new());
    protocol
        .register_tool(
            ToolMetadata::new("loop_tool", "Returns the step number"),
            Arc::new(move |params| {
                executions_for_tool.fetch_add(1, Ordering::SeqCst);
                Ok(ToolResult::success(json!({ "step": params["step"] })))
            }),
        )
        .await;

    let mut registry = ToolRegistry::new(protocol);
    registry.discover_tools_from_primary().await.unwrap();

    let agent = Agent::new(
        "agent-cap",
        "Cap Test Agent",
        client.clone() as Arc<dyn ClientWrapper>,
    )
    .with_tools(registry);

    (agent, client, executions)
}

async fn check_send_cap(batch_sizes: &'static [usize]) {
    let (mut agent, client, executions) = cap_agent(batch_sizes).await;
    let first_reply = agent.send("Start tool loop.").await.unwrap();
    assert_eq!(
        executions.load(Ordering::SeqCst),
        5,
        "pending tool call at the iteration cap must not be executed"
    );

    assert!(
        first_reply
            .content
            .contains("[Warning: Maximum tool iterations reached]"),
        "first reply should carry the cap warning, got: {}",
        first_reply.content
    );
    let second_reply = agent.send("Follow up after cap.").await.unwrap();
    assert_eq!(second_reply.content, "recovered after cap");

    let requests = client.requests.lock().unwrap();
    assert_eq!(requests.len(), batch_sizes.len() + 1);

    let follow_up = requests.last().unwrap();
    let mut answered_tool_calls = 0usize;
    for (idx, msg) in follow_up.iter().enumerate() {
        if matches!(msg.role, Role::Assistant) && !msg.tool_calls.is_empty() {
            for (offset, tc) in msg.tool_calls.iter().enumerate() {
                let next_msg = follow_up.get(idx + 1 + offset).unwrap_or_else(|| {
                    panic!(
                        "missing Role::Tool response directly after assistant tool_call '{}' at index {}",
                        tc.id, idx
                    )
                });
                match &next_msg.role {
                    Role::Tool { call_id } => {
                        assert_eq!(
                            call_id, &tc.id,
                            "expected Role::Tool call_id '{}' directly after assistant message at index {}, got '{}'",
                            tc.id, idx, call_id
                        );
                    }
                    other => panic!(
                        "expected Role::Tool directly after assistant tool_call '{}' at index {}, got {:?}",
                        tc.id, idx, other
                    ),
                }
                if tc.id == "call_6" {
                    assert!(next_msg.content.contains(
                        "was not executed because the maximum tool iteration limit was reached"
                    ));
                }
                answered_tool_calls += 1;
            }
        }
    }
    assert_eq!(
        answered_tool_calls, 6,
        "follow-up should include all 6 assistant tool calls answered by Role::Tool messages"
    );
}

#[tokio::test]
async fn fork_with_context_preserves_native_tool_calls() {
    let (mut agent, client, _) = cap_agent(&[1, 1, 1, 1, 2]).await;
    agent.send("Start tool loop.").await.unwrap();
    let mut fork = agent.fork_with_context();
    fork.send("Follow up on the fork.").await.unwrap();

    let requests = client.requests.lock().unwrap();
    let mut results = 0;
    let mut calls = &[][..];
    for msg in requests.last().unwrap() {
        match &msg.role {
            Role::Assistant => calls = &msg.tool_calls,
            Role::Tool { call_id } => {
                let call = calls
                    .iter()
                    .find(|call| &call.id == call_id)
                    .unwrap_or_else(|| panic!("orphan tool result on fork: {}", call_id));
                results += 1;
                assert_eq!(call.name, "loop_tool");
                assert_eq!(call.arguments, json!({ "step": results }));
            }
            _ => calls = &[],
        }
    }
    assert_eq!(results, 6);
}

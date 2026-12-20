use std::time::Duration;

use futures_util::StreamExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use agent::llm::{
    ChatMessage, ChatRequest, LlmClient, LlmError, OpenAiClient, StreamDelta, ToolCallAssembler,
    resolve_model,
};

async fn spawn_mock_http_server(
    handler: impl Fn(String) -> Vec<Vec<u8>> + Send + Sync + 'static,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handler = std::sync::Arc::new(handler);

    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let h = std::sync::Arc::clone(&handler);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                let n = socket.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                let chunks = h(req);
                for chunk in chunks {
                    if socket.write_all(&chunk).await.is_err() {
                        break;
                    }
                    let _ = socket.flush().await;
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            });
        }
    });

    format!("http://{addr}/v1")
}

#[tokio::test]
async fn model_auto_discovery_handles_zero_one_and_multiple_models() {
    // 1 model => succeeds
    let base1 = spawn_mock_http_server(|_| {
        let body = r#"{"object":"list","data":[{"id":"local/model-a"}]}"#;
        vec![
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes(),
        ]
    })
    .await;
    let client1 = OpenAiClient::new(&base1, None).unwrap();
    let resolved = resolve_model(&client1, None, &base1).await.unwrap();
    assert_eq!(resolved, "local/model-a");

    // 0 models => NoModels error
    let base0 = spawn_mock_http_server(|_| {
        let body = r#"{"object":"list","data":[]}"#;
        vec![
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes(),
        ]
    })
    .await;
    let client0 = OpenAiClient::new(&base0, None).unwrap();
    assert!(matches!(
        resolve_model(&client0, None, &base0).await,
        Err(LlmError::NoModels { .. })
    ));

    // 2 models => MultipleModels error listing IDs
    let base2 = spawn_mock_http_server(|_| {
        let body = r#"{"object":"list","data":[{"id":"m1"},{"id":"m2"}]}"#;
        vec![
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes(),
        ]
    })
    .await;
    let client2 = OpenAiClient::new(&base2, None).unwrap();
    match resolve_model(&client2, None, &base2).await {
        Err(LlmError::MultipleModels { models }) => {
            assert!(models.contains("m1") && models.contains("m2"));
        }
        other => panic!("expected MultipleModels error, got {other:?}"),
    }
}

#[tokio::test]
async fn streaming_sse_decodes_vllm_reasoning_content_tool_calls_and_usage() {
    let base = spawn_mock_http_server(|_| {
        let sse = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"Let me check.\"},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Answer mentioning `<thi\"},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"nk>…</think>`!\"},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc_1\",\"type\":\"function\",\"function\":{\"name\":\"bash\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"command\\\":\\\"ls\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":42,\"completion_tokens\":18,\"total_tokens\":60}}\n\n",
            "data: [DONE]\n\n"
        );
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        let mut chunks = vec![headers.as_bytes().to_vec()];
        // Intentionally split SSE stream in odd byte chunks across TCP writes.
        for slice in sse.as_bytes().chunks(17) {
            chunks.push(slice.to_vec());
        }
        chunks
    })
    .await;

    let client = OpenAiClient::new(&base, None).unwrap();
    let req = ChatRequest {
        model: "test".into(),
        messages: vec![ChatMessage::user("hi")],
        tools: vec![],
        temperature: None,
        max_tokens: None,
    };

    let mut stream = client
        .chat_stream(req, CancellationToken::new())
        .await
        .unwrap();

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_asm = ToolCallAssembler::default();
    let mut usage = None;

    while let Some(item) = stream.next().await {
        match item.unwrap() {
            StreamDelta::Reasoning(r) => reasoning.push_str(&r),
            StreamDelta::Content(c) => content.push_str(&c),
            StreamDelta::ToolCallDelta {
                index,
                id,
                name,
                arguments,
            } => tool_asm.push(index, id, name, arguments),
            StreamDelta::Usage(u) => usage = Some(u),
            StreamDelta::FinishReason(_) => {}
        }
    }

    assert_eq!(reasoning, "Let me check.");
    assert_eq!(content, "Answer mentioning `<think>…</think>`!");
    let calls = tool_asm.finish();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "tc_1");
    assert_eq!(calls[0].function.name, "bash");
    assert_eq!(calls[0].function.arguments, r#"{"command":"ls"}"#);
    assert_eq!(usage.unwrap().completion_tokens, 18);
}

#[tokio::test]
async fn http_error_surfaces_api_status() {
    let base = spawn_mock_http_server(|_| {
        let body = r#"{"error":"model overloaded"}"#;
        vec![
            format!(
                "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes(),
        ]
    })
    .await;

    let client = OpenAiClient::new(&base, None).unwrap();
    let req = ChatRequest {
        model: "test".into(),
        messages: vec![ChatMessage::user("hi")],
        tools: vec![],
        temperature: None,
        max_tokens: None,
    };

    match client.chat_stream(req, CancellationToken::new()).await {
        Err(LlmError::ApiStatus { status: 503, body }) => {
            assert!(body.contains("model overloaded"));
        }
        Ok(_) => panic!("expected ApiStatus 503, got Ok"),
        Err(other) => panic!("expected ApiStatus 503, got Err({other:?})"),
    }
}

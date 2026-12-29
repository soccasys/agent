use std::time::Duration;

use futures_util::StreamExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use agent::images::{ImageLimits, encode_image_attachment};
use agent::llm::{
    ChatMessage, ChatRequest, LlmClient, LlmError, OpenAiClient, StreamDelta, ToolCallAssembler,
    resolve_model, resolve_model_info,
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

#[tokio::test]
async fn vision_capability_discovery_and_multimodal_wire_request() {
    use std::sync::{Arc, Mutex};

    let captured_body = Arc::new(Mutex::new(String::new()));
    let captured_clone = Arc::clone(&captured_body);

    let base = spawn_mock_http_server(move |req| {
        if req.starts_with("GET /v1/models") {
            let body = r#"{"object":"list","data":[{"id":"qwen3-vl","max_model_len":131072,"capabilities":{"vision":true}}]}"#;
            return vec![
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
                .into_bytes(),
            ];
        }
        if let Some((_, body)) = req.split_once("\r\n\r\n") {
            *captured_clone.lock().unwrap() = body.to_string();
        }
        let sse = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"I see a PNG.\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        vec![
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}"
            )
            .into_bytes(),
        ]
    })
    .await;

    let client = OpenAiClient::new(&base, None).unwrap();
    let info = resolve_model_info(&client, None, &base).await.unwrap();
    assert_eq!(info.id, "qwen3-vl");
    assert_eq!(info.max_model_len, Some(131072));
    assert_eq!(info.supports_vision, Some(true));

    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&16u32.to_be_bytes());
    png.extend_from_slice(&16u32.to_be_bytes());
    png.extend_from_slice(&[8, 6, 0, 0, 0, 0, 0, 0, 0]);

    let att = encode_image_attachment("icon.png", &png, ImageLimits::default(), Some("low".into()))
        .unwrap();
    let req = ChatRequest {
        model: info.id,
        messages: vec![ChatMessage::user_with_images(&[att])],
        tools: vec![],
        temperature: None,
        max_tokens: None,
    };

    let mut stream = client
        .chat_stream(req, CancellationToken::new())
        .await
        .unwrap();
    let mut text = String::new();
    while let Some(item) = stream.next().await {
        if let StreamDelta::Content(c) = item.unwrap() {
            text.push_str(&c);
        }
    }
    assert_eq!(text, "I see a PNG.");

    let wire: serde_json::Value =
        serde_json::from_str(&captured_body.lock().unwrap()).expect("valid JSON request body");
    let parts = wire["messages"][0]["content"].as_array().unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["type"], "text");
    assert!(parts[0]["text"].as_str().unwrap().contains("icon.png"));
    assert_eq!(parts[1]["type"], "image_url");
    assert!(
        parts[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,")
    );
    assert_eq!(parts[1]["image_url"]["detail"], "low");
}

#[tokio::test]
async fn tokenize_probe_detects_vllm_vision_and_text_only_models() {
    let http_json = |status: &str, body: &str| {
        vec![
            format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes(),
        ]
    };

    // 1. Vision model (vanilla vLLM /v1/models omits vision field; /tokenize expands image tokens)
    let base_vision = spawn_mock_http_server(move |req| {
        if req.starts_with("GET /v1/models") {
            return http_json(
                "200 OK",
                r#"{"object":"list","data":[{"id":"nvidia/Qwen3.8-Flash-Next-FP4-Local","max_model_len":262144}]}"#,
            );
        }
        if req.starts_with("POST /tokenize") {
            if req.contains("\"image_url\"") {
                return http_json("200 OK", r#"{"count":119}"#);
            }
            return http_json("200 OK", r#"{"count":53}"#);
        }
        http_json("404 Not Found", r#"{"error":"not found"}"#)
    })
    .await;
    let client = OpenAiClient::new(&base_vision, None).unwrap();
    let info = resolve_model_info(&client, None, &base_vision).await.unwrap();
    assert_eq!(info.supports_vision, Some(true));

    // 2. Text-only model rejecting image_url on /tokenize with HTTP 400
    let base_text_err = spawn_mock_http_server(move |req| {
        if req.starts_with("GET /v1/models") {
            return http_json("200 OK", r#"{"object":"list","data":[{"id":"llama3-text"}]}"#);
        }
        if req.starts_with("POST /tokenize") {
            if req.contains("\"image_url\"") {
                return http_json("400 Bad Request", r#"{"error":"At most 0 image(s) allowed"}"#);
            }
            return http_json("200 OK", r#"{"count":12}"#);
        }
        http_json("404 Not Found", r#"{"error":"not found"}"#)
    })
    .await;
    let client = OpenAiClient::new(&base_text_err, None).unwrap();
    let info = resolve_model_info(&client, None, &base_text_err).await.unwrap();
    assert_eq!(info.supports_vision, Some(false));

    // 3. Text-only model silently dropping image_url (same token count)
    let base_text_drop = spawn_mock_http_server(move |req| {
        if req.starts_with("GET /v1/models") {
            return http_json("200 OK", r#"{"object":"list","data":[{"id":"silent-text"}]}"#);
        }
        if req.starts_with("POST /tokenize") {
            return http_json("200 OK", r#"{"count":12}"#);
        }
        http_json("404 Not Found", r#"{"error":"not found"}"#)
    })
    .await;
    let client = OpenAiClient::new(&base_text_drop, None).unwrap();
    let info = resolve_model_info(&client, None, &base_text_drop).await.unwrap();
    assert_eq!(info.supports_vision, Some(false));

    // 4. Server without /tokenize endpoint (404) -> unknown (None)
    let base_no_tok = spawn_mock_http_server(move |req| {
        if req.starts_with("GET /v1/models") {
            return http_json("200 OK", r#"{"object":"list","data":[{"id":"unknown-srv"}]}"#);
        }
        http_json("404 Not Found", r#"{"error":"not found"}"#)
    })
    .await;
    let client = OpenAiClient::new(&base_no_tok, None).unwrap();
    let info = resolve_model_info(&client, None, &base_no_tok).await.unwrap();
    assert_eq!(info.supports_vision, None);
}

#[tokio::test]
async fn explore_survives_mid_stream_tcp_drop_via_real_openai_client() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use agent::explore::{ExploreArgs, ExploreOptions, ExploreRunner, ExploreUpdate};
    use agent::fs_tools::WorkspaceFsTools;
    use agent::llm::RetryPolicy;
    use agent::sandbox::{BashToolArgs, SandboxError, ToolExecutionOutput, ToolExecutor, ToolRunStatus};
    use agent::skills::SkillRegistry;

    struct NoopBash;
    #[async_trait::async_trait]
    impl ToolExecutor for NoopBash {
        async fn execute_bash(
            &self,
            args: BashToolArgs,
            _cancel: CancellationToken,
        ) -> Result<ToolExecutionOutput, SandboxError> {
            Ok(ToolExecutionOutput {
                command: args.command,
                status: ToolRunStatus::Success,
                exit_code: Some(0),
                duration: Duration::from_millis(1),
                llm_output: String::new(),
                display_output: String::new(),
                truncated: false,
            })
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let attempt_counter = Arc::new(AtomicUsize::new(0));
    let server_counter = Arc::clone(&attempt_counter);

    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let attempt = server_counter.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let _ = sock.read(&mut buf).await;
                if attempt == 0 {
                    // Send valid HTTP 200 chunked SSE headers + incomplete chunk, then drop TCP socket.
                    let truncated = concat!(
                        "HTTP/1.1 200 OK\r\n",
                        "Content-Type: text/event-stream\r\n",
                        "Transfer-Encoding: chunked\r\n",
                        "\r\n",
                        "50\r\n",
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning\":\"checking\"}}]}\n\n"
                    );
                    let _ = sock.write_all(truncated.as_bytes()).await;
                    let _ = sock.flush().await;
                    drop(sock);
                } else {
                    let sse = concat!(
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc_1\",\"type\":\"function\",\"function\":{\"name\":\"report_findings\",\"arguments\":\"{\\\"findings\\\":\\\"Recovered over TCP!\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}"
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.flush().await;
                }
            });
        }
    });

    let dir = tempfile::tempdir().unwrap();
    let client = Arc::new(OpenAiClient::new(format!("http://{addr}/v1"), None).unwrap());
    let runner = ExploreRunner::new(
        client,
        Arc::new(WorkspaceFsTools::new(
            dir.path().to_path_buf(),
            Arc::new(SkillRegistry::default()),
        )),
        Arc::new(NoopBash),
        ExploreOptions {
            model: "test-model".into(),
            temperature: None,
            max_tokens: None,
            max_turns: Some(3),
            allow_network: false,
            max_context_tokens: None,
            compact_threshold_ratio: 0.75,
            vision_enabled: false,
            image_limits: ImageLimits::default(),
            max_images_in_context: 4,
            retry_policy: RetryPolicy {
                max_retries: 2,
                initial_backoff: Duration::from_millis(5),
                max_backoff: Duration::from_millis(20),
            },
        },
    );

    let mut statuses = Vec::new();
    let outcome = runner
        .run(
            ExploreArgs {
                mission: "Verify mid-stream drop recovery".into(),
                files: vec![],
            },
            CancellationToken::new(),
            |u| {
                if let ExploreUpdate::Status(s) = u {
                    statuses.push(s);
                }
            },
        )
        .await;

    assert!(!outcome.is_error, "explore failed: {}", outcome.findings);
    assert_eq!(outcome.findings, "Recovered over TCP!");
    assert_eq!(attempt_counter.load(Ordering::SeqCst), 2);
    assert!(
        statuses.iter().any(|s| s.contains("retrying (1/2)")),
        "expected retry status update, got: {statuses:?}"
    );
}

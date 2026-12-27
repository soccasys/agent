# agent-broker

Lightweight Rust/Tokio library for building control-plane brokers that drive headless `agent --non-interactive --broker-socket <PATH>` workers over a local Unix domain socket.

## Features

- **Zero UI/LLM/Sandbox Bloat:** Depends only on `tokio`, `tokio-util`, `serde`, `serde_json`, and `thiserror`.
- **Single Source of Truth Wire Protocol (`agent_broker::protocol`):** Shared directly with the `agent` binary (`CONTROL_PROTOCOL_VERSION = 1`, 1 MiB bounded NDJSON framing).
- **Multi-Worker Registry & Safe Reconnects:**
  - Tracks worker snapshots across disconnects (`Connected` / `Disconnected`) with explicit `forget_worker(id)`.
  - Seamlessly replaces stale half-open sockets when the same `pid` reconnects; rejects duplicate `worker_id` claims from a different `pid`.
  - Surfaces replayed `Question`, `StatusUpdate`, `TurnError`, and `TurnCancelled` deliveries with `replayed: bool`, leaving `ack(id)` under caller control for durable persistence/relaying.
- **Request/Reply Command RPCs & Turn Correlation:**
  - `prompt`, `prompt_with_id`, `answer_question`, `dismiss_question`, `cancel`, and `shutdown` await worker `CommandAck` / typed `CommandError` (`Busy`, `NoActiveQuestion`, `InvalidCommand`) with configurable timeouts.
  - Every `Question`, `StatusUpdate`, `TurnError`, and `TurnCancelled` carries `prompt_id` so multi-turn orchestration stays unambiguous.
- **Safe Unix Socket Lifecycle:** Probes existing socket files on bind (unlinking stale `ECONNREFUSED` sockets while failing fast with `BrokerError::SocketInUse` if another broker is live), enforces `0600` permissions by default, and unlinks on shutdown/drop.

## Usage

```rust
use std::time::Duration;
use agent_broker::{BrokerConfig, BrokerEvent, ControlBroker, QuestionAnswer};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (broker, mut events) = ControlBroker::bind(
        BrokerConfig::new("/run/user/1000/my-broker.sock"),
    )
    .await?;
    let handle = broker.handle();

    while let Some(event) = events.recv().await {
        match event {
            BrokerEvent::WorkerConnected { worker, reconnected } => {
                if !reconnected {
                    let prompt_id = handle.prompt(&worker.worker_id, "Run tests").await?;
                    eprintln!("assigned {prompt_id} to {}", worker.worker_id);
                }
            }
            BrokerEvent::Question { worker_id, id, questions, replayed, .. } => {
                if replayed {
                    continue;
                }
                let answers = questions
                    .into_iter()
                    .map(|q| QuestionAnswer {
                        header: q.header,
                        context: q.context,
                        question: q.question,
                        selected: vec!["default".into()],
                    })
                    .collect();
                handle.answer_question(&worker_id, id, answers).await?;
            }
            BrokerEvent::StatusUpdate { worker_id, id, status, message, .. } => {
                println!("[{worker_id}] {status:?}: {message}");
                handle.ack(&worker_id, id).await?;
            }
            BrokerEvent::TurnError { worker_id, id, error, .. } => {
                eprintln!("[{worker_id}] error: {error}");
                handle.ack(&worker_id, id).await?;
            }
            BrokerEvent::TurnCancelled { worker_id, id, .. } => {
                eprintln!("[{worker_id}] cancelled");
                handle.ack(&worker_id, id).await?;
            }
            _ => {}
        }
    }

    broker.shutdown(Duration::from_secs(1)).await;
    Ok(())
}
```

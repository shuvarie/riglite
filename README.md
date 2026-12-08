# <p align="center">Riglite</p>

<p align="center">
<a href="https://docs.rs/riglite/latest/riglite/"><img src="https://img.shields.io/badge/docs-API Reference-dca282.svg" /></a> &nbsp;
<a href="LICENSE"><img src="https://img.shields.io/crates/l/riglite.svg?color=dca282" /></a>
&nbsp;
<a href=""><img src="https://img.shields.io/badge/built_with-Rust-dca282.svg?logo=rust" /></a>
<br>
<br>
</p>
&nbsp;

Rig is a Rust library for building LLM applications: provider-neutral messages
and models, agents with tools and streaming, and traits for everything a host
owns. This is a fork of [Rig](https://github.com/0xPlaygrounds/rig) with one
deliberate difference: it is **one package**, with a small dependency closure and
no optional machinery you did not ask for. See
[`PLAN.md`](PLAN.md) for what changed and why.

## The library

```bash
cargo add riglite
```

The package is `riglite`; the library is `riglite` too, so imports are
`use riglite::…`.

```rust
use riglite::prelude::*;
use riglite::providers::openai::{self, OpenAI};

#[tokio::main]
async fn main() -> Result<(), anyhow::Error> {
    // The client reads `OPENAI_API_KEY` and builds the models it serves.
    let model = OpenAI::from_env()?.completion(openai::GPT_6_2_SOL);
    let comedian = AgentBuilder::new(model)
        .preamble("You are a comedian here to entertain the user using humour and jokes.")
        .build();

    let response = comedian.prompt("Entertain me!").await?;
    println!("{}", response.output());
    Ok(())
}
```

The example also needs tokio, with the `macros` and `rt-multi-thread` features
that `#[tokio::main]` uses, and anyhow
(`cargo add tokio --features macros,rt-multi-thread` and `cargo add anyhow`).

- 30 model providers under one interface, plus the vector-store contracts and an in-memory store
- Agents with tools, multi-turn streaming, typed hooks, cancellation, checkpoints and steering
- Completion, embedding, transcription, audio and image generation
- [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/) for OpenTelemetry
- Browser WASM (`wasm32-unknown-unknown`) with `--no-default-features`; the
  default transport needs a native socket, so a browser supplies its own
  [`HttpClientExt`](src/http_client)

More in [`examples/`](examples) and the
[API reference](https://docs.rs/riglite/latest/riglite/).

## One package

`riglite` is a single crate. The providers, the agent runtime, the conversation
store and the vector-store contracts are modules of it; each concern that used
to be a package of its own is a feature instead. `cargo tree` shows one
dependency and the closure below it, which is what
[`scripts/check-dep-budget.sh`](scripts/check-dep-budget.sh) enforces.

## Features

The default is `reqwest` + `rustls`.

| Feature | What it adds |
| --- | --- |
| `reqwest` | the bundled HTTP transport and the `reqwest-middleware` clients |
| `rustls`, `native-tls` | TLS for the bundled transports and websockets; enable exactly one |
| `socks` | SOCKS proxying for the bundled transport |
| `websocket`, `websocket-backend` | the transport-independent websocket contract, and tungstenite behind it |
| `reqwest-middleware`, `reqwest-middleware-rustls`, `reqwest-middleware-native-tls` | a middleware client on each TLS selector |
| `pdf`, `epub` | document loaders |
| `audio`, `image` | the audio and image modality operations |
| `test-utils` | the mocks and sequence laws Rig tests itself with |
| `bedrock` | AWS Bedrock, through the AWS SDK |
| `candle` | local inference through candle |
| `fastembed`, `fastembed-hf-hub`, `fastembed-ort-download-binaries` | local embeddings through FastEmbed |
| `gemini-grpc` | Gemini over gRPC; `build.rs` generates the stubs |
| `vertexai` | Google Vertex AI |
| `rmcp` | MCP tool sources |

Every feature that pulls a dependency carries a measured closure ceiling in
[`scripts/check-dep-budget.sh`](scripts/check-dep-budget.sh), so adding one is a
visible cost rather than a silent one. The default closure is 139 crates of a
153 budget.

## What a host owns

These seams are traits, each with an in-crate implementation, so nothing is
forced on a host and nothing is required from one:

| Seam | Trait | In-crate |
| --- | --- | --- |
| HTTP transport | [`http_client::HttpClientExt`](src/http_client) | reqwest, behind `reqwest` |
| Websocket transport | [`ws_client::WebSocketClientExt`](src/ws_client.rs) | tungstenite, behind `websocket-backend` |
| Conversation storage | [`memory::Store`](src/memory/store.rs) | `MemoryStore` |
| Run checkpoints | [`checkpoint::CheckpointStore`](src/checkpoint/store.rs) | `MemoryCheckpoints` |
| Tool effects | [`checkpoint::ToolJournal`](src/checkpoint/journal.rs) | `MemoryToolJournal` |
| Tool source | [`tool::ToolSource`](src/tool/source.rs) | `Vec<DynamicTool>`, `ToolSet` |

Vector stores are contracts, not integrations: implement
[`VectorStoreIndex`](src/vector_store) over your own database.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) says how to contribute and
[DEVELOPING.md](DEVELOPING.md) lists the checks CI runs; [AGENTS.md](AGENTS.md)
holds the rules a coding agent working here must follow. Rig is MIT licensed.

> [!WARNING]
> This fork is pre-1.0 and tracks one consumer. Breaking changes say so in their
> commit subject (`feat!:` / `feat(scope)!:`), and the commit body carries the
> migration note; there is no changelog file.

# tritium-ai

Local text inference for Rust applications. Enable the optional `cuda` feature
for NVIDIA execution. The default library does not require a server or Python.

Use `tritium-ai` as a path dependency from a checkout until publication.
Give `Model::load` a local BitNet I2_S GGUF, a two-plane Qwen4 checkpoint
directory (CUDA), or the alias you registered with `tritium add`.

```rust,no_run
use tritium_ai::Model;

fn main() -> tritium_ai::Result<()> {
    let model = Model::load("bitnet:2b")?;
    let mut chat = model.chat();
    println!("{}", chat.send("What is a trit?")?.text);
    println!("{}", chat.send("Give me an example.")?.text);
    Ok(())
}
```

Use `Artifact::open(path)?.info()` to inspect metadata before loading.
`Model::builder().device(Device::Cpu).execution(Execution::Direct).load(path)`
requests independent CPU execution. Each call to `model.chat()` starts fresh
history. The model serializes access to its generator and reports a busy error
on concurrent use. Return false from the stream callback to interrupt a turn.

Keep the same session for follow-ups. Direct Qwen4 chat can skip the tokens
already processed by the resident model when the full rendered prompt starts
with exactly those IDs. History and context accounting still include them.
Only the last conversation can be warm; switching clients, restoring, clearing,
retrying or changing the system message causes a replay. An interrupted turn
cannot commit partial history. Managed and HTTP requests do not share state.

Development check: build the CUDA `qwen4_session` example and pass the local
checkpoint directory. It runs five full-replay/session/session/full-replay
blocks of eight turns, then checks interruption and history boundaries.
Compare the JSONL text, usage and finish fields per turn before interpreting
the `visible` times (seconds to first streamed text). This is not a quality
benchmark.

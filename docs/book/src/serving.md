# Serving locally

After the [quickstart](quickstart.md), run `tritium serve bitnet:2b` and
wait for the listening address. In another terminal:

```sh
curl -fsS http://127.0.0.1:8080/readyz
curl -fsS http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"bitnet:2b","messages":[{"role":"user","content":"Hello"}],"temperature":0,"stream":true,"max_tokens":32}'
```

Omit `stream` for a single JSON response. For a registered Qwen4 checkpoint,
substitute `qwen4` in the command and request. Qwen4 defaults to greedy decoding
and rejects sampling and logprobs. A cuda build of `tritium-serve` serves the
checkpoint directory directly with `tritium-serve --source <dir> --backend cuda`
([engine contract](https://github.com/Quitetall/tritium/blob/yellow/docs/serving/engine-contract.md)).
The CLI binds loopback only. Use `--port`
to change the port. If `TRITIUM_AUTH_TOKEN` or `TRITIUM_AUTH_TOKENS` is set,
send an authorized bearer token. The default rate is 120 requests per minute
with burst 8. Press Ctrl+C to drain the foreground server.

## Share one loaded model

On Linux with a systemd user manager, stop the foreground server first:

```sh
tritium serve bitnet:2b --detach --keep-alive 10m
tritium ps
tritium run bitnet:2b "Hello" --connect
tritium stop bitnet:2b
```

Startup is asynchronous. Wait until `ps` shows the model. Idle eviction
releases the generator and leaves the endpoint available to reload on demand.
Use seconds (`30s`), minutes (`10m`, the default), `0` to release after each
request or `forever` to keep weights resident. Stop by the name shown in `ps`.

CLI, Rust and Python check for the same user's matching managed endpoint
before direct execution. Matching includes local files, profile, device and
context. Match any explicit `--context` on both sides. `--connect` requires
the service and `--direct` requests a separate load, which can exhaust VRAM.
Python takes `execution="connect"` or `execution="direct"`. Managed access uses
a private local socket; HTTP credentials control the HTTP endpoint.

## Deployment compatibility

For explicit deployment profiles the standalone server remains available:
`tritium-serve --model ./ggml-model-i2_s.gguf --backend cpu`.
Check `/healthz` for liveness and `/readyz` for readiness. Use `/v1/models`
to discover the served ID and `/v1/chat/completions` for text or SSE.
See the [engine contract](https://github.com/Quitetall/tritium/blob/main/docs/serving/engine-contract.md)
for probes, startup errors and graceful shutdown.

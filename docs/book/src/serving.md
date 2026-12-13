# Serving locally

With the standalone server installed and a BitNet GGUF on disk, run

```sh
tritium-serve --model ./ggml-model-i2_s.gguf --backend cpu
```

Use the [quickstart](quickstart.md) for the download and chat request.
Wait for initialization before connecting to `http://127.0.0.1:8080/v1`.
Check `/healthz` for liveness and `/readyz` for readiness. Use `/v1/models`
to discover the served ID and `/v1/chat/completions` for text or SSE.
See the [engine contract](https://github.com/Quitetall/tritium/blob/main/docs/serving/engine-contract.md)
for probes, startup errors and graceful shutdown.

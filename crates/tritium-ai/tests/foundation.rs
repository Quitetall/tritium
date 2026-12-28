use std::path::Path;
use tritium_ai::{Artifact, Device, Model};

#[test]
fn invalid_devices_and_paths_refuse_before_loading() {
    for bad in ["gpu", "cuda:-1", "cuda:", "cpu:0"] {
        assert!(bad.parse::<Device>().is_err())
    }
    assert_eq!("cuda:1".parse::<Device>().unwrap(), Device::Cuda(1));
    assert!(Artifact::open("../missing-tritium-path/invalid").is_err());
    assert!(tritium_ai::remove("../escape").is_err());
}

#[test]
#[ignore = "requires a local Qwen4 two-plane checkpoint and a CUDA build"]
#[cfg(feature = "cuda")]
fn qwen4_cuda_stream_matches_buffered() {
    let path = std::env::var("TRITIUM_QWEN4_CHECKPOINT").unwrap();
    let table = std::env::var_os("TRITIUM_QWEN4_PLE_INT8");
    let artifact =
        Artifact::local(Path::new(&path), None, table.as_deref().map(Path::new)).unwrap();
    let model = Model::builder()
        .device(Device::Cuda(0))
        .execution(tritium_ai::Execution::Direct)
        .context_length(256)
        .open(artifact)
        .unwrap();
    let mut text = String::new();
    let result = model
        .stream("Hello", 12, |delta| {
            text.push_str(delta);
            true
        })
        .unwrap();
    assert!(!text.is_empty());
    assert_eq!(result.text, text);
    let again = model.stream("Hello", 12, |_| true).unwrap();
    assert_eq!(again.text, result.text);
    assert_eq!(again.finish_reason, result.finish_reason);
    assert_eq!(again.prompt_tokens, result.prompt_tokens);
    assert_eq!(again.completion_tokens, result.completion_tokens);
}

#[test]
#[ignore = "requires local BitNet 2B4T GGUF"]
fn bitnet_cancel_and_retry() {
    let path = std::env::var("TRITIUM_BITNET_GGUF").unwrap();
    let model = Model::builder()
        .device(Device::Cpu)
        .execution(tritium_ai::Execution::Direct)
        .context_length(256)
        .load(path)
        .unwrap();
    let mut session = model.chat();
    for limit in [0, 256] {
        let err = session
            .stream(
                "Hello",
                limit,
                |_| panic!("invalid request emitted a token"),
                &|| false,
            )
            .unwrap_err();
        assert!(err.to_string().contains("must fit 256"));
        assert!(session.messages().is_empty());
    }
    assert!(session.stream("Hello", 2, |_| false, &|| false).is_err());
    assert!(session.messages().is_empty());
    let mut text = String::new();
    let result = session
        .stream(
            "Hello",
            2,
            |piece| {
                text.push_str(piece);
                true
            },
            &|| false,
        )
        .unwrap();
    assert_eq!(result.text, text);
    assert!(!text.is_empty());
    let independent = model.stream("Hello", 2, |_| true).unwrap();
    assert_eq!(independent.text, result.text);
    assert_eq!(independent.finish_reason, result.finish_reason);
    assert_eq!(independent.prompt_tokens, result.prompt_tokens);
    assert_eq!(independent.completion_tokens, result.completion_tokens);
    assert_eq!(session.messages().len(), 2);
    assert!(model.chat().messages().is_empty());
    assert_eq!(session.retry(2, |_| true, &|| false).unwrap().text, text);
}

#[test]
#[ignore = "requires Qwen4-35B-A3B tokenizer-compat directory"]
fn qwen4_chat_matches_hf() {
    use tritium_nn::{ChatRenderOptions, HfJsonTokenizer, Tokenizer};
    let dir = std::env::var("TRITIUM_QWEN4_TOKENIZER").unwrap();
    let t = HfJsonTokenizer::from_chat_files(Path::new(&dir), 248320).unwrap();
    let text = t
        .render_chat_prompt_with_options(
            &[("user", "Hello"), ("assistant", "你好!"), ("user", "π?")],
            ChatRenderOptions::default().with_thinking(false),
            1 << 20,
        )
        .unwrap()
        .unwrap();
    // Transformers apply_chat_template(add_generation_prompt=True, enable_thinking=False).
    assert_eq!(
        t.encode(&text).unwrap(),
        [
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846,
            198, 9419, 248046, 198, 248045, 74455, 198, 248068, 248069, 109266, 0, 248046, 198,
            248045, 846, 198, 46636, 30, 248046, 198, 248045, 74455, 198, 248068, 248069
        ]
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires real CUDA and the pinned BitNet 2B4T GGUF"]
fn bitnet_cuda_matches_cpu_after_cancellation() {
    let path = std::env::var("TRITIUM_BITNET_GGUF").unwrap();
    let run = |device| {
        let model = Model::builder()
            .device(device)
            .execution(tritium_ai::Execution::Direct)
            .context_length(256)
            .load(&path)
            .unwrap();
        assert_eq!(model.device(), device);
        let mut session = model.chat();
        assert!(session.stream("Hello", 2, |_| false, &|| false).is_err());
        assert!(session.messages().is_empty());
        let mut text = String::new();
        let reply = session
            .stream(
                "Hello",
                2,
                |s| {
                    text.push_str(s);
                    true
                },
                &|| false,
            )
            .unwrap();
        assert_eq!(text, reply.text);
        assert!(!text.is_empty());
        (
            text,
            reply.finish_reason,
            reply.prompt_tokens,
            reply.completion_tokens,
        )
    };
    let cpu = run(Device::Cpu);
    assert_eq!(run(Device::Cuda(0)), cpu);
}

//! Compare the frozen chat template with HF's independent prompt token IDs.
//! Generate the fixture locally with scripts/qwen4-foundation-bench.py prompts.
use serde::Deserialize;
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};
use tritium_ai::ChatMessage;
use tritium_nn::{ChatRenderOptions, HfJsonTokenizer, Tokenizer};

#[derive(Deserialize)]
struct Prompt {
    id: String,
    messages: Vec<ChatMessage>,
    prompt_ids: Vec<u32>,
    max_new_tokens: usize,
}

#[test]
#[ignore = "requires local Qwen4 tokenizer and HF-rendered pilot prompts"]
fn pilot_prompts_match_hugging_face() {
    let dir = std::env::var("TRITIUM_QWEN4_TOKENIZER").unwrap();
    let prompts = std::env::var("TRITIUM_QWEN4_PROMPTS").unwrap();
    let tok = HfJsonTokenizer::from_chat_files(Path::new(&dir), 248320).unwrap();
    let mut ids = std::collections::HashSet::new();
    for line in BufReader::new(File::open(prompts).unwrap()).lines() {
        let item: Prompt = serde_json::from_str(&line.unwrap()).unwrap();
        let messages: Vec<_> = item
            .messages
            .iter()
            .map(|m| (m.role.as_str(), m.content.as_str()))
            .collect();
        let text = tok
            .render_chat_prompt_with_options(
                &messages,
                ChatRenderOptions::default().with_thinking(false),
                1 << 20,
            )
            .unwrap()
            .unwrap();
        let tokens = tok.encode(&text).unwrap();
        assert_eq!(tokens, item.prompt_ids, "{}", item.id);
        assert!(tokens.len() + item.max_new_tokens <= 2048, "{}", item.id);
        assert!(ids.insert(item.id));
    }
    assert_eq!(ids.len(), 34);
}

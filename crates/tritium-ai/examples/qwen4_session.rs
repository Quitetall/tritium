//! Direct chat vs full replay, plan 0061. Development probe, not a quality score.
//! Run on an idle device with a compatible checkpoint. JSONL on stdout.
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;
use tritium_ai::{Artifact, ChatMessage, Device, Execution, GenerationResult, Model};

const QUESTIONS: [&str; 8] = [
    "What is the capital of France?",
    "Which river runs through that city?",
    "What is the capital of Italy?",
    "What is the capital of Germany?",
    "What is the capital of Japan?",
    "What is the capital of Canada?",
    "What is the capital of Spain?",
    "Which city was the answer to my first question?",
];

fn replay(
    model: &Model,
    history: &[ChatMessage],
    prompt: &str,
    cap: usize,
) -> tritium_ai::Result<GenerationResult> {
    let mut messages = history.to_vec();
    messages.push(ChatMessage {
        role: "user".into(),
        content: prompt.into(),
    });
    model.respond(&messages, cap, |_| true, &|| false)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = PathBuf::from(std::env::args_os().nth(1).ok_or("expected CHECKPOINT")?);
    let start = Instant::now();
    let artifact = Artifact::local(&path, None, None)?;
    let inspect = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let model = Model::builder()
        .device(Device::Cuda(0))
        .execution(Execution::Direct)
        .context_length(2048)
        .open(artifact)?;
    println!(
        "{}",
        json!({"local_id":model.info().local_id,"inspect":inspect,"load":start.elapsed().as_secs_f64()})
    );
    if std::env::var_os("TRITIUM_PROBE_LOAD_ONLY").is_some() {
        println!(
            "{}",
            serde_json::to_string(
                &model.generate("What is two plus two? Answer with one digit.")?
            )?
        );
        return Ok(());
    }
    for block in 0..5 {
        let mut reference = Vec::new();
        for (leg, reuse) in [false, true, true, false].into_iter().enumerate() {
            let mut chat = model.chat();
            let mut history = vec![];
            for (index, question) in QUESTIONS.iter().enumerate() {
                let prompt = format!(
                    "We are playing a geography quiz. Give the answer only, without punctuation or explanation. Read the question carefully and use our previous conversation if it is relevant. Question {}: {question}",
                    index + 1
                );
                let mut visible = None;
                let begin = Instant::now();
                let emit = |_: &str| {
                    visible.get_or_insert_with(|| begin.elapsed().as_secs_f64());
                    true
                };
                let result = if reuse {
                    chat.stream(&prompt, 16, emit, &|| false)?
                } else {
                    history.push(ChatMessage {
                        role: "user".into(),
                        content: prompt,
                    });
                    let result = model.respond(&history, 16, emit, &|| false)?;
                    history.push(ChatMessage {
                        role: "assistant".into(),
                        content: result.text.clone(),
                    });
                    result
                };
                println!(
                    "{}",
                    json!({"block":block,"leg":leg,"reuse":reuse,"turn":index+1,"visible":visible,"result":result})
                );
                if leg == 0 {
                    reference.push(result);
                } else {
                    same(&reference[index], &result);
                }
            }
        }
    }
    boundaries(&model)?;
    Ok(())
}

fn same(a: &GenerationResult, b: &GenerationResult) {
    assert_eq!(a.text, b.text);
    assert_eq!(a.finish_reason, b.finish_reason);
    assert_eq!(a.prompt_tokens, b.prompt_tokens);
    assert_eq!(a.completion_tokens, b.completion_tokens);
}

fn boundaries(model: &Model) -> Result<(), Box<dyn std::error::Error>> {
    let mut a = model.chat();
    let mut b = model.chat();
    let prompt = "Count from one to ten.";
    let first = replay(model, &[], prompt, 2)?;
    same(&first, &a.stream(prompt, 2, |_| true, &|| false)?);
    let follow = replay(model, a.messages(), QUESTIONS[0], 12)?;
    same(&first, &b.stream(prompt, 2, |_| true, &|| false)?);
    same(&follow, &a.stream(QUESTIONS[0], 12, |_| true, &|| false)?);
    same(&follow, &a.retry(12, |_| true, &|| false)?);
    assert!(matches!(
        a.stream(prompt, 1, |_| false, &|| false),
        Err(tritium_ai::Error::Cancelled)
    ));
    assert!(matches!(
        a.stream(prompt, 8, |_| true, &|| true),
        Err(tritium_ai::Error::Cancelled)
    ));
    assert_eq!(a.messages().len(), 4);
    let saved = std::env::temp_dir().join(format!("qwen4-probe-{}.json", std::process::id()));
    a.save(&saved)?;
    let restored = b.restore(&saved);
    std::fs::remove_file(saved)?;
    restored?;
    let answer = a.stream(prompt, 8, |_| true, &|| false)?;
    same(&answer, &b.stream(prompt, 8, |_| true, &|| false)?);
    same(&answer, &replay(model, &a.messages()[..4], prompt, 8)?);
    a.clear();
    same(&first, &a.stream(prompt, 2, |_| true, &|| false)?);
    same(&follow, &a.stream(QUESTIONS[0], 12, |_| true, &|| false)?);
    a.set_system("Be concise.");
    let answer = a.stream(prompt, 4, |_| true, &|| false)?;
    same(&answer, &replay(model, &a.messages()[..1], prompt, 4)?);
    println!("{}", json!({"boundaries":"pass"}));
    Ok(())
}

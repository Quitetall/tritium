/// How `/v1/chat/completions` renders `messages` into the prompt string
/// handed to the tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ChatTemplate {
    /// Join message contents with newlines (the id-passthrough MVP: clients
    /// send integer token ids, roles carry no wire meaning).
    #[default]
    Concat,
    /// The official BitNet/LLaMA-3-family template the `transformers`
    /// reference uses: `{Role}: {content}<|eot_id|>` per message, then the
    /// `Assistant: ` generation prompt. BOS comes from the tokenizer's
    /// encode. Requires a real BPE tokenizer (the special tokens must map
    /// to their control ids).
    RoleEot,
    /// Qwen chat format: one `<|im_start|>role` block per message, terminated
    /// by `<|im_end|>`, followed by assistant generation prefix.
    QwenIm,
}

impl ChatTemplate {
    /// Render `(role, content)` messages into the prompt string.
    pub fn render<'a>(self, messages: impl Iterator<Item = (&'a str, &'a str)>) -> String {
        match self {
            ChatTemplate::Concat => messages
                .map(|(_, content)| content)
                .collect::<Vec<_>>()
                .join("\n"),
            ChatTemplate::RoleEot => {
                let mut out = String::new();
                for (role, content) in messages {
                    // Jinja `capitalize`: first char uppercased, REST
                    // lowercased ("USER" -> "User", matching transformers).
                    let mut cs = role.chars();
                    if let Some(c) = cs.next() {
                        out.extend(c.to_uppercase());
                        out.push_str(&cs.as_str().to_lowercase());
                    }
                    out.push_str(": ");
                    out.push_str(content.trim());
                    out.push_str("<|eot_id|>");
                }
                out.push_str("Assistant: ");
                out
            }
            ChatTemplate::QwenIm => {
                let mut out = String::new();
                for (role, content) in messages {
                    out.push_str("<|im_start|>");
                    out.push_str(role);
                    out.push('\n');
                    out.push_str(content.trim());
                    out.push_str("<|im_end|>\n");
                }
                out.push_str("<|im_start|>assistant\n");
                out
            }
        }
    }
}

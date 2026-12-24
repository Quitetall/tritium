//! OpenAI-compatible wire DTOs (serde only — always compiled, no async deps).
//!
//! Faithful to the `/v1/chat/completions` schema so a LAMU `local-llm`
//! OpenAI-compatible backend (or any OpenAI client) can target the server
//! unchanged. Unknown request fields are tolerated (no `deny_unknown_fields`),
//! matching OpenAI's permissive behavior.
//!
//! Engine contract v1 (ADR 0200 §4): every OpenAI chat request field is
//! honoured, ignored, or refused with 400. [`REQUEST_FIELDS`] is the one
//! classification table; [`ChatRequest::refused_field`] enforces it. A
//! greedy-only route (Qwen4) reclassifies the sampling fields with
//! [`GREEDY_ONLY_FIELDS`], enforced by [`ChatRequest::refused_field_greedy_only`].

use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A chat message (`role` in {system, user, assistant}; `content` is plain text).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    /// Message role.
    pub role: String,
    /// Message text.
    pub content: String,
}

/// One request message. `content` is a string or an array of text parts.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RequestMessage {
    /// Message role.
    pub role: String,
    /// Message text, as a string or as content parts.
    pub content: MessageContent,
}

/// OpenAI message `content`: a string, or an array of `{type, ...}` parts.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum MessageContent {
    /// Plain text.
    Text(String),
    /// Content parts. Only `{"type":"text","text":...}` is supported.
    Parts(Vec<ContentPart>),
}

/// One OpenAI content part. Fields other than `type` and `text` are ignored.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ContentPart {
    /// Part type (`"text"` is the only supported type).
    #[serde(rename = "type")]
    pub kind: String,
    /// The text of a `"text"` part.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

impl MessageContent {
    /// The message text: a string as is, text parts concatenated in order
    /// with no separator (as Hugging Face chat templates render them). Any
    /// other part type, or a text part without `text`, is an error naming it.
    pub fn text(&self) -> Result<Cow<'_, str>, String> {
        match self {
            MessageContent::Text(text) => Ok(Cow::Borrowed(text)),
            MessageContent::Parts(parts) => {
                let mut out = String::new();
                for part in parts {
                    match (part.kind.as_str(), &part.text) {
                        ("text", Some(text)) => out.push_str(text),
                        ("text", None) => return Err("a text content part needs `text`".into()),
                        (other, _) => {
                            return Err(format!(
                                "content part type {other:?} is not supported; only \"text\" parts are"
                            ));
                        }
                    }
                }
                Ok(Cow::Owned(out))
            }
        }
    }
}

impl From<ChatMessage> for RequestMessage {
    fn from(message: ChatMessage) -> Self {
        Self {
            role: message.role,
            content: MessageContent::Text(message.content),
        }
    }
}

/// How the chat route treats one request field (engine contract v1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FieldClass {
    /// Changes the output, and the engine implements it.
    Honoured,
    /// Accepted with no effect on the output.
    Ignored,
    /// Ignored at its neutral value; any other value is refused with 400.
    NeutralOnly,
}

impl FieldClass {
    /// The class's name in `docs/serving/engine-contract.md`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            FieldClass::Honoured => "honoured",
            FieldClass::Ignored => "ignored",
            FieldClass::NeutralOnly => "neutral only",
        }
    }
}

/// Every OpenAI chat request field the shared chat route knows, with its
/// class and the rule (for `NeutralOnly`, the neutral values). Fields not
/// listed are ignored. Mirrored in `docs/serving/engine-contract.md`; a
/// contract test keeps the two equal.
pub const REQUEST_FIELDS: &[(&str, FieldClass, &str)] = &[
    ("model", FieldClass::Honoured, "the served id or `default`"),
    (
        "messages",
        FieldClass::Honoured,
        "content is a string or text parts",
    ),
    ("stream", FieldClass::Honoured, "SSE deltas"),
    (
        "stream_options",
        FieldClass::Honoured,
        "`include_usage`; other keys ignored",
    ),
    ("max_tokens", FieldClass::Honoured, ">= 1"),
    (
        "max_completion_tokens",
        FieldClass::Honoured,
        "alias of `max_tokens`; must agree with it",
    ),
    (
        "temperature",
        FieldClass::Honoured,
        "[0, 2]; 0 is greedy; default 1",
    ),
    ("top_p", FieldClass::Honoured, "(0, 1]; default 1"),
    (
        "top_k",
        FieldClass::Honoured,
        "<= 0 disables; llama.cpp extension",
    ),
    (
        "min_p",
        FieldClass::Honoured,
        "[0, 1]; 0 disables; llama.cpp extension",
    ),
    ("seed", FieldClass::Honoured, "reproducible sampling"),
    ("stop", FieldClass::Honoured, "up to 4 non-empty strings"),
    ("logprobs", FieldClass::Honoured, "per-token logprobs"),
    (
        "top_logprobs",
        FieldClass::Honoured,
        "[0, 20]; needs `logprobs`",
    ),
    (
        "chat_template_kwargs",
        FieldClass::Honoured,
        "`enable_thinking` only",
    ),
    ("user", FieldClass::Ignored, ""),
    ("metadata", FieldClass::Ignored, ""),
    ("store", FieldClass::Ignored, ""),
    ("service_tier", FieldClass::Ignored, ""),
    ("prompt_cache_key", FieldClass::Ignored, ""),
    ("safety_identifier", FieldClass::Ignored, ""),
    ("prediction", FieldClass::Ignored, "latency hint only"),
    ("cache_prompt", FieldClass::Ignored, "llama.cpp extension"),
    (
        "parallel_tool_calls",
        FieldClass::Ignored,
        "tools are refused",
    ),
    ("n", FieldClass::NeutralOnly, "1"),
    ("presence_penalty", FieldClass::NeutralOnly, "0"),
    ("frequency_penalty", FieldClass::NeutralOnly, "0"),
    (
        "repeat_penalty",
        FieldClass::NeutralOnly,
        "1 (llama.cpp extension)",
    ),
    ("logit_bias", FieldClass::NeutralOnly, "`{}`"),
    (
        "response_format",
        FieldClass::NeutralOnly,
        "`{\"type\":\"text\"}`",
    ),
    ("tools", FieldClass::NeutralOnly, "`[]`"),
    (
        "tool_choice",
        FieldClass::NeutralOnly,
        "`\"none\"` or `\"auto\"`",
    ),
    ("functions", FieldClass::NeutralOnly, "`[]`"),
    (
        "function_call",
        FieldClass::NeutralOnly,
        "`\"none\"` or `\"auto\"`",
    ),
    ("modalities", FieldClass::NeutralOnly, "`[\"text\"]`"),
    ("audio", FieldClass::NeutralOnly, "none (only null)"),
    (
        "reasoning_effort",
        FieldClass::NeutralOnly,
        "none (only null)",
    ),
    ("verbosity", FieldClass::NeutralOnly, "none (only null)"),
    (
        "web_search_options",
        FieldClass::NeutralOnly,
        "none (only null)",
    ),
];

/// How a greedy-only route treats the fields whose class differs from
/// [`REQUEST_FIELDS`]; every other field is treated as there. The Qwen4 route
/// (`ServeConfig::qwen4_greedy`) is greedy-only: an omitted `temperature` is 0,
/// any other value is refused, and the controls that only shape sampling have
/// no effect. Mirrored in `docs/serving/engine-contract.md`; a contract test
/// keeps the two equal.
pub const GREEDY_ONLY_FIELDS: &[(&str, FieldClass, &str)] = &[
    (
        "temperature",
        FieldClass::NeutralOnly,
        "0 (greedy); default 0",
    ),
    ("top_p", FieldClass::Ignored, "no effect on greedy decoding"),
    ("top_k", FieldClass::Ignored, "no effect on greedy decoding"),
    ("min_p", FieldClass::Ignored, "no effect on greedy decoding"),
    ("seed", FieldClass::Ignored, "no effect on greedy decoding"),
    ("logprobs", FieldClass::NeutralOnly, "`false`"),
    ("top_logprobs", FieldClass::NeutralOnly, "none (only null)"),
];

/// `stop`: either a single string or up to four strings (OpenAI allows both).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum StopField {
    /// A single stop sequence.
    One(String),
    /// Up to four stop sequences.
    Many(Vec<String>),
}

impl StopField {
    /// Flatten to a vec of stop sequences.
    #[must_use]
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopField::One(s) => vec![s],
            StopField::Many(v) => v,
        }
    }
}

fn default_temperature() -> f32 {
    1.0
}

/// Tritium's typed source-template inputs, not arbitrary template keywords.
/// A source template can ignore these inputs; they do not enforce output policy.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct ChatTemplateKwargs {
    /// Exact source `enable_thinking` input; omission leaves it undefined.
    /// A present null or nonboolean value is rejected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
}

impl<'de> Deserialize<'de> for ChatTemplateKwargs {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectOnly;
        impl<'de> serde::de::Visitor<'de> for ObjectOnly {
            type Value = ChatTemplateKwargs;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an object with an optional boolean enable_thinking")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut map: M,
            ) -> Result<Self::Value, M::Error> {
                let mut enable_thinking = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key != "enable_thinking" {
                        return Err(serde::de::Error::unknown_field(&key, &["enable_thinking"]));
                    }
                    if enable_thinking.is_some() {
                        return Err(serde::de::Error::duplicate_field("enable_thinking"));
                    }
                    enable_thinking = Some(map.next_value::<bool>()?);
                }
                Ok(ChatTemplateKwargs { enable_thinking })
            }
        }
        // Derived structs also accept sequences. The extension is object-only.
        deserializer.deserialize_map(ObjectOnly)
    }
}

/// `POST /v1/chat/completions` request body. A `null` field is absent.
/// See [`REQUEST_FIELDS`] for how each field is treated.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatRequest {
    /// Requested model id (validated against the served model).
    pub model: String,
    /// Conversation messages.
    pub messages: Vec<RequestMessage>,
    /// Optional Tritium source-template extension. Omission, null and an empty
    /// object preserve source defaults. Explicit controls require source support.
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// Stream the response as SSE deltas.
    #[serde(default)]
    pub stream: bool,
    /// OpenAI `stream_options` (only `include_usage` is meaningful here).
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// Return per-token logprobs.
    #[serde(default)]
    pub logprobs: bool,
    /// Number of top alternatives per token (0..=20; needs `logprobs: true`).
    #[serde(default)]
    pub top_logprobs: Option<u8>,
    /// Max new tokens to generate.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Sampling temperature (`0.0` = greedy).
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// Nucleus sampling cutoff.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// PRNG seed for reproducible sampling.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Stop sequence(s).
    #[serde(default)]
    pub stop: Option<StopField>,
    /// OpenAI's newer name for `max_tokens`.
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    /// Keep the `top_k` most likely tokens (llama.cpp extension; `<= 0` disables).
    #[serde(default)]
    pub top_k: Option<i64>,
    /// Min-p cutoff relative to the most likely token (llama.cpp extension).
    #[serde(default)]
    pub min_p: Option<f32>,
    /// Number of choices (only 1).
    #[serde(default)]
    pub n: Option<u32>,
    /// Presence penalty (only 0).
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// Frequency penalty (only 0).
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// Repetition penalty (llama.cpp extension; only 1).
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    /// Token logit bias (only empty).
    #[serde(default)]
    pub logit_bias: Option<Value>,
    /// Output format (only `{"type":"text"}`).
    #[serde(default)]
    pub response_format: Option<Value>,
    /// Tool definitions (only empty, until tools land).
    #[serde(default)]
    pub tools: Option<Value>,
    /// Tool choice (only `"none"`/`"auto"` without tools).
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Deprecated function definitions (only empty).
    #[serde(default)]
    pub functions: Option<Value>,
    /// Deprecated function choice (only `"none"`/`"auto"`).
    #[serde(default)]
    pub function_call: Option<Value>,
    /// Output modalities (only `["text"]`).
    #[serde(default)]
    pub modalities: Option<Value>,
    /// Audio output parameters (unsupported).
    #[serde(default)]
    pub audio: Option<Value>,
    /// Reasoning effort (unsupported; use `chat_template_kwargs`).
    #[serde(default)]
    pub reasoning_effort: Option<Value>,
    /// Response verbosity (unsupported).
    #[serde(default)]
    pub verbosity: Option<Value>,
    /// Web search (unsupported).
    #[serde(default)]
    pub web_search_options: Option<Value>,
}

impl Default for ChatRequest {
    /// The wire defaults of an empty request (temperature 1).
    fn default() -> Self {
        Self {
            model: String::new(),
            messages: Vec::new(),
            chat_template_kwargs: None,
            stream: false,
            stream_options: None,
            logprobs: false,
            top_logprobs: None,
            max_tokens: None,
            temperature: default_temperature(),
            top_p: None,
            seed: None,
            stop: None,
            max_completion_tokens: None,
            top_k: None,
            min_p: None,
            n: None,
            presence_penalty: None,
            frequency_penalty: None,
            repeat_penalty: None,
            logit_bias: None,
            response_format: None,
            tools: None,
            tool_choice: None,
            functions: None,
            function_call: None,
            modalities: None,
            audio: None,
            reasoning_effort: None,
            verbosity: None,
            web_search_options: None,
        }
    }
}

fn empty_list(value: &Value) -> bool {
    value.as_array().is_some_and(Vec::is_empty)
}

fn none_or_auto(value: &Value) -> bool {
    matches!(value.as_str(), Some("none" | "auto"))
}

impl ChatRequest {
    /// The first `NeutralOnly` field (in [`REQUEST_FIELDS`] order) set to a
    /// value this engine does not implement, as `(field, message)`. `None`
    /// means the request has no refused field. A `null` is absent.
    #[must_use]
    pub fn refused_field(&self) -> Option<(&'static str, String)> {
        fn refuse(field: &'static str, why: &str) -> Option<(&'static str, String)> {
            Some((field, format!("{field} is not supported: {why}")))
        }
        fn set(value: &Option<Value>) -> Option<&Value> {
            value.as_ref().filter(|v| !v.is_null())
        }
        if self.n.is_some_and(|n| n != 1) {
            return refuse("n", "only n = 1 is implemented");
        }
        if self.presence_penalty.is_some_and(|v| v != 0.0) {
            return refuse("presence_penalty", "only 0 is implemented");
        }
        if self.frequency_penalty.is_some_and(|v| v != 0.0) {
            return refuse("frequency_penalty", "only 0 is implemented");
        }
        if self.repeat_penalty.is_some_and(|v| v != 1.0) {
            return refuse("repeat_penalty", "only 1 is implemented");
        }
        if set(&self.logit_bias).is_some_and(|v| v.as_object().is_none_or(|m| !m.is_empty())) {
            return refuse("logit_bias", "only an empty map is implemented");
        }
        if set(&self.response_format)
            .is_some_and(|v| v.get("type").and_then(Value::as_str) != Some("text"))
        {
            return refuse(
                "response_format",
                "only {\"type\":\"text\"} is implemented; JSON modes are not",
            );
        }
        let tools = set(&self.tools).is_some_and(|v| !empty_list(v));
        if tools {
            return refuse(
                "tools",
                "this engine does not implement tool calls yet; omit tools or send []",
            );
        }
        if set(&self.tool_choice).is_some_and(|v| !none_or_auto(v)) {
            return refuse(
                "tool_choice",
                "without tools only \"none\" or \"auto\" is accepted",
            );
        }
        if set(&self.functions).is_some_and(|v| !empty_list(v)) {
            return refuse("functions", "this engine does not implement function calls");
        }
        if set(&self.function_call).is_some_and(|v| !none_or_auto(v)) {
            return refuse("function_call", "only \"none\" or \"auto\" is accepted");
        }
        if set(&self.modalities).is_some_and(|v| {
            v.as_array()
                .is_none_or(|m| m.iter().any(|x| x.as_str() != Some("text")))
        }) {
            return refuse("modalities", "only [\"text\"] is implemented");
        }
        for (field, value) in [
            ("audio", &self.audio),
            ("reasoning_effort", &self.reasoning_effort),
            ("verbosity", &self.verbosity),
            ("web_search_options", &self.web_search_options),
        ] {
            if set(value).is_some() {
                return refuse(field, "send null or omit it");
            }
        }
        None
    }
    /// [`refused_field`](Self::refused_field) for a greedy-only route, with
    /// [`GREEDY_ONLY_FIELDS`] applied over [`REQUEST_FIELDS`], in table order.
    /// `temperature` must hold the request's own value, or 0 when the request
    /// omitted it (the route's default); the wire default of 1 would be
    /// refused.
    #[must_use]
    pub fn refused_field_greedy_only(&self) -> Option<(&'static str, String)> {
        if self.temperature != 0.0 {
            return Some((
                "temperature",
                format!(
                    "temperature {} is not supported: this model decodes greedily only; \
                     send temperature 0 or omit it",
                    self.temperature
                ),
            ));
        }
        if self.logprobs {
            return Some((
                "logprobs",
                "logprobs is not supported: this model does not return logprobs".into(),
            ));
        }
        if self.top_logprobs.is_some() {
            return Some((
                "top_logprobs",
                "top_logprobs is not supported: this model does not return logprobs".into(),
            ));
        }
        self.refused_field()
    }
}

/// Token accounting returned with a completion.
#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Generated token count.
    pub completion_tokens: usize,
    /// Sum of the two.
    pub total_tokens: usize,
}

/// One non-streaming choice.
#[derive(Debug, Clone, Serialize)]
pub struct Choice {
    /// Choice index (always 0 — we return a single completion).
    pub index: u32,
    /// The assistant message.
    pub message: ChatMessage,
    /// Why generation stopped (`"stop"` / `"length"`).
    pub finish_reason: String,
    /// Per-token logprobs, present only when the request asked.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogprobs>,
}

/// OpenAI `choices[].logprobs` object.
#[derive(Debug, Clone, Serialize)]
pub struct ChoiceLogprobs {
    /// One entry per emitted completion token.
    pub content: Vec<TokenLogprob>,
}

/// One token's logprob record.
#[derive(Debug, Clone, Serialize)]
pub struct TokenLogprob {
    /// The token's text.
    pub token: String,
    /// Its log-probability.
    pub logprob: f32,
    /// UTF-8 bytes of `token` (OpenAI convention).
    pub bytes: Vec<u8>,
    /// The top-k alternatives (may include the sampled token itself).
    pub top_logprobs: Vec<TopLogprob>,
}

/// One alternative in `top_logprobs`.
#[derive(Debug, Clone, Serialize)]
pub struct TopLogprob {
    /// The alternative token's text.
    pub token: String,
    /// Its log-probability.
    pub logprob: f32,
    /// UTF-8 bytes of `token`.
    pub bytes: Vec<u8>,
}

/// `object: "chat.completion"` — the non-streaming response.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletion {
    /// Completion id (`chatcmpl-...`).
    pub id: String,
    /// Always `"chat.completion"`.
    pub object: &'static str,
    /// Unix creation time (seconds).
    pub created: u64,
    /// Served model id.
    pub model: String,
    /// The (single) choice.
    pub choices: Vec<Choice>,
    /// Token usage.
    pub usage: Usage,
}

/// A streaming delta (role on the first chunk, then content).
#[derive(Debug, Clone, Default, Serialize)]
pub struct Delta {
    /// Set only on the first chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Incremental content (absent on the role-first and terminal chunks).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

/// One streaming choice (a delta + an optional terminal finish_reason).
#[derive(Debug, Clone, Serialize)]
pub struct ChunkChoice {
    /// Choice index (always 0).
    pub index: u32,
    /// The incremental delta.
    pub delta: Delta,
    /// `null` until the terminal chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// This chunk's token logprobs, when the request asked.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChoiceLogprobs>,
}

/// `object: "chat.completion.chunk"` — one SSE `data:` payload.
#[derive(Debug, Clone, Serialize)]
pub struct ChatChunk {
    /// Completion id (stable across all chunks of one response).
    pub id: String,
    /// Always `"chat.completion.chunk"`.
    pub object: &'static str,
    /// Unix creation time (seconds), stable across chunks.
    pub created: u64,
    /// Served model id.
    pub model: String,
    /// The (single) choice delta. Empty on the final usage chunk when the
    /// client asked for `stream_options.include_usage` (OpenAI convention).
    pub choices: Vec<ChunkChoice>,
    /// Token accounting, present only on the final chunk when
    /// `stream_options.include_usage` was requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// OpenAI `stream_options` request object.
#[derive(Debug, Clone, Copy, Default, serde::Deserialize)]
pub struct StreamOptions {
    /// Emit a final pre-`[DONE]` chunk with empty `choices` and `usage`.
    #[serde(default)]
    pub include_usage: bool,
}

/// `GET /v1/models` entry.
#[derive(Debug, Clone, Serialize)]
pub struct ModelEntry {
    /// Model id.
    pub id: String,
    /// Always `"model"`.
    pub object: &'static str,
    /// Unix creation time (seconds).
    pub created: u64,
    /// Owner (`"tritium"`).
    pub owned_by: &'static str,
}

/// `GET /v1/models` response.
#[derive(Debug, Clone, Serialize)]
pub struct ModelList {
    /// Always `"list"`.
    pub object: &'static str,
    /// The served models (one).
    pub data: Vec<ModelEntry>,
}

/// The body of an OpenAI error response.
#[derive(Debug, Clone, Serialize)]
pub struct ApiErrorBody {
    /// Human-readable message.
    pub message: String,
    /// Error class (`invalid_request_error`, `model_not_found`, ...).
    #[serde(rename = "type")]
    pub kind: String,
    /// Offending request field, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    /// Machine-readable code, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// `{ "error": { ... } }` envelope.
#[derive(Debug, Clone, Serialize)]
pub struct ApiError {
    /// The error body.
    pub error: ApiErrorBody,
}

impl ApiError {
    /// Build an error envelope.
    #[must_use]
    pub fn new(kind: &str, message: impl Into<String>, param: Option<&str>) -> Self {
        Self {
            error: ApiErrorBody {
                message: message.into(),
                kind: kind.to_owned(),
                param: param.map(str::to_owned),
                code: None,
            },
        }
    }
}

#[cfg(test)]
mod chat_controls_tests {
    use super::*;
    use serde_json::{Value, json};

    #[test]
    fn omitted_null_empty_and_boolean_controls_preserve_typed_meaning() {
        for value in [
            None,
            Some(Value::Null),
            Some(json!({})),
            Some(json!({"enable_thinking":true})),
            Some(json!({"enable_thinking":false})),
        ] {
            let mut body = json!({"model":"m","messages":[],"opaque_vendor_field":42});
            if let Some(value) = value {
                body["chat_template_kwargs"] = value;
            }
            let request: ChatRequest = serde_json::from_value(body.clone()).unwrap();
            assert_eq!(
                request.chat_template_kwargs.and_then(|v| v.enable_thinking),
                body["chat_template_kwargs"]["enable_thinking"].as_bool()
            );
        }
        assert_eq!(
            serde_json::to_value(ChatTemplateKwargs::default()).unwrap(),
            json!({})
        );
    }

    #[test]
    fn nested_controls_reject_unknown_duplicate_null_and_nonboolean_values() {
        for value in [
            json!(false),
            json!([]),
            json!({"enable_thinking":null}),
            json!({"enable_thinking":"false"}),
            json!({"enable_thinking":0}),
            json!({"enable_thinking":[]}),
            json!({"messages":[]}),
            json!({"enable_thinking":false,"tools":[]}),
        ] {
            assert!(
                serde_json::from_value::<ChatRequest>(
                    json!({"model":"m","messages":[],"chat_template_kwargs":value.clone()})
                )
                .is_err(),
                "accepted malformed controls: {value}"
            );
        }
        for body in [
            r#"{"model":"m","messages":[],"chat_template_kwargs":{"enable_thinking":false,"enable_thinking":true}}"#,
            r#"{"model":"m","messages":[],"chat_template_kwargs":null,"chat_template_kwargs":{}}"#,
        ] {
            assert!(serde_json::from_str::<ChatRequest>(body).is_err());
        }
    }
}

//! Qwen4 function calls. Only the model's control tokens can begin a call.
//! Parse a complete record before exposing any arguments to a caller.
use super::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

#[derive(serde::Deserialize)]
pub(super) struct Wire {
    #[serde(default)]
    pub(super) tritium_session: Option<String>,
    #[serde(default)]
    pub(super) temperature: Option<f32>,
    messages: Vec<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(flatten)]
    fields: serde_json::Map<String, Value>,
}

pub(super) struct Functions {
    messages: Vec<Value>,
    tools: Vec<Value>,
    required: bool,
    parallel: bool,
    thinking: bool,
}

fn valid(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

type Invalid = (&'static str, &'static str);
const TOOLS: Invalid = ("tools", "tools must be unique named function definitions");
const CHOICE: Invalid = ("tool_choice", "tool_choice must select an offered function");
const HISTORY: Invalid = (
    "messages",
    "messages must contain complete tool calls and matching results",
);

impl Wire {
    pub(super) fn prepare(mut self) -> Result<(ChatRequest, Option<Functions>), Invalid> {
        let mut history = false;
        let mut pending = BTreeSet::new();
        let mut ids = BTreeSet::new();
        for m in &mut self.messages {
            let role = m["role"].as_str().ok_or(HISTORY)?.to_owned();
            if !matches!(
                role.as_str(),
                "system" | "developer" | "user" | "assistant" | "tool"
            ) {
                return Err(HISTORY);
            }
            if role == "tool" {
                if !pending.remove(m["tool_call_id"].as_str().ok_or(HISTORY)?) {
                    return Err(HISTORY);
                }
            } else if !pending.is_empty() {
                return Err(HISTORY);
            }
            if !m["tool_calls"].is_null() {
                if role != "assistant" {
                    return Err(HISTORY);
                }
                for c in m["tool_calls"].as_array_mut().ok_or(HISTORY)? {
                    history = true;
                    let id = c["id"]
                        .as_str()
                        .filter(|v| !v.is_empty())
                        .ok_or(HISTORY)?
                        .to_owned();
                    if !ids.insert(id.clone())
                        || c["type"] != "function"
                        || !c["function"]["name"].as_str().is_some_and(valid)
                    {
                        return Err(HISTORY);
                    }
                    pending.insert(id);
                    let args = &mut c["function"]["arguments"];
                    if let Some(s) = args.as_str() {
                        *args = serde_json::from_str(s).map_err(|_| HISTORY)?;
                    }
                    if !args.as_object().is_some_and(|a| a.keys().all(|k| valid(k))) {
                        return Err(HISTORY);
                    }
                }
                if m["content"].is_null() {
                    m["content"] = json!("");
                }
            }
        }
        if !pending.is_empty() {
            return Err(HISTORY);
        }
        self.fields
            .insert("messages".into(), Value::Array(self.messages.clone()));
        let mut req: ChatRequest = serde_json::from_value(Value::Object(self.fields))
            .map_err(|_| ("messages", "invalid chat request"))?;
        let mut tools = match req.tools.take() {
            None => Vec::new(),
            Some(Value::Array(a)) if a.len() <= 128 => a,
            _ => return Err(TOOLS),
        };
        let mut names = BTreeSet::new();
        for tool in &tools {
            let f = &tool["function"];
            if f["strict"] == true {
                return Err((
                    "tools",
                    "tools with strict JSON Schema enforcement are unsupported",
                ));
            }
            let name = f["name"].as_str().filter(|s| valid(s)).ok_or(TOOLS)?;
            if tool["type"] != "function"
                || !names.insert(name)
                || (!f["parameters"].is_null() && !f["parameters"].is_object())
            {
                return Err(TOOLS);
            }
        }
        let mut required = false;
        match req.tool_choice.take() {
            None => (),
            Some(Value::String(s)) if s == "auto" => (),
            Some(Value::String(s)) if s == "none" => tools.clear(),
            Some(Value::String(s)) if s == "required" && !tools.is_empty() => required = true,
            Some(choice) if choice["type"] == "function" => {
                tools.retain(|t| t["function"]["name"] == choice["function"]["name"]);
                if tools.is_empty() {
                    return Err(CHOICE);
                }
                required = true;
            }
            _ => return Err(CHOICE),
        }
        if !history && tools.is_empty() {
            return Ok((req, None));
        }
        for (m, row) in self.messages.iter_mut().zip(&req.messages) {
            m["content"] = json!(row.content.text().map_err(|_| HISTORY)?);
            if m["content"]
                .as_str()
                .is_some_and(|s| s.contains("<|im_start|>") || s.contains("<|im_end|>"))
            {
                return Err(HISTORY);
            }
        }
        if required {
            self.messages.insert(0,json!({
                "role":"system",
                "content":"You must call an offered function now. Return the tool call in the specified format."
            }));
        }
        let thinking = req
            .chat_template_kwargs
            .as_ref()
            .and_then(|x| x.enable_thinking)
            .unwrap_or(false);
        Ok((
            req,
            Some(Functions {
                messages: self.messages,
                tools,
                required,
                thinking,
                parallel: self.parallel_tool_calls.unwrap_or(true),
            }),
        ))
    }
}

// Validate the supported subset recursively before emitting a whole call.
// Strict mode is still refused: this is not a full JSON Schema implementation.
fn matches_schema(value: &Value, schema: &Value) -> bool {
    if let Some(allowed) = schema.as_bool() {
        return allowed;
    }
    if schema["enum"]
        .as_array()
        .is_some_and(|items| !items.contains(value))
        || schema
            .get("const")
            .is_some_and(|expected| expected != value)
    {
        return false;
    }
    if let Some(ty) = schema["type"].as_str() {
        let valid = match ty {
            "integer" => value.is_i64() || value.is_u64(),
            "number" => value.is_number(),
            "boolean" => value.is_boolean(),
            "string" => value.is_string(),
            "null" => value.is_null(),
            "object" => value.is_object(),
            "array" => value.is_array(),
            _ => false,
        };
        if !valid {
            return false;
        }
    }
    if let Some(fields) = value.as_object() {
        if schema["required"].as_array().is_some_and(|keys| {
            keys.iter()
                .any(|k| !k.as_str().is_some_and(|key| fields.contains_key(key)))
        }) {
            return false;
        }
        return fields.iter().all(|(k, v)| {
            matches_schema(
                v,
                schema["properties"]
                    .get(k)
                    .unwrap_or(&schema["additionalProperties"]),
            )
        });
    }
    if let Some(items) = value.as_array() {
        let len = items.len() as u64;
        return schema["minItems"].as_u64().is_none_or(|n| len >= n)
            && schema["maxItems"].as_u64().is_none_or(|n| len <= n)
            && items.iter().all(|v| matches_schema(v, &schema["items"]));
    }
    true
}

fn typed(raw: &str, schema: &Value) -> Option<Value> {
    let value = match schema["type"].as_str() {
        Some("string") | None => Value::String(raw.to_owned()),
        _ => serde_json::from_str(raw).ok()?,
    };
    matches_schema(&value, schema).then_some(value)
}

fn parse(body: &str, tools: &[Value]) -> Option<(String, String)> {
    let (name, mut content) = body.trim().strip_prefix("<function=")?.split_once('>')?;
    let f = &tools.iter().find(|t| t["function"]["name"] == name)?["function"];
    let schema = &f["parameters"];
    content = content.trim().strip_suffix("</function>")?.trim();
    let mut args = BTreeMap::new();
    while !content.is_empty() {
        let (key, rest) = content.strip_prefix("<parameter=")?.split_once('>')?;
        if !valid(key)
            || (schema["additionalProperties"] == false && schema["properties"].get(key).is_none())
        {
            return None;
        }
        let (raw, rest) = rest.split_once("</parameter>")?;
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        if args
            .insert(key, typed(raw, &schema["properties"][key])?)
            .is_some()
        {
            return None;
        }
        content = rest.trim_start();
    }
    let obj = serde_json::to_value(&args).ok()?;
    if !matches_schema(&obj, schema) {
        return None;
    }
    Some((name.to_owned(), serde_json::to_string(&args).ok()?))
}

impl Functions {
    pub(super) fn render(
        &self,
        tok: &dyn Tokenizer,
        thinking: bool,
        limit: usize,
    ) -> Result<Option<String>, String> {
        tok.render_functions(&self.messages, &self.tools, thinking, limit)
            .map(Some)
            .map_err(|e| e.to_string())
    }

    pub(super) fn response(
        self,
        st: &AppState,
        rx: mpsc::Receiver<GenEvent>,
        req: ChatRequest,
        prompt: usize,
        started: Instant,
    ) -> ResponseFuture {
        let tok = st.tok.clone();
        let metrics = st.metrics.clone();
        let mut rx = StreamEventReceiver::new(rx, started, st.request_timeout, metrics.clone());
        let id = format!("{}-{}", now_secs(), make_id());
        let created = now_secs();
        let mut guard = GenerationMetricsGuard::with_start(metrics.clone(), started);
        let mut output = Output::new(
            self,
            tok,
            req.stop.map(StopField::into_vec).unwrap_or_default(),
            &id,
        );
        let mut count = 0;
        let mut next_token = move || {
            guard.observe_first_token();
            metrics.tokens_out.fetch_add(1, Ordering::Relaxed);
        };
        Box::pin(async move {
            if req.stream {
                let disconnect = StreamDisconnectGuard {
                    metrics: rx.metrics.clone(),
                    completed: false,
                    deadline_state: rx.state.clone(),
                };
                let stream = async_stream::stream! {
                    let mut disconnect=disconnect;
                    yield Ok::<Event,std::convert::Infallible>(sse_data(&role_chunk(&id,created,&req.model)));
                    let mut failed=false;
                    let mut finish=FinishReason::Stop;
                    loop {
                        match rx.recv().await {
                            Ok(Some(GenEvent::Token(t,_)))=>{
                                if t==output.tok.eos(){continue}
                                next_token();
                                count+=1;
                                let Some((text,stop))=output.push(t) else {failed=true;break;};
                                if !text.is_empty(){yield Ok(sse_data(&content_chunk(&id,created,&req.model,&text)));}
                                if stop {break;}
                            }
                            Ok(Some(GenEvent::Done(reason)))=>{finish=reason;break;}
                            Err(())=>{ failed=true;yield Ok(Event::default().data(serde_json::to_string(&request_timeout_error()).unwrap_or_default()));break;}
                            _=>{failed=true;break;}
                        }
                    }
                    rx.finish().await;
                    if let Some(tail)=output.end().filter(|_|!failed){
                        if !tail.is_empty(){yield Ok(sse_data(&content_chunk(&id,created,&req.model,&tail)));}
                        for (index,call) in output.calls.iter().enumerate(){
                            let mut delta=call.clone();
                            delta["index"]=json!(index);
                            yield Ok(Event::default().data(json!({"id":id,"object":"chat.completion.chunk","created":created,"model":req.model,"choices":[{"index":0,"delta":{"tool_calls":[delta]},"finish_reason":null}]}).to_string()));
                        }
                        let mut end=terminal_chunk(&id,created,&req.model,finish);
                        if !output.calls.is_empty(){end.choices[0].finish_reason=Some("tool_calls".into());}
                        yield Ok(sse_data(&end));
                        if req.stream_options.is_some_and(|x|x.include_usage){
                            yield Ok(sse_data(&crate::sse::usage_chunk(&id,created,&req.model,prompt,count)));
                        }
                    }else{
                        yield Ok(sse_data(&error_chunk(&id,created,&req.model)));
                    }
                    disconnect.completed=true;
                    yield Ok(Event::default().data("[DONE]"));
                };
                return Sse::new(stream)
                    .keep_alive(KeepAlive::default())
                    .into_response();
            }
            let mut content = String::new();
            let finish = loop {
                match rx.recv().await {
                    Ok(Some(GenEvent::Token(t, _))) => {
                        if t == output.tok.eos() {
                            continue;
                        }
                        next_token();
                        count += 1;
                        let Some((text, stop)) = output.push(t) else {
                            return invalid_call();
                        };
                        content.push_str(&text);
                        if stop {
                            break FinishReason::Stop;
                        }
                    }
                    Ok(Some(GenEvent::Done(reason))) => break reason,
                    Err(()) => {
                        return (StatusCode::REQUEST_TIMEOUT, Json(request_timeout_error()))
                            .into_response();
                    }
                    _ => {
                        return api_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "server_error",
                            "tool generation failed",
                            None,
                        );
                    }
                }
            };
            rx.finish().await;
            let Some(tail) = output.end() else {
                return invalid_call();
            };
            content.push_str(&tail);
            let mut message = json!({"role":"assistant","content":content});
            let mut reason = finish.as_str();
            if !output.calls.is_empty() {
                message["tool_calls"] = Value::Array(output.calls);
                reason = "tool_calls";
            }
            Json(json!({"id":id,"object":"chat.completion","created":created,"model":req.model,"choices":[{"index":0,"message":message,"finish_reason":reason}],"usage":{"prompt_tokens":prompt,"completion_tokens":count,"total_tokens":prompt+count}})).into_response()
        })
    }
}

type ResponseFuture = Pin<Box<dyn std::future::Future<Output = Response> + Send>>;

fn invalid_call() -> Response {
    api_error(
        StatusCode::UNPROCESSABLE_ENTITY,
        "invalid_tool_call",
        "incomplete, unknown or malformed tool call",
        Some("tools"),
    )
}

struct Output {
    spec: Functions,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    detok: IncrementalDetok,
    matcher: StopMatcher,
    id: String,
    calls: Vec<Value>,
    body: Option<Vec<u32>>,
    thinking: bool,
}

impl Output {
    fn new(
        spec: Functions,
        tok: Arc<dyn Tokenizer + Send + Sync>,
        stops: Vec<String>,
        id: &str,
    ) -> Self {
        Self {
            thinking: spec.thinking,
            spec,
            detok: IncrementalDetok::new(tok.clone()),
            tok,
            matcher: StopMatcher::new(stops),
            id: id.into(),
            calls: Vec::new(),
            body: None,
        }
    }

    fn push(&mut self, t: u32) -> Option<(String, bool)> {
        match t {
            248068 if self.body.is_none() => self.thinking = true,
            248069 if self.body.is_none() => self.thinking = false,
            _ if self.thinking => (),
            248058 => {
                if self.body.is_some()
                    || self.spec.tools.is_empty()
                    || (!self.spec.parallel && !self.calls.is_empty())
                {
                    return None;
                }
                self.body = Some(Vec::new());
            }
            248059 => {
                let body = self.tok.decode_functions(&self.body.take()?).ok()?;
                let (name, args) = parse(&body, &self.spec.tools)?;
                self.calls.push(json!({"id":format!("call_{}_{}",self.id,self.calls.len()),"type":"function","function":{"name":name,"arguments":args}}));
            }
            _ => {
                if let Some(buf) = &mut self.body {
                    buf.push(t);
                } else {
                    return Some(self.matcher.feed(&self.detok.push(t, false).ok()?));
                }
            }
        }
        Some((String::new(), false))
    }

    fn end(&mut self) -> Option<String> {
        if self.body.is_some() || (self.spec.required && self.calls.is_empty()) {
            return None;
        }
        let (mut tail, _) = self
            .matcher
            .feed(&self.detok.push(self.tok.eos(), true).ok()?);
        tail.push_str(&self.matcher.flush());
        Some(tail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_arguments_must_match_before_delivery() {
        let schema = json!({"type":"array","minItems":1,"items":{"type":"object","required":["id"],"properties":{"id":{"type":"integer","enum":[2,3]}},"additionalProperties":false}});
        assert!(typed(r#"[{"id":3}]"#, &schema).is_some());
        for bad in [
            "[]",
            "[{}]",
            r#"[{"id":1}]"#,
            r#"[{"id":"2"}]"#,
            r#"[{"id":2,"extra":true}]"#,
        ] {
            assert!(typed(bad, &schema).is_none());
        }
    }

    fn tool() -> Value {
        json!({"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"id":{"type":"integer"},"city":{"type":"string"}},"required":["id"],"additionalProperties":false}}})
    }
    #[test]
    fn function_parameters_are_typed_and_bound_to_the_offer() {
        let tools = [tool()];
        let (name,args)=parse("<function=lookup>\n<parameter=id>\n3\n</parameter>\n<parameter=city>\nNew York\n</parameter>\n</function>",&tools).unwrap();
        assert_eq!(name, "lookup");
        assert_eq!(
            serde_json::from_str::<Value>(&args).unwrap(),
            json!({"city":"New York","id":3})
        );
        for bad in [
            "<function=lookup></function>",
            "<function=x><parameter=id>3</parameter></function>",
            "<function=lookup><parameter=id>3",
            "<function=lookup><parameter=id>bad</parameter></function>",
            "<function=lookup><parameter=id>3</parameter><parameter=id>4</parameter></function>",
            "<function=lookup><parameter=id>3</parameter><parameter=bad>2</parameter></function>",
        ] {
            assert!(parse(bad, &tools).is_none(), "{bad}");
        }
    }

    #[test]
    fn validates_tool_history_and_named_choice() {
        let mut wire = json!({"model":"q","messages":[{"role":"assistant","content":null,"tool_calls":[{"type":"function","id":"abc","function":{"name":"lookup","arguments":"{\"id\":4}"}}]},{"role":"tool","content":"ok","tool_call_id":"abc"}],"tools":[tool()],"tool_choice":{"type":"function","function":{"name":"lookup"}}});
        let prepare = |v: Value| serde_json::from_value::<Wire>(v).unwrap().prepare();
        let (_, spec) = prepare(wire.clone()).unwrap();
        let spec = spec.unwrap();
        assert!(spec.required);
        assert_eq!(
            spec.messages[1]["tool_calls"][0]["function"]["arguments"]["id"],
            4
        );
        wire["tool_choice"]["function"]["name"] = json!("unoffered");
        assert_eq!(prepare(wire.clone()).err(), Some(CHOICE));
        wire["tool_choice"] = json!("none");
        assert!(prepare(wire.clone()).unwrap().1.unwrap().tools.is_empty());
        wire["messages"][1]["tool_call_id"] = json!("wrong");
        assert_eq!(prepare(wire).err(), Some(HISTORY));
    }

    #[test]
    fn control_tokens_cannot_leak_partial_or_unoffered_calls() {
        struct Bytes;
        impl Tokenizer for Bytes {
            fn encode(&self, _: &str) -> Result<Vec<u32>, tritium_nn::NnError> {
                unreachable!()
            }
            fn decode(&self, v: &[u32]) -> Result<String, tritium_nn::NnError> {
                Ok(v.iter().filter_map(|&id| char::from_u32(id)).collect())
            }
            fn eos(&self) -> u32 {
                0
            }
            fn bos(&self) -> u32 {
                1
            }
        }
        let spec = Functions {
            tools: vec![tool()],
            messages: vec![],
            required: true,
            parallel: true,
            thinking: false,
        };
        let mut out = Output::new(spec, Arc::new(Bytes), vec![], "test");
        out.push(248058).unwrap();
        assert!(out.end().is_none());
        let call = "<function=lookup><parameter=id>4</parameter></function>";
        for c in call.bytes() {
            assert_eq!(out.push(u32::from(c)).unwrap(), (String::new(), false));
        }
        out.push(248059).unwrap();
        assert_eq!(out.calls[0]["function"]["arguments"], r#"{"id":4}"#);
        assert!(out.end().is_some());
        out.spec.parallel = false;
        assert!(out.push(248058).is_none());
    }
}

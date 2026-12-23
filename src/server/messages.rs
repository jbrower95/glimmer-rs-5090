// Anthropic Messages. Both wire formats use the same tool policy and
// commit tool blocks only after the parser reports a complete turn.
use super::*;

#[derive(Default)]
pub(super) struct Policy {
    required: bool,
    named: Option<String>,
    single: bool,
    disabled: bool,
}

pub(super) fn prepare(req: &JsonValue) -> Result<(JsonValue, Policy), String> {
    let mut oai = anthropic_to_openai_req(req);
    let mut policy = Policy::default();
    let Some(choice) = req.get("tool_choice").filter(|x| !x.is_null()) else {
        return Ok((oai, policy));
    };
    let kind = choice["type"]
        .as_str()
        .ok_or("tool_choice requires a type")?;
    let tools = oai["tools"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    if let Some(value) = choice.get("disable_parallel_tool_use") {
        policy.single = value
            .as_bool()
            .ok_or("disable_parallel_tool_use must be boolean")?;
    }
    let mapped = match kind {
        "auto" => json!("auto"),
        "none" => {
            policy.disabled = true;
            json!("none")
        }
        "any" if !tools.is_empty() => {
            policy.required = true;
            json!("required")
        }
        "any" => return Err("tool_choice any requires tools".into()),
        "tool" => {
            let name = choice["name"]
                .as_str()
                .filter(|v| !v.is_empty())
                .ok_or("tool_choice tool requires a name")?;
            if !tools.iter().any(|t| t["function"]["name"] == name) {
                return Err("tool_choice names an undeclared tool".into());
            }
            policy.required = true;
            policy.named = Some(name.into());
            json!({"type":"function","function":{"name":name}})
        }
        _ => return Err("unsupported tool_choice type".into()),
    };
    oai["tool_choice"] = mapped;
    Ok((oai, policy))
}

impl Policy {
    fn check(&self, calls: &[ParsedToolCall]) -> Result<(), String> {
        if self.disabled && !calls.is_empty()
            || self.required && calls.is_empty()
            || self.single && calls.len() > 1
            || self
                .named
                .as_ref()
                .is_some_and(|name| calls.iter().any(|call| call.name != *name))
        {
            return Err("model response did not satisfy tool_choice".into());
        }
        Ok(())
    }
}

struct Turn {
    rx: mpsc::UnboundedReceiver<StreamMsg>,
    policy: Policy,
    calls: Vec<ParsedToolCall>,
}

enum Part {
    Text(&'static str, String),
    End(JsonValue, usize),
}

impl Turn {
    async fn next(&mut self) -> Result<Part, String> {
        while let Some(msg) = self.rx.recv().await {
            match msg {
                StreamMsg::Event(ParseEvent::Content(s)) | StreamMsg::RawText(s) => {
                    return Ok(Part::Text("text", s));
                }
                StreamMsg::Event(ParseEvent::Reasoning(s)) => return Ok(Part::Text("thinking", s)),
                StreamMsg::Event(ParseEvent::ToolCall(tc)) => self.calls.push(tc),
                StreamMsg::Error(e) => return Err(e),
                StreamMsg::Done {
                    finish_reason,
                    stop_sequence,
                    timings,
                } => {
                    let (reason, sequence) = if finish_reason == "length" {
                        self.calls.clear();
                        ("max_tokens", None)
                    } else {
                        self.policy.check(&self.calls)?;
                        if !self.calls.is_empty() {
                            ("tool_use", None)
                        } else if stop_sequence.is_some() {
                            ("stop_sequence", stop_sequence)
                        } else {
                            ("end_turn", None)
                        }
                    };
                    return Ok(Part::End(
                        json!({"stop_reason":reason,"stop_sequence":sequence}),
                        timings.predicted_n,
                    ));
                }
            }
        }
        Err("generation ended without a terminal event".into())
    }
}

fn error(message: String) -> JsonValue {
    json!({"type":"error","error":{"type":"api_error","message":message}})
}

pub(super) async fn respond(
    rx: mpsc::UnboundedReceiver<StreamMsg>,
    prompt_len: usize,
    stream: bool,
    policy: Policy,
) -> Response {
    let mut turn = Turn {
        rx,
        policy,
        calls: Vec::new(),
    };
    let mut message = json!({
        "id":format!("msg_{}", &uuid::Uuid::new_v4().simple().to_string()[..16]),
        "type":"message","role":"assistant","model":MODEL_ID,"content":[],
        "stop_reason":null,"stop_sequence":null,
        "usage":{"input_tokens":prompt_len,"output_tokens":0}
    });
    if stream {
        return Sse::new(events(turn, message))
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    let mut blocks: Vec<(&str, String)> = Vec::new();
    loop {
        match turn.next().await {
            Err(e) => return (StatusCode::SERVICE_UNAVAILABLE, Json(error(e))).into_response(),
            Ok(Part::Text(kind, text)) => {
                if let Some((prev, body)) = blocks.last_mut()
                    && *prev == kind
                {
                    body.push_str(&text);
                } else {
                    blocks.push((kind, text));
                }
            }
            Ok(Part::End(delta, count)) => {
                let mut content: Vec<_> = blocks
                    .into_iter()
                    .map(|(kind, s)| json!({"type":kind,(kind):s}))
                    .collect();
                content.extend(turn.calls.into_iter().map(
                    |tc| json!({"type":"tool_use","id":tc.id,"name":tc.name,"input":tc.arguments}),
                ));
                message["content"] = JsonValue::Array(content);
                message["stop_reason"] = delta["stop_reason"].clone();
                message["stop_sequence"] = delta["stop_sequence"].clone();
                message["usage"]["output_tokens"] = json!(count);
                return Json(message).into_response();
            }
        }
    }
}

struct Blocks {
    queue: VecDeque<JsonValue>,
    index: usize,
    open: Option<&'static str>,
}
impl Blocks {
    fn close(&mut self) {
        if self.open.take().is_some() {
            self.queue
                .push_back(json!({"type":"content_block_stop","index":self.index}));
            self.index += 1;
        }
    }
    fn start(&mut self, kind: &'static str, block: JsonValue) {
        self.close();
        self.open = Some(kind);
        self.queue.push_back(
            json!({"type":"content_block_start","index":self.index,"content_block":block}),
        );
    }
    fn delta(&mut self, delta: JsonValue) {
        self.queue
            .push_back(json!({"type":"content_block_delta","index":self.index,"delta":delta}));
    }
}

fn events(turn: Turn, message: JsonValue) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    let blocks = Blocks {
        queue: VecDeque::from([json!({"type":"message_start","message":message})]),
        index: 0,
        open: None,
    };
    futures_util::stream::unfold(
        (turn, blocks, false),
        |(mut turn, mut blocks, mut done)| async move {
            loop {
                if let Some(event) = blocks.queue.pop_front() {
                    let sse = SseEvent::default()
                        .event(event["type"].as_str().unwrap())
                        .data(event.to_string());
                    return Some((Ok(sse), (turn, blocks, done)));
                }
                if done {
                    return None;
                }
                match turn.next().await {
                    Ok(Part::Text(kind, text)) => {
                        if blocks.open != Some(kind) {
                            blocks.start(kind, json!({"type":kind,(kind):""}));
                        }
                        blocks.delta(json!({"type":format!("{kind}_delta"),(kind):text}));
                    }
                    Ok(Part::End(delta, count)) => {
                        blocks.close();
                        for tc in turn.calls.drain(..) {
                            blocks.start(
                                "tool_use",
                                json!({"type":"tool_use","name":tc.name,"id":tc.id,"input":{}}),
                            );
                            blocks.delta(json!({"type":"input_json_delta","partial_json":tc.arguments.to_string()}));
                            blocks.close();
                        }
                        blocks.queue.push_back(json!({"type":"message_delta","delta":delta,"usage":{"output_tokens":count}}));
                        blocks.queue.push_back(json!({"type":"message_stop"}));
                        done = true;
                    }
                    Err(e) => {
                        blocks.queue.push_back(error(e));
                        done = true;
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request_with(choice: JsonValue) -> JsonValue {
        json!({
            "tool_choice": choice,
            "tools": [
                {"name": "lookup", "input_schema": {"type": "object"}},
                {"name": "edit", "input_schema": {"type": "object"}}
            ]
        })
    }

    #[test]
    fn choices_are_checked_before_releasing_any_tool_blocks() {
        let call = ParsedToolCall {
            id: "one".into(),
            name: "lookup".into(),
            arguments: json!({}),
        };
        let pair = [
            call.clone(),
            ParsedToolCall {
                id: "two".into(),
                name: "edit".into(),
                arguments: json!({}),
            },
        ];
        let (mapped, none) = prepare(&request_with(json!({"type": "none"}))).unwrap();
        assert_eq!(mapped["tool_choice"], "none");
        assert!(none.check(&pair).is_err());
        assert!(none.check(&[]).is_ok());

        let (mapped, required) = prepare(&request_with(
            json!({"type":"any", "disable_parallel_tool_use":true}),
        ))
        .unwrap();
        assert_eq!(mapped["tool_choice"], "required");
        assert!(required.check(&[]).is_err());
        assert!(required.check(&pair).is_err());
        assert!(required.check(&pair[..1]).is_ok());

        let (mapped, named) =
            prepare(&request_with(json!({"type":"tool","name":"lookup"}))).unwrap();
        assert_eq!(mapped["tool_choice"]["function"]["name"], "lookup");
        assert!(named.check(&pair).is_err());
        assert!(named.check(&pair[..1]).is_ok());
        assert!(prepare(&request_with(json!({"type":"tool","name":"missing"}))).is_err());
    }
}

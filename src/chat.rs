#![allow(dead_code)]

use crate::basalt_loader::BasaltMmap;
use crate::tokenizer::{M_EOM, M_EOT, M_MESSAGE, M_START};
use chrono::Local;
use minijinja::{Environment, Error as MjError, ErrorKind, Value};
use regex::Regex;
use serde_json::{Map, Value as JsonValue, json};
use std::collections::HashMap;
use std::sync::OnceLock;

pub struct ChatRenderer {
    template_src: String,
}

// The template drops call IDs. Restore call order as well as names so two
// concurrent calls to the same tool remain distinguishable by position.
fn align_results(calls: &[JsonValue], results: &mut [JsonValue]) -> Result<(), String> {
    if results.is_empty() || calls.is_empty() {
        return Ok(());
    }
    let mut ids = HashMap::new();
    for (index, call) in calls.iter().enumerate() {
        if let Some(id) = call["id"].as_str().filter(|s| !s.is_empty()) {
            if ids.insert(id, index).is_some() {
                return Err("duplicate tool call ID within one assistant turn".into());
            }
        }
    }

    // Reserve identified results first. For legacy results without IDs,
    // match explicit names before assigning unnamed results in arrival order.
    let mut pending = Vec::with_capacity(results.len());
    for (index, result) in results.iter().enumerate() {
        let id = match &result["tool_call_id"] {
            JsonValue::Null => None,
            JsonValue::String(s) => Some(s.as_str()).filter(|s| !s.is_empty()),
            _ => return Err("tool_call_id must be a string".into()),
        };
        let name = result["name"].as_str().filter(|s| !s.is_empty());
        pending.push((index, id, name));
    }
    pending.sort_by_key(|(_, id, name)| (id.is_none(), name.is_none()));

    let mut order = vec![None; calls.len()];
    for (index, id, name) in pending {
        let slot = match (id, name) {
            (Some(id), _) => *ids.get(id).ok_or("unknown tool_call_id in tool result")?,
            (None, Some(name)) => calls
                .iter()
                .enumerate()
                .position(|(i, c)| order[i].is_none() && c["function"]["name"] == name)
                .ok_or("tool result name has no matching call")?,
            (None, None) => order
                .iter()
                .position(Option::is_none)
                .ok_or("more tool results than calls")?,
        };
        if order[slot].replace(index).is_some() {
            return Err("duplicate result for tool_call_id".into());
        }
        if name.is_some_and(|n| calls[slot]["function"]["name"] != n) {
            return Err("tool result name conflicts with tool_call_id".into());
        }
    }

    let mut ordered = Vec::with_capacity(results.len());
    for (call, index) in calls.iter().zip(order) {
        if let Some(index) = index {
            let mut result = results[index].take();
            result["name"] = call["function"]["name"].clone();
            ordered.push(result);
        }
    }
    results.swap_with_slice(&mut ordered);
    Ok(())
}

impl ChatRenderer {
    pub fn from_basalt(mf: &BasaltMmap) -> Result<Self, String> {
        let raw = mf
            .section_bytes("tokenizer/chat_template.jinja")
            .ok_or("missing tokenizer/chat_template.jinja")?;
        let s = std::str::from_utf8(raw)
            .map_err(|e| format!("chat_template utf8: {e}"))?
            // Strip HuggingFace training-only {% generation %} / {% endgeneration %} blocks
            .replace("{%- generation %}", "")
            .replace("{% generation %}", "")
            .replace("{%- endgeneration %}", "")
            .replace("{% endgeneration %}", "");
        Ok(Self { template_src: s })
    }

    pub fn render(
        &self,
        messages: &[JsonValue],
        tools: Option<&[JsonValue]>,
        reasoning_effort: Option<&str>,
        response_format: Option<&JsonValue>,
        add_generation_prompt: bool,
        forced_opening: Option<&str>,
    ) -> Result<String, String> {
        let mut norm_msgs: Vec<JsonValue> = Vec::with_capacity(messages.len());
        for m in messages {
            let mut obj = match m.as_object() {
                Some(o) => o.clone(),
                None => continue,
            };
            let role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role == "assistant" && obj.get("tool_calls").and_then(|v| v.as_array()).is_some() {
                let mut calls = Vec::new();
                for c in obj["tool_calls"].as_array().unwrap() {
                    let mut cobj = c.as_object().cloned().unwrap_or_default();
                    let mut fn_obj = cobj
                        .get("function")
                        .and_then(|v| v.as_object())
                        .cloned()
                        .unwrap_or_default();
                    if let Some(arg_str) = fn_obj.get("arguments").and_then(|v| v.as_str()) {
                        let parsed = if arg_str.trim().is_empty() {
                            JsonValue::Object(Map::new())
                        } else {
                            serde_json::from_str::<JsonValue>(arg_str)
                                .unwrap_or_else(|_| JsonValue::Object(Map::new()))
                        };
                        fn_obj.insert("arguments".into(), parsed);
                    } else if !fn_obj.contains_key("arguments") {
                        fn_obj.insert("arguments".into(), JsonValue::Object(Map::new()));
                    }
                    cobj.insert("function".into(), JsonValue::Object(fn_obj));
                    calls.push(JsonValue::Object(cobj));
                }
                obj.insert("tool_calls".into(), JsonValue::Array(calls));
            }
            norm_msgs.push(JsonValue::Object(obj));
        }

        // Scope IDs to the immediately following block of tool results.
        let mut rest = norm_msgs.as_mut_slice();
        while let Some((msg, tail)) = rest.split_first_mut() {
            rest = tail;
            if msg["role"] == "assistant"
                && let Some(calls) = msg["tool_calls"].as_array()
            {
                let n = rest.iter().take_while(|m| m["role"] == "tool").count();
                align_results(calls, &mut rest[..n])?;
            }
        }

        let effort = match reasoning_effort.unwrap_or("xhigh") {
            "none" | "minimal" | "low" => "low",
            "medium" => "medium",
            "high" => "high",
            _ => "xhigh",
        };

        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("strftime_now", |fmt: String| -> String {
            Local::now().format(&fmt).to_string()
        });
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, MjError> {
                Err(MjError::new(ErrorKind::InvalidOperation, msg))
            },
        );
        env.add_template("chat", &self.template_src)
            .map_err(|e| format!("jinja compile: {e}"))?;

        let tmpl = env.get_template("chat").unwrap();
        let mut ctx = Map::new();
        ctx.insert("messages".into(), JsonValue::Array(norm_msgs));
        ctx.insert(
            "bos_token".into(),
            JsonValue::String("<|begin_of_text|>".into()),
        );
        ctx.insert(
            "add_generation_prompt".into(),
            JsonValue::Bool(add_generation_prompt),
        );
        ctx.insert("reasoning_effort".into(), JsonValue::String(effort.into()));
        if let Some(t) = tools {
            if !t.is_empty() {
                ctx.insert("tools".into(), JsonValue::Array(t.to_vec()));
            }
        }
        if let Some(rf) = response_format {
            ctx.insert("response_format".into(), rf.clone());
        }

        let mut rendered = tmpl
            .render(json_to_mj(&JsonValue::Object(ctx)))
            .map_err(|e| format!("jinja render: {e}"))?;
        if let Some(fo) = forced_opening {
            rendered.push_str(fo);
        }
        Ok(rendered)
    }
}

fn json_to_mj(v: &JsonValue) -> Value {
    match v {
        JsonValue::Null => Value::from(()),
        JsonValue::Bool(b) => Value::from(*b),
        JsonValue::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::from(i)
            } else if let Some(u) = n.as_u64() {
                Value::from(u)
            } else {
                Value::from(n.as_f64().unwrap_or(0.0))
            }
        }
        JsonValue::String(s) => Value::from(s.as_str()),
        JsonValue::Array(arr) => {
            let items: Vec<Value> = arr.iter().map(json_to_mj).collect();
            Value::from(items)
        }
        JsonValue::Object(map) => {
            let mut bmap = std::collections::BTreeMap::new();
            for (k, val) in map {
                bmap.insert(k.clone(), json_to_mj(val));
            }
            Value::from(bmap)
        }
    }
}

/// Normalize OpenAI tool definitions into [{type:"function", function:{name, description, parameters}}]
pub fn normalize_tools(tools: Option<&[JsonValue]>) -> Vec<JsonValue> {
    let Some(list) = tools else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(list.len());
    for t in list {
        if t.get("function").is_some() {
            out.push(t.clone());
        } else if t.get("name").is_some() {
            out.push(json!({"type": "function", "function": t}));
        }
    }
    out
}

pub fn forced_tool_opening(
    tool_choice: Option<&JsonValue>,
    tools: Vec<JsonValue>,
) -> (Vec<JsonValue>, Option<String>) {
    let Some(tc) = tool_choice else {
        return (tools, None);
    };
    if let Some(s) = tc.as_str() {
        return match s {
            "none" => (Vec::new(), None),
            "required" => (tools, Some(" to=".to_string())),
            _ => (tools, None),
        };
    }
    if let Some(name) = tc
        .get("function")
        .and_then(|f| f.get("name"))
        .or_else(|| tc.get("name"))
        .and_then(|n| n.as_str())
    {
        let open =
            format!(" to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n");
        return (tools, Some(open));
    }
    (tools, None)
}

#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: JsonValue,
}

#[derive(Debug, Clone)]
pub enum ParseEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Header,
    Reasoning,
    Content,
    Call,
}

/// Stream text, but commit all calls together only after a clean turn boundary.
pub struct GlimmerParser {
    state: ParserState,
    buf: String,
    recipient: String,
    tool_props: HashMap<String, HashMap<String, String>>, // tool_name -> (param_name -> json_schema_type)
    has_tools: bool,
    required: HashMap<String, Vec<String>>,
    pending: Vec<ParseEvent>,
    incomplete: bool,
}

fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn decode_param(raw: &str, expected_type: Option<&str>) -> JsonValue {
    match expected_type {
        Some("string") => JsonValue::String(raw.to_string()),
        Some("integer") | Some("number") | Some("boolean") | Some("array") | Some("object") => {
            serde_json::from_str::<JsonValue>(raw.trim())
                .unwrap_or_else(|_| JsonValue::String(raw.to_string()))
        }
        _ => {
            let t = raw.trim();
            if t == "true" {
                JsonValue::Bool(true)
            } else if t == "false" {
                JsonValue::Bool(false)
            } else if t == "null" {
                JsonValue::Null
            } else if (t.starts_with('{') && t.ends_with('}'))
                || (t.starts_with('[') && t.ends_with(']'))
            {
                serde_json::from_str::<JsonValue>(t)
                    .unwrap_or_else(|_| JsonValue::String(raw.to_string()))
            } else {
                JsonValue::String(raw.to_string())
            }
        }
    }
}

fn invoke_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"<atem:invoke\b[^>]*?\bname="([^"]+)">"#).unwrap())
}

fn param_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?s)<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>"#)
            .unwrap()
    })
}

impl GlimmerParser {
    pub fn new(tools: &[JsonValue]) -> Self {
        let mut tool_props: HashMap<String, HashMap<String, String>> = HashMap::new();
        let mut required = HashMap::new();
        for t in tools {
            let fn_obj = t.get("function").unwrap_or(t);
            if let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) {
                let mut props = HashMap::new();
                if let Some(pmap) = fn_obj
                    .get("parameters")
                    .and_then(|p| p.get("properties"))
                    .and_then(|p| p.as_object())
                {
                    for (k, v) in pmap {
                        if let Some(ty) = v.get("type").and_then(|x| x.as_str()) {
                            props.insert(k.clone(), ty.to_string());
                        }
                    }
                }
                if let Some(keys) = fn_obj
                    .pointer("/parameters/required")
                    .and_then(JsonValue::as_array)
                {
                    required.insert(
                        name.to_owned(),
                        keys.iter()
                            .filter_map(JsonValue::as_str)
                            .map(str::to_owned)
                            .collect(),
                    );
                }
                tool_props.insert(name.to_string(), props);
            }
        }
        let has_tools = !tool_props.is_empty();
        Self {
            state: ParserState::Header,
            buf: String::new(),
            recipient: String::new(),
            tool_props,
            has_tools,
            required,
            pending: Vec::new(),
            incomplete: false,
        }
    }

    // Named tool_choice prefills part of the call in the prompt. The parser
    // must see that same prefix, without charging it to completion usage.
    pub fn prime(&mut self, forced: &str) {
        let prefix = forced.replace("<|message|>", &M_MESSAGE.to_string());
        self.feed(&prefix);
    }

    pub fn is_reasoning(&self) -> bool {
        self.state == ParserState::Reasoning
    }

    pub fn feed(&mut self, delta: &str) -> Vec<ParseEvent> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let more = match self.state {
                ParserState::Header => self.step_header(&mut out),
                ParserState::Reasoning | ParserState::Content => self.step_text(&mut out),
                ParserState::Call => self.step_call(),
            };
            if !more {
                break;
            }
        }
        out
    }

    pub fn finish(&mut self, truncated: bool) -> (Vec<ParseEvent>, bool) {
        let mut out = Vec::new();
        match self.state {
            ParserState::Call => {
                let body = std::mem::take(&mut self.buf);
                self.stage_calls(&body);
            }
            ParserState::Reasoning => {
                if !self.buf.is_empty() {
                    out.push(ParseEvent::Reasoning(std::mem::take(&mut self.buf)));
                }
            }
            ParserState::Content => {
                if !self.buf.is_empty() {
                    let tail = std::mem::take(&mut self.buf);
                    self.emit_content(&mut out, tail);
                }
            }
            ParserState::Header => {
                let b = std::mem::take(&mut self.buf);
                let trimmed = b.trim_start_matches(M_START).trim();
                if !trimmed.is_empty()
                    && !b.contains(M_MESSAGE)
                    && !trimmed.starts_with("to=")
                    && !trimmed.starts_with("assistant")
                {
                    self.emit_content(&mut out, b.trim_start_matches(M_START).to_string());
                } else if self.has_tools
                    && trimmed
                        .strip_prefix("assistant")
                        .unwrap_or(trimmed)
                        .trim_start()
                        .starts_with("to=")
                {
                    self.incomplete = true;
                }
            }
        }
        self.buf.clear();
        if !truncated && !self.incomplete {
            out.append(&mut self.pending);
        }
        self.pending.clear();
        (out, self.incomplete)
    }

    // Malformed frames can fall back to Header or Content. Never interpret
    // user-facing markup as a call, or forward an orphaned tool payload.
    fn emit_content(&mut self, out: &mut Vec<ParseEvent>, text: String) {
        if self.has_tools && (text.contains("<atem:") || text.contains("</atem:")) {
            self.incomplete = true;
        }
        if !self.incomplete && !text.is_empty() {
            out.push(ParseEvent::Content(text));
        }
    }

    fn step_header(&mut self, _out: &mut Vec<ParseEvent>) -> bool {
        if self.buf.starts_with(M_START) {
            let len = M_START.len_utf8();
            self.buf.drain(..len);
            return true;
        }
        if let Some(at) = self.buf.find(M_MESSAGE) {
            let head_raw = self.buf[..at].trim().to_string();
            self.buf.drain(..at + M_MESSAGE.len_utf8());
            let mut head = head_raw.as_str();
            if let Some(rest) = head.strip_prefix("assistant") {
                head = rest.trim();
            }
            let recipient = head.strip_prefix("to=").map(|s| s.trim()).unwrap_or(head);
            self.recipient = recipient.to_string();
            if recipient == "self" {
                self.state = ParserState::Reasoning;
            } else if recipient == "user"
                || recipient == "commentary"
                || recipient.is_empty()
                || !self.has_tools
            {
                self.state = ParserState::Content;
            } else {
                self.state = ParserState::Call;
            }
            return true;
        }
        let stray = [M_EOM, M_EOT]
            .iter()
            .filter_map(|&m| self.buf.find(m))
            .min();
        if stray.is_some() || self.buf.len() > 512 {
            self.state = ParserState::Content;
            self.recipient = "user".to_string();
            return true;
        }
        false
    }

    fn find_end(&self) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (m, consume) in [
            (M_EOM, M_EOM.len_utf8()),
            (M_EOT, M_EOT.len_utf8()),
            (M_START, 0usize),
        ] {
            if let Some(idx) = self.buf.find(m) {
                if best.map_or(true, |(bi, _)| idx < bi) {
                    best = Some((idx, consume));
                }
            }
        }
        best
    }

    fn step_text(&mut self, out: &mut Vec<ParseEvent>) -> bool {
        let is_reasoning = self.state == ParserState::Reasoning;
        if let Some((idx, consume)) = self.find_end() {
            if idx > 0 {
                let s = self.buf[..idx].to_string();
                if is_reasoning {
                    out.push(ParseEvent::Reasoning(s));
                } else {
                    self.emit_content(out, s);
                }
            }
            self.buf.drain(..idx + consume);
            self.state = ParserState::Header;
            return true;
        }
        if !self.buf.is_empty() {
            if is_reasoning {
                out.push(ParseEvent::Reasoning(std::mem::take(&mut self.buf)));
            } else {
                // Keep possible split tag prefixes until the next token.
                let keep = self
                    .buf
                    .rfind('<')
                    .map(|i| &self.buf[i..])
                    .filter(|tail| {
                        self.has_tools
                            && ["<atem:", "</atem:"]
                                .iter()
                                .any(|tag| tag.starts_with(*tail) && *tag != *tail)
                    })
                    .map_or(0, str::len);
                let text = self.buf.drain(..self.buf.len() - keep).collect();
                self.emit_content(out, text);
            }
        }
        false
    }

    fn step_call(&mut self) -> bool {
        let Some((idx, consume)) = self.find_end() else {
            return false;
        };
        let body = self.buf[..idx].to_string();
        self.buf.drain(..idx + consume);
        self.stage_calls(&body);
        self.state = ParserState::Header;
        true
    }

    fn stage_calls(&mut self, body: &str) {
        if self.parse_calls(body).is_none() {
            self.incomplete = true;
        }
    }

    // Require complete envelopes, invokes and parameters. A regex match
    // for one closed invoke is insufficient if a second one was cut off.
    fn parse_calls(&mut self, body: &str) -> Option<()> {
        let mut rest = body
            .trim()
            .strip_prefix("<atem:function_calls>")?
            .strip_suffix("</atem:function_calls>")?
            .trim();
        if rest.is_empty() {
            return None;
        }
        while !rest.is_empty() {
            let cap = invoke_re().captures(rest)?;
            let m = cap.get(0)?;
            if m.start() != 0 {
                return None;
            }
            let name = unescape_attr(cap.get(1)?.as_str());
            let props = self.tool_props.get(&name)?;
            let (inner, tail) = rest[m.end()..].split_once("</atem:invoke>")?;
            let mut args = Map::new();
            let mut offset = 0;
            for pc in param_re().captures_iter(inner) {
                let matched = pc.get(0)?;
                if !inner[offset..matched.start()].trim().is_empty() {
                    return None;
                }
                offset = matched.end();
                let k = unescape_attr(pc.get(1)?.as_str());
                let v = pc.get(2)?.as_str();
                if args.contains_key(&k) || v.contains("<atem:parameter") {
                    return None;
                }
                let ty = props.get(&k).map(String::as_str);
                args.insert(k, decode_param(v, ty));
            }
            if !inner[offset..].trim().is_empty()
                || self
                    .required
                    .get(&name)
                    .is_some_and(|keys| keys.iter().any(|k| !args.contains_key(k)))
            {
                return None;
            }
            let id = format!(
                "call_{}_{}",
                &uuid::Uuid::new_v4().simple().to_string()[..12],
                self.pending.len() + 1
            );
            self.pending.push(ParseEvent::ToolCall(ParsedToolCall {
                id,
                name,
                arguments: JsonValue::Object(args),
            }));
            rest = tail.trim_start();
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const OPEN: &str = "<atem:function_calls>\n<atem:invoke name=\"write\">\n";
    const BODY: &str = "<atem:parameter name=\"path\">probe.txt</atem:parameter>\n<atem:parameter name=\"content\">  π \"x\" &amp;\n</atem:parameter>";
    const END: &str = "\n</atem:invoke>\n</atem:function_calls>";

    fn calls() -> Vec<JsonValue> {
        vec![
            json!({"id":"a","function":{"name":"read"}}),
            json!({"id":"b","function":{"name":"bash"}}),
            json!({"id":"c","function":{"name":"read"}}),
        ]
    }

    #[test]
    fn result_ids_override_arrival_order_including_same_name_calls() {
        let mut results = [
            json!({"tool_call_id":"c","content":"third"}),
            json!({"tool_call_id":"a","content":"first"}),
            json!({"tool_call_id":"b","name":"bash","content":[{"text":"second"}]}),
        ];
        align_results(&calls(), &mut results).unwrap();
        assert_eq!(
            results[0],
            json!({"tool_call_id":"a","name":"read","content":"first"})
        );
        assert_eq!(
            results[1],
            json!({"tool_call_id":"b","name":"bash","content":[{"text":"second"}]})
        );
        assert_eq!(
            results[2],
            json!({"tool_call_id":"c","name":"read","content":"third"})
        );
    }

    #[test]
    fn mixed_legacy_results_only_consume_unmatched_calls() {
        let mut results = [
            json!({"content":"third"}),
            json!({"name":"bash","content":"second"}),
            json!({"tool_call_id":"a","content":"first"}),
        ];
        align_results(&calls(), &mut results).unwrap();
        assert_eq!(results[0]["content"], "first");
        assert_eq!(results[1]["content"], "second");
        assert_eq!(results[2], json!({"content":"third","name":"read"}));
        let mut partial = [json!({"tool_call_id":"b","content":"result"})];
        align_results(&calls(), &mut partial).unwrap();
        assert_eq!(partial[0]["name"], "bash");
    }

    #[test]
    fn invalid_tool_ids_never_borrow_a_name_from_position() {
        for result in [
            json!({"tool_call_id":"other"}),
            json!({"tool_call_id":1}),
            json!({"tool_call_id":"a","name":"bash"}),
        ] {
            assert!(align_results(&calls(), &mut [result]).is_err());
        }
        let result = json!({"tool_call_id":"a","content":"one"});
        assert!(align_results(&calls(), &mut [result.clone(), result.clone()]).is_err());
        let mut duplicate = calls();
        duplicate[1]["id"] = json!("a");
        assert!(align_results(&duplicate, &mut [result]).is_err());
    }

    fn parser() -> GlimmerParser {
        GlimmerParser::new(&[json!({"function":{"name":"write","parameters":{
            "properties":{"path":{"type":"string"},"content":{"type":"string"}},
            "required":["path","content"]
        }}})])
    }

    #[test]
    fn incomplete_call_never_becomes_content_or_a_call() {
        let full = format!("{OPEN}{BODY}{END}");
        for (i, _) in full.char_indices() {
            for truncated in [true, false] {
                let mut p = parser();
                assert!(
                    p.feed(&format!(" to=write{M_MESSAGE}{}", &full[..i]))
                        .is_empty()
                );
                let (events, invalid) = p.finish(truncated);
                assert!(invalid && events.is_empty(), "cut at {i}");
            }
        }
    }

    #[test]
    fn only_commit_complete_turns() {
        let frame = format!(" to=write{M_MESSAGE}{OPEN}{BODY}{END}{M_EOM}");
        for truncated in [true, false] {
            let mut p = parser();
            assert!(p.feed(&frame).is_empty());
            assert!(p.feed(&format!("{M_START}assistant{frame}")).is_empty());
            let (events, invalid) = p.finish(truncated);
            assert!(!invalid);
            if truncated {
                assert!(events.is_empty());
                continue;
            }
            let [ParseEvent::ToolCall(a), ParseEvent::ToolCall(b)] = &events[..] else {
                panic!()
            };
            assert_ne!(a.id, b.id);
            assert_eq!(
                a.arguments,
                json!({"path":"probe.txt","content":"  π \"x\" &amp;\n"})
            );
            assert_eq!(a.arguments, b.arguments);
        }
        let mut p = parser();
        assert!(
            p.feed(&format!(
                "{frame}{M_START}assistant to=write{M_MESSAGE}{OPEN}"
            ))
            .is_empty()
        );
        let (events, invalid) = p.finish(false);
        assert!(events.is_empty() && invalid);
    }

    #[test]
    fn forced_prefix_preserves_parameters_exactly_once() {
        let mut p = parser();
        p.prime(&format!(" to=write<|message|>{OPEN}"));
        assert!(p.feed(&format!("{BODY}{END}")).is_empty());
        let (events, invalid) = p.finish(false);
        assert!(!invalid);
        assert!(
            matches!(events.as_slice(), [ParseEvent::ToolCall(t)] if t.arguments["path"]=="probe.txt")
        );
    }

    #[test]
    fn malformed_frames_and_orphan_tags_fail_closed() {
        for text in [
            format!(" to=write{M_MESSAGE}{OPEN}{END}"),
            format!(" to=write{M_MESSAGE}{OPEN}{BODY}<atem:parameter{END}"),
            format!(" to=user{M_MESSAGE}{BODY}"),
            BODY.repeat(8),
        ] {
            let mut p = parser();
            for c in text.chars() {
                assert!(p.feed(&c.to_string()).is_empty());
            }
            let (events, invalid) = p.finish(false);
            assert!(events.is_empty() && invalid);
        }
    }

    #[test]
    fn ordinary_code_still_streams() {
        let mut p = parser();
        let mut text = String::new();
        for c in format!(" to=user{M_MESSAGE}if x < y && a<b {{ println!(\"<a>\"); }}").chars() {
            for e in p.feed(&c.to_string()) {
                if let ParseEvent::Content(s) = e {
                    text.push_str(&s);
                }
            }
        }
        assert_eq!(text, "if x < y && a<b { println!(\"<a>\"); }");
        assert!(!p.finish(false).1);
    }
}

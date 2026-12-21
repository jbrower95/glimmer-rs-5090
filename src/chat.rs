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
        // Normalize messages just like MuseGlimmer._Renderer in basalt:
        // - deserialize assistant tool_call arguments from JSON string -> JSON object
        // - fill missing tool message names from preceding assistant tool_calls
        let mut norm_msgs: Vec<JsonValue> = Vec::with_capacity(messages.len());
        let mut last_calls: Vec<JsonValue> = Vec::new();
        let mut tool_idx = 0usize;

        for m in messages {
            let mut obj = match m.as_object() {
                Some(o) => o.clone(),
                None => continue,
            };
            let role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role == "tool" {
                let has_name = obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|s| !s.is_empty())
                    .unwrap_or(false);
                if !has_name && tool_idx < last_calls.len() {
                    if let Some(name) = last_calls[tool_idx]
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                    {
                        obj.insert("name".into(), JsonValue::String(name.to_string()));
                    }
                }
                tool_idx += 1;
            } else if role == "assistant"
                && obj.get("tool_calls").and_then(|v| v.as_array()).is_some()
            {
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
                last_calls = calls.clone();
                tool_idx = 0;
                obj.insert("tool_calls".into(), JsonValue::Array(calls));
            } else {
                last_calls.clear();
                tool_idx = 0;
            }
            norm_msgs.push(JsonValue::Object(obj));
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

/// Exact Rust port of Muse-Glimmer's streaming GlimmerParser (reasoning `to=self`, `user`, `commentary`, `<atem:function_calls>`)
pub struct GlimmerParser {
    state: ParserState,
    buf: String,
    recipient: String,
    tool_props: HashMap<String, HashMap<String, String>>, // tool_name -> (param_name -> json_schema_type)
    has_tools: bool,
    call_counter: usize,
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
            call_counter: 0,
        }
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
                ParserState::Call => self.step_call(&mut out),
            };
            if !more {
                break;
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<ParseEvent> {
        let mut out = Vec::new();
        match self.state {
            ParserState::Call => {
                let body = std::mem::take(&mut self.buf);
                self.emit_calls(&mut out, &body);
            }
            ParserState::Reasoning => {
                if !self.buf.is_empty() {
                    out.push(ParseEvent::Reasoning(std::mem::take(&mut self.buf)));
                }
            }
            ParserState::Content => {
                if !self.buf.is_empty() {
                    out.push(ParseEvent::Content(std::mem::take(&mut self.buf)));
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
                    out.push(ParseEvent::Content(
                        b.trim_start_matches(M_START).to_string(),
                    ));
                }
            }
        }
        self.buf.clear();
        out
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
                    out.push(ParseEvent::Content(s));
                }
            }
            self.buf.drain(..idx + consume);
            self.state = ParserState::Header;
            return true;
        }
        if !self.buf.is_empty() {
            let s = std::mem::take(&mut self.buf);
            if is_reasoning {
                out.push(ParseEvent::Reasoning(s));
            } else {
                out.push(ParseEvent::Content(s));
            }
        }
        false
    }

    fn step_call(&mut self, out: &mut Vec<ParseEvent>) -> bool {
        let Some((idx, consume)) = self.find_end() else {
            return false;
        };
        let body = self.buf[..idx].to_string();
        self.buf.drain(..idx + consume);
        self.emit_calls(out, &body);
        self.state = ParserState::Header;
        true
    }

    fn emit_calls(&mut self, out: &mut Vec<ParseEvent>, body: &str) {
        let mut found = 0usize;
        for cap in invoke_re().captures_iter(body) {
            let m = cap.get(0).unwrap();
            let Some(rel_end) = body[m.end()..].find("</atem:invoke>") else {
                break;
            };
            let name = unescape_attr(cap.get(1).unwrap().as_str());
            let inner = &body[m.end()..m.end() + rel_end];
            let props = self.tool_props.get(&name);
            let mut args = Map::new();
            for pc in param_re().captures_iter(inner) {
                let k = unescape_attr(pc.get(1).unwrap().as_str());
                let v = pc.get(2).unwrap().as_str();
                let ty = props.and_then(|p| p.get(&k)).map(|s| s.as_str());
                args.insert(k, decode_param(v, ty));
            }
            self.call_counter += 1;
            let id = format!(
                "call_{}_{}",
                &uuid::Uuid::new_v4().simple().to_string()[..12],
                self.call_counter
            );
            out.push(ParseEvent::ToolCall(ParsedToolCall {
                id,
                name,
                arguments: JsonValue::Object(args),
            }));
            found += 1;
        }
        if found == 0 && !body.is_empty() {
            out.push(ParseEvent::Content(body.to_string()));
        }
    }
}

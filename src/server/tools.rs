// The same plan renders the prompt, primes the parser, and validates the
// complete set of staged calls before either API can publish a tool block.
use super::*;

#[derive(Default)]
enum Choice {
    #[default]
    Auto,
    Disabled,
    Required,
    Named(String),
}

#[derive(Default)]
pub(super) struct ToolPlan {
    pub declarations: Vec<JsonValue>,
    pub opening: Option<String>,
    choice: Choice,
    single: bool,
}

impl ToolPlan {
    pub fn prepare(req: &JsonValue) -> Result<Self, String> {
        let mut declarations = normalize_tools(req["tools"].as_array().map(Vec::as_slice));
        let history = req["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|msg| msg["role"] == "assistant")
            .flat_map(|msg| msg["tool_calls"].as_array().into_iter().flatten());
        for tool in declarations.iter().chain(history) {
            let name = tool["function"]["name"].as_str().unwrap_or("");
            if name.trim().is_empty() {
                return Err("tool name must not be empty".into());
            }
            if matches!(name.trim(), "user" | "self" | "commentary") {
                return Err(format!(
                    "reserved Glimmer recipient {name:?} cannot be a tool name"
                ));
            }
        }
        let choice = match &req["tool_choice"] {
            JsonValue::Null => Choice::Auto,
            JsonValue::String(s) if s == "auto" => Choice::Auto,
            JsonValue::String(s) if s == "none" => {
                declarations.clear();
                Choice::Disabled
            }
            JsonValue::String(s) if s == "required" => {
                if declarations.is_empty() {
                    return Err("tool_choice required needs at least one tool".into());
                }
                Choice::Required
            }
            tc @ JsonValue::Object(_) if tc["type"].is_null() || tc["type"] == "function" => {
                let name = tc["function"]["name"]
                    .as_str()
                    .or_else(|| tc["name"].as_str())
                    .ok_or("tool_choice requires a function name")?;
                if !declarations.iter().any(|t| t["function"]["name"] == name) {
                    return Err("tool_choice names an undeclared tool".into());
                }
                Choice::Named(name.into())
            }
            _ => return Err("unsupported tool_choice".into()),
        };
        let opening = match &choice {
            Choice::Required => Some(" to=".to_owned()),
            Choice::Named(name) => Some(format!(
                " to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n"
            )),
            _ if declarations.is_empty() && req["thinking"]["type"] == "disabled" => {
                Some(" to=user<|message|>".into())
            }
            _ => None,
        };
        Ok(Self {
            declarations,
            opening,
            choice,
            single: req["parallel_tool_calls"] == false,
        })
    }

    pub fn parser(&self) -> GlimmerParser {
        let mut parser = GlimmerParser::new(&self.declarations);
        if matches!(self.choice, Choice::Disabled) {
            parser.guard_tool_markup();
        }
        if let Some(prefix) = self.opening.as_deref() {
            parser.prime(prefix);
        }
        parser
    }

    pub(super) fn check<'a>(
        &self,
        calls: impl Iterator<Item = &'a ParsedToolCall>,
    ) -> Result<(), String> {
        let mut n = 0;
        for call in calls {
            n += 1;
            if matches!(self.choice, Choice::Disabled)
                || matches!(&self.choice, Choice::Named(name) if name != &call.name)
                || self.single && n > 1
            {
                return Err("model response did not satisfy tool_choice".into());
            }
        }
        if matches!(self.choice, Choice::Required | Choice::Named(_)) && n == 0 {
            return Err("tool_choice required a call but the model emitted none".into());
        }
        Ok(())
    }

    pub fn finish(
        &self,
        parser: &mut GlimmerParser,
        truncated: bool,
        stop: &mut StopBuffer,
        stops: &[String],
    ) -> Result<(Vec<ParseEvent>, bool), String> {
        let (mut events, incomplete) = if stop.matched.is_some() {
            (Vec::new(), false)
        } else {
            parser.finish(truncated)
        };
        stop.filter(&mut events, stops);
        if !truncated && !incomplete {
            self.check(events.iter().filter_map(|event| match event {
                ParseEvent::ToolCall(call) => Some(call),
                _ => None,
            }))?;
        }
        Ok((events, incomplete))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::M_MESSAGE;

    fn plan(choice: JsonValue) -> ToolPlan {
        ToolPlan::prepare(&json!({"tool_choice": choice, "tools": [
            {"type":"function","function":{"name":"read","parameters":{}}},
            {"type":"function","function":{"name":"write","parameters":{}}}
        ]}))
        .unwrap()
    }

    fn named() -> ToolPlan {
        plan(json!({"type":"function","function":{"name":"read"}}))
    }

    #[test]
    fn stop_in_parser_tail_cannot_hide_a_required_call() {
        let tools = named();
        let mut parser = tools.parser();
        let eom = crate::tokenizer::M_EOM;
        let tail = format!("</atem:invoke></atem:function_calls>{eom}STOP");
        assert!(parser.feed(&tail).is_empty());
        let mut stop = StopBuffer::default();
        assert!(
            tools
                .finish(&mut parser, false, &mut stop, &["STOP".into()])
                .is_err()
        );
        assert_eq!(stop.matched.as_deref(), Some("STOP"));
    }

    #[test]
    fn named_tool_rejects_entire_mixed_envelope_before_release() {
        let tools = named();
        let mut parser = tools.parser();
        let mixed =
            r#"</atem:invoke><atem:invoke name="write"></atem:invoke></atem:function_calls>"#;
        assert!(parser.feed(mixed).is_empty());
        assert!(
            tools
                .finish(&mut parser, false, &mut StopBuffer::default(), &[])
                .is_err()
        );

        let mut parser = tools.parser();
        assert!(
            parser
                .feed("</atem:invoke></atem:function_calls>")
                .is_empty()
        );
        let (events, bad) = tools
            .finish(&mut parser, false, &mut StopBuffer::default(), &[])
            .unwrap();
        assert!(!bad);
        assert!(matches!(&events[..], [ParseEvent::ToolCall(c)] if c.name == "read"));
    }

    #[test]
    fn required_text_and_stop_do_not_succeed_but_length_wins() {
        let tools = plan(json!("required"));
        for stopped in [false, true] {
            let mut parser = tools.parser();
            parser.feed(&format!("user{M_MESSAGE}hello"));
            let mut stop = StopBuffer {
                matched: stopped.then(|| "STOP".into()),
                ..Default::default()
            };
            assert!(tools.finish(&mut parser, false, &mut stop, &[]).is_err());
        }
        let mut parser = tools.parser();
        parser.feed(&format!("user{M_MESSAGE}hello"));
        assert!(
            tools
                .finish(&mut parser, true, &mut StopBuffer::default(), &[])
                .unwrap()
                .0
                .is_empty()
        );
    }

    #[test]
    fn disabled_tools_never_leak_an_envelope_or_a_call() {
        let tools = plan(json!("none"));
        assert!(tools.declarations.is_empty());
        for header in ["user", "read"] {
            let mut parser = tools.parser();
            let frame = format!(
                " to={header}{M_MESSAGE}<atem:function_calls><atem:invoke name=\"read\"></atem:invoke></atem:function_calls>"
            );
            for c in frame.chars() {
                assert!(parser.feed(&c.to_string()).is_empty());
            }
            let (events, bad) = tools
                .finish(&mut parser, false, &mut StopBuffer::default(), &[])
                .unwrap();
            assert!(events.is_empty() && bad);
        }
    }
}

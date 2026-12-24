use serde_json::Value as JsonValue;

// Advisory only. Keep the transcript untouched and annotate the temporary
// renderer copy when the caller supplies tools. Never execute an action.
const NOTICE: &str = "\n[Server advisory: These inspections returned the same results. Use the available evidence to advance the task. If context is missing, use a different range or query. Repeat only if necessary.]";

fn inspection_result(value: &str) -> &str {
    // Ignore changing handles, but compare the actual excerpt verbatim.
    if let Some((header, text)) = value.split_once('\n')
        && header.starts_with("Context excerpt (source ")
        && header.ends_with(", use ctx_search for more):")
    {
        return text;
    }
    value
}

fn repeated_inspections(history: &[JsonValue]) -> bool {
    // Called after argument normalization and result-ID alignment.
    let mut end = history.len();
    let mut groups = Vec::with_capacity(4);
    for _ in 0..4 {
        let mut start = end;
        while start > 0 && history[start - 1]["role"] == "tool" {
            start -= 1;
        }
        if start == 0 || start == end {
            return false;
        }
        let msg = &history[start - 1];
        let Some(calls) = msg["tool_calls"].as_array() else {
            return false;
        };
        if msg["role"] != "assistant" || calls.len() != end - start {
            return false;
        }
        let mut group = Vec::new();
        for (call, result) in calls.iter().zip(&history[start..end]) {
            let f = &call["function"];
            let args = &f["arguments"];
            let Some(id) = call["id"].as_str() else {
                return false;
            };
            let Some(text) = result["content"].as_str() else {
                return false;
            };
            let text = inspection_result(text);
            if id.is_empty()
                || result["tool_call_id"] != id
                || text.trim().is_empty()
                || result["is_error"] == true
                || result["isError"] == true
                || !result["error"].is_null()
                || result["exit_code"].as_i64().is_some_and(|x| x != 0)
                || result["exitCode"].as_i64().is_some_and(|x| x != 0)
                || text.starts_with("[Tool error]")
            {
                return false;
            }
            match f["name"].as_str() {
                Some("read") if args["path"].is_string() => {}
                Some("bash") => {
                    let cmd = args["command"].as_str().unwrap_or_default();
                    if !(cmd.starts_with("grep ") || cmd.starts_with("sed -n "))
                        || !cmd
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b" _-./,'".contains(&b))
                    {
                        return false;
                    }
                }
                _ => return false,
            }
            group.push((&f["name"], args, text));
        }
        groups.push(group);
        if groups.len() == 3 && groups[0] == groups[1] && groups[1] == groups[2] {
            return true;
        }
        end = start - 1;
    }
    groups[0] == groups[2] && groups[1] == groups[3]
}

pub(super) fn annotate(history: &mut [JsonValue]) {
    if repeated_inspections(history)
        && let Some(last) = history.last_mut()
        && let JsonValue::String(content) = &mut last["content"]
    {
        content.push_str(NOTICE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn history(n: usize) -> Vec<JsonValue> {
        let mut msgs = vec![];
        for i in 0..n {
            let id = format!("id-{i}");
            msgs.push(
                json!({"role":"assistant","tool_calls":[{"id":id,"function":{
                "name":"read","arguments":{"path":"Limits.swift"}}}]}),
            );
            msgs.push(json!({"role":"tool","tool_call_id":id,
                "content":format!("Context excerpt (source s{i}, use ctx_search for more):\nlet maxLives = 7")}));
        }
        msgs
    }
    #[test]
    fn guard_compares_results_and_resets_at_changes() {
        assert!(repeated_inspections(&history(108)));
        assert!(!repeated_inspections(&history(2)));
        for key in ["is_error", "isError", "error"] {
            let mut h = history(3);
            h[3][key] = json!(true);
            assert!(!repeated_inspections(&h));
        }
        let mut h = history(3);
        h[3]["content"] = json!("let maxLives = 9");
        assert!(!repeated_inspections(&h));
        let mut h = history(3);
        h[2]["tool_calls"][0]["function"]["arguments"]["offset"] = json!(40);
        assert!(!repeated_inspections(&h));
        let mut h = history(3);
        h.insert(2, json!({"role":"user","content":"repeat"}));
        assert!(!repeated_inspections(&h));
        let mut h = history(3);
        for entry in h.iter_mut().step_by(2) {
            entry["tool_calls"][0]["function"]["name"] = json!("write");
        }
        assert!(!repeated_inspections(&h));
    }
}

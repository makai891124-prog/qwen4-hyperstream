//! Native Qwen4 (`encoding_qwen4.py`) + Classic Qwen2.5/Hermes OpenAI Tool-Calling Codec.
//!
//! Supports BOTH:
//! 1. **Official Qwen4 Chat Protocol (`encoding_qwen4.py`)**:
//!    - `Reasoning effort is set to off|low|high|xhigh.`
//!    - `<|im_start|>assistant\n<think></think>` prefill when reasoning is `off`
//!    - `<|im_start|>tool\n{content}\n<|im_end|>\n`
//!    - Native XML-ish tool calls:
//!      `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`
//! 2. **Classic Qwen2.5 / Hermes / Fenced JSON Tool Calls** for seamless GGUF dual-backend support!

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type", default = "default_fn_type")]
    pub kind: String,
    pub function: ToolFunctionDef,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolFunctionDef {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parameters: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<OpenAiToolCall>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpenAiToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAiToolCallFunction,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpenAiToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug)]
pub struct ParsedAssistantOutput {
    pub reasoning_content: Option<String>,
    pub visible_content: String,
    pub tool_calls: Vec<OpenAiToolCall>,
}

fn default_fn_type() -> String {
    "function".to_string()
}

pub fn extract_text_content(content: &Option<Value>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|it| it.get("text").and_then(|v| v.as_str()).map(|s| s.to_string()))
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => other.to_string(),
    }
}

/// Format OpenAI `messages` + `tools` into **Official Qwen4 Chat Protocol** (`encoding_qwen4.py`).
pub fn format_qwen4_native(
    messages: &[ChatMessage],
    tools: Option<&[ToolDefinition]>,
    reasoning_effort: &str,
) -> String {
    let effort = match reasoning_effort {
        "xhigh" | "high" | "low" | "off" => reasoning_effort,
        _ => "off",
    };
    let mut out = String::new();

    // First system message carries reasoning effort + tools block (matching encoding_qwen4.py)
    out.push_str("<|im_start|>system\n");
    out.push_str(&format!("Reasoning effort is set to {}.", effort));

    if let Some(tlist) = tools {
        if !tlist.is_empty() {
            out.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n");
            out.push_str("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for t in tlist {
                if let Ok(line) = serde_json::to_string(t) {
                    out.push_str(&line);
                    out.push('\n');
                }
            }
            out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
            out.push_str("<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
    }
    out.push_str("<|im_end|>\n");

    for m in messages {
        match m.role.as_str() {
            "system" | "developer" => {
                let txt = extract_text_content(&m.content);
                if !txt.is_empty() {
                    out.push_str("<|im_start|>system\n");
                    out.push_str(&txt);
                    out.push_str("<|im_end|>\n");
                }
            }
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&extract_text_content(&m.content));
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n<think>");
                if let Some(rc) = &m.reasoning_content {
                    out.push_str(rc.trim());
                }
                out.push_str("</think>");
                let txt = extract_text_content(&m.content);
                if !txt.trim().is_empty() {
                    out.push_str(txt.trim());
                }
                if let Some(calls) = &m.tool_calls {
                    for c in calls {
                        out.push_str("<tool_call>\n<function=");
                        out.push_str(&c.function.name);
                        out.push_str(">\n");
                        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&c.function.arguments) {
                            for (k, v) in map {
                                let v_str = match v {
                                    Value::String(s) => s,
                                    other => other.to_string(),
                                };
                                out.push_str(&format!("<parameter={}>\n{}\n</parameter>\n", k, v_str));
                            }
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&extract_text_content(&m.content));
                out.push_str("\n<|im_end|>\n");
            }
            other => {
                out.push_str(&format!(
                    "<|im_start|>{}\n{}<|im_end|>\n",
                    other,
                    extract_text_content(&m.content)
                ));
            }
        }
    }

    out.push_str("<|im_start|>assistant\n<think>");
    if effort == "off" {
        out.push_str("</think>");
    }
    out
}

/// Format OpenAI `messages` + optional `tools` into Classic Qwen2.5 ChatML (for GGUF compat).
pub fn format_qwen_chatml(messages: &[ChatMessage], tools: Option<&[ToolDefinition]>) -> String {
    let mut out = String::new();
    let mut system_parts: Vec<String> = Vec::new();
    for m in messages {
        if m.role == "system" {
            let txt = extract_text_content(&m.content);
            if !txt.is_empty() {
                system_parts.push(txt);
            }
        }
    }
    if system_parts.is_empty() {
        system_parts.push(
            "You are Qwen4-HyperStream, a helpful local autonomous AI engineering assistant."
                .to_string(),
        );
    }
    if let Some(tlist) = tools {
        if !tlist.is_empty() {
            let tools_json = serde_json::to_string_pretty(tlist).unwrap_or_default();
            system_parts.push(format!(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\
                You are provided with function signatures within <tools></tools> XML tags:\n\
                <tools>\n{}\n</tools>\n\n\
                For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
                <tool_call>\n{{\"name\": \"<function-name>\", \"arguments\": <args-json-object>}}\n</tool_call>",
                tools_json
            ));
        }
    }

    out.push_str("<|im_start|>system\n");
    out.push_str(&system_parts.join("\n\n"));
    out.push_str("<|im_end|>\n");

    for m in messages {
        if m.role == "system" {
            continue;
        }
        match m.role.as_str() {
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&extract_text_content(&m.content));
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n");
                let txt = extract_text_content(&m.content);
                if !txt.is_empty() {
                    out.push_str(&txt);
                }
                if let Some(calls) = &m.tool_calls {
                    for c in calls {
                        let args_val: Value = serde_json::from_str(&c.function.arguments)
                            .unwrap_or(Value::Object(Default::default()));
                        let payload = serde_json::json!({
                            "name": c.function.name,
                            "arguments": args_val
                        });
                        if !txt.is_empty() {
                            out.push('\n');
                        }
                        out.push_str("<tool_call>\n");
                        out.push_str(&payload.to_string());
                        out.push_str("\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>user\n<tool_response>\n");
                if let Some(name) = &m.name {
                    out.push_str(&format!("[tool={}] ", name));
                }
                out.push_str(&extract_text_content(&m.content));
                out.push_str("\n</tool_response><|im_end|>\n");
            }
            other => {
                out.push_str(&format!(
                    "<|im_start|>{}\n{}<|im_end|>\n",
                    other,
                    extract_text_content(&m.content)
                ));
            }
        }
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Parse Qwen4 XML-ish `<function=NAME><parameter=K>V</parameter></function>` block.
fn try_parse_qwen4_xml_call(block: &str, idx: &mut usize) -> Option<OpenAiToolCall> {
    let f_start = block.find("<function=")?;
    let after_f = &block[f_start + "<function=".len()..];
    let name_end = after_f.find('>')?;
    let name = after_f[..name_end].trim();
    if name.is_empty() {
        return None;
    }
    let body_raw = &after_f[name_end + 1..];
    let body = match body_raw.find("</function>") {
        Some(pos) => &body_raw[..pos],
        None => body_raw,
    };

    let mut args = Map::new();
    let mut cursor = body;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_p = &cursor[p_start + "<parameter=".len()..];
        let Some(k_end) = after_p.find('>') else {
            break;
        };
        let key = after_p[..k_end].trim();
        let after_k = &after_p[k_end + 1..];
        let (val_str, next_cur) = match after_k.find("</parameter>") {
            Some(v_end) => (
                after_k[..v_end].trim(),
                &after_k[v_end + "</parameter>".len()..],
            ),
            None => (after_k.trim(), ""),
        };
        let val = match val_str {
            "True" | "true" => Value::Bool(true),
            "False" | "false" => Value::Bool(false),
            "None" | "null" => Value::Null,
            _ => serde_json::from_str::<Value>(val_str)
                .unwrap_or_else(|_| Value::String(val_str.to_string())),
        };
        args.insert(key.to_string(), val);
        cursor = next_cur;
    }

    *idx += 1;
    Some(OpenAiToolCall {
        id: format!("call_qwen4_{}", *idx),
        kind: "function".to_string(),
        function: OpenAiToolCallFunction {
            name: name.to_string(),
            arguments: Value::Object(args).to_string(),
        },
    })
}

fn try_parse_json_call(block: &str, idx: &mut usize) -> Option<OpenAiToolCall> {
    let val = serde_json::from_str::<Value>(block.trim()).ok()?;
    let name = val.get("name")?.as_str()?;
    if val.get("arguments").is_none() && val.get("parameters").is_none() {
        return None;
    }
    let args_val = val
        .get("arguments")
        .or_else(|| val.get("parameters"))
        .cloned()
        .unwrap_or_else(|| Value::Object(Default::default()));
    let args_str = if let Some(s) = args_val.as_str() {
        s.to_string()
    } else {
        args_val.to_string()
    };
    *idx += 1;
    Some(OpenAiToolCall {
        id: format!("call_qwen4_{}", *idx),
        kind: "function".to_string(),
        function: OpenAiToolCallFunction {
            name: name.to_string(),
            arguments: args_str,
        },
    })
}

/// Parse `<think>...</think>` + Qwen4 XML / JSON / Fenced JSON tool calls from model completion.
pub fn parse_assistant_output(raw_output: &str, parse_tools: bool) -> ParsedAssistantOutput {
    let cleaned = raw_output
        .replace("<|im_end|>", "")
        .replace("<|endoftext|>", "");
    let mut body = cleaned.as_str();
    let mut reasoning: Option<String> = None;

    // Extract leading `<think>...</think>` or prefilled `...</think>`
    if let Some(close_pos) = body.find("</think>") {
        let before = &body[..close_pos];
        let think_txt = before.strip_prefix("<think>").unwrap_or(before).trim();
        if !think_txt.is_empty() {
            reasoning = Some(think_txt.to_string());
        }
        body = &body[close_pos + "</think>".len()..];
    } else if let Some(stripped) = body.strip_prefix("<think>") {
        body = stripped;
    }

    if !parse_tools {
        return ParsedAssistantOutput {
            reasoning_content: reasoning,
            visible_content: body.trim().to_string(),
            tool_calls: Vec::new(),
        };
    }

    let (vis, calls) = parse_tool_calls(body);
    ParsedAssistantOutput {
        reasoning_content: reasoning,
        visible_content: vis,
        tool_calls: calls,
    }
}

/// Extract Qwen4 native XML `<tool_call><function=...>`, classic JSON `<tool_call>{...}`,
/// fenced ```json {...}```, or bare JSON tool calls.
pub fn parse_tool_calls(raw_output: &str) -> (String, Vec<OpenAiToolCall>) {
    let mut calls = Vec::new();
    let mut visible = String::new();
    let mut rest = raw_output;
    let mut call_idx = 0usize;

    // 1. `<tool_call>...</tool_call>` (handles BOTH Qwen4 XML & JSON inside!)
    while let Some(start) = rest.find("<tool_call>") {
        visible.push_str(&rest[..start]);
        let after_open = &rest[start + "<tool_call>".len()..];
        let (block, next_rest) = if let Some(end) = after_open.find("</tool_call>") {
            (&after_open[..end], &after_open[end + "</tool_call>".len()..])
        } else {
            (after_open, "")
        };
        if let Some(tc) = try_parse_qwen4_xml_call(block, &mut call_idx)
            .or_else(|| try_parse_json_call(block, &mut call_idx))
        {
            calls.push(tc);
        } else {
            visible.push_str(&rest[start..rest.len() - next_rest.len()]);
        }
        rest = next_rest;
    }
    visible.push_str(rest);

    // 2. Bare `<function=...>...</function>` without `<tool_call>` wrapper
    if calls.is_empty() && visible.contains("<function=") {
        if let Some(tc) = try_parse_qwen4_xml_call(&visible, &mut call_idx) {
            calls.push(tc);
            if let Some(p) = visible.find("<function=") {
                visible.truncate(p);
            }
        }
    }

    // 3. Fenced ```json ... ``` blocks
    if calls.is_empty() {
        let mut vis2 = String::new();
        let mut r2 = visible.as_str();
        while let Some(start) = r2.find("```") {
            vis2.push_str(&r2[..start]);
            let after_ticks = &r2[start + 3..];
            let body_start = after_ticks.find('\n').map(|i| i + 1).unwrap_or(0);
            let after_lang = &after_ticks[body_start..];
            if let Some(end) = after_lang.find("```") {
                let block = &after_lang[..end];
                if let Some(tc) = try_parse_json_call(block, &mut call_idx) {
                    calls.push(tc);
                } else {
                    vis2.push_str(&r2[start..start + 3 + body_start + end + 3]);
                }
                r2 = &after_lang[end + 3..];
            } else {
                vis2.push_str(&r2[start..]);
                r2 = "";
                break;
            }
        }
        vis2.push_str(r2);
        visible = vis2;
    }

    // 4. Bare JSON object
    if calls.is_empty() {
        let trimmed = visible.trim();
        if trimmed.starts_with('{') && trimmed.ends_with('}') {
            if let Some(tc) = try_parse_json_call(trimmed, &mut call_idx) {
                calls.push(tc);
                visible.clear();
            }
        }
    }

    (visible.trim().to_string(), calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_qwen4_native_xml_tool_call() {
        let raw = "<think>Check GPU first.</think><tool_call>\n<function=hardware_telemetry>\n<parameter=include_server>\nTrue\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_assistant_output(raw, true);
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Check GPU first."));
        assert!(parsed.visible_content.is_empty());
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "hardware_telemetry");
        assert!(parsed.tool_calls[0].function.arguments.contains("\"include_server\":true"));
    }

    #[test]
    fn test_parse_qwen_tool_call() {
        let raw = "Let me check your GPU telemetry.\n<tool_call>\n{\"name\": \"hardware_telemetry\", \"arguments\": {\"include_gpu\": true}}\n</tool_call>";
        let (vis, calls) = parse_tool_calls(raw);
        assert_eq!(vis, "Let me check your GPU telemetry.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "hardware_telemetry");
    }

    #[test]
    fn test_parse_fenced_json_tool_call() {
        let raw = "```json\n{\"name\": \"hardware_telemetry\", \"arguments\": {\"include_server\": true}}\n```";
        let (vis, calls) = parse_tool_calls(raw);
        assert!(vis.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "hardware_telemetry");
    }
}

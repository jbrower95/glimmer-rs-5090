#![allow(dead_code)]

use crate::basalt_loader::BasaltMmap;
use crate::chat::{
    ChatRenderer, GlimmerParser, ParseEvent, ParsedToolCall, normalize_tools,
};
use crate::dflash::{DFLASH_BLOCK, DFlashDrafter, Proposal, TREE_ROWS, TreeEnd};
use crate::engine::{GlimmerEngine, PrecisionMode};
use crate::sampling::Sampling;
use crate::tokenizer::{BpeTokenizer, StreamDetokenizer};
use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use futures_util::stream::Stream;
use serde_json::{Map, Value as JsonValue, json};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};

pub const MODEL_ID: &str = "glimmer-15-30b";
pub const MAX_CONTEXT: usize = 1_048_576;
pub const DEFAULT_SLOTS: usize = 16;
pub const SLOT_GLOBAL_CTX: usize = 65_536; // 16 * 65536 = 1,048,576 contiguous global KV tokens!

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_path: String,
    pub slots: usize,
    pub slot_global_ctx: usize,
    pub reserve_answer: bool,
    pub verification_cache: bool,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct BudgetTiming {
    windows_before: usize,
    tokens_before: usize,
    elapsed_ms: f64,
    transition_ms: f64,
    header_tokens: usize,
    tree_windows: usize,
    tree_output_limit: usize,
    tree_full_block: usize,
    tree_outside_shortlist: usize,
    tree_pruned: usize,
    retry_windows: usize,
    retry_accepted: usize,
}

#[derive(Debug, Clone)]
pub struct GenTimings {
    pub prompt_n: usize,
    pub cache_n: usize,
    pub prompt_ms: f64,
    pub predicted_n: usize,
    pub predicted_ms: f64,
    pub decode_windows: usize,
    pub budget: Option<BudgetTiming>,
    pub draft_n: usize,
    pub draft_n_accepted: usize,
    pub checkpoint_hits: usize,
}

impl GenTimings {
    pub fn to_json(&self) -> JsonValue {
        let pps = if self.prompt_ms > 0.0 {
            self.prompt_n as f64 * 1000.0 / self.prompt_ms
        } else {
            0.0
        };
        let tps = if self.predicted_ms > 0.0 {
            self.predicted_n as f64 * 1000.0 / self.predicted_ms
        } else {
            0.0
        };
        json!({
            "cache_n": self.cache_n,
            "prompt_n": self.prompt_n,
            "prompt_ms": (self.prompt_ms * 10.0).round() / 10.0,
            "prompt_per_token_ms": if self.prompt_n > 0 { (self.prompt_ms / self.prompt_n as f64 * 1000.0).round() / 1000.0 } else { 0.0 },
            "prompt_per_second": (pps * 10.0).round() / 10.0,
            "predicted_n": self.predicted_n,
            "predicted_ms": (self.predicted_ms * 10.0).round() / 10.0,
            "predicted_per_token_ms": if self.predicted_n > 0 { (self.predicted_ms / self.predicted_n as f64 * 1000.0).round() / 1000.0 } else { 0.0 },
            "predicted_per_second": (tps * 10.0).round() / 10.0,
            "read_ms": (self.prompt_ms * 10.0).round() / 10.0,
            "read_per_second": (pps * 10.0).round() / 10.0,
            "decode_windows": self.decode_windows,
            "budget": self.budget,
            "decode_window_tokens": self.predicted_n,
            "draft_n": self.draft_n,
            "draft_n_accepted": self.draft_n_accepted,
            "checkpoint_hits": self.checkpoint_hits,
        })
    }
}

#[derive(Debug)]
enum StreamMsg {
    Event(ParseEvent),
    RawText(String),
    Done {
        finish_reason: String,
        stop_sequence: Option<String>,
        timings: GenTimings,
    },
    Error(String),
}

mod tools;
use tools::ToolPlan;

struct GenRequest {
    sampling: Sampling,
    prompt_ids: Vec<i32>,
    max_tokens: usize,
    stop_strings: Vec<String>,
    tools: ToolPlan,
    parse_chat: bool,
    answer_tree: bool,
    retry_draft: bool,
    verification_cache: bool,
    tx: mpsc::UnboundedSender<StreamMsg>,
}

enum EngineCmd {
    Generate(GenRequest),
    Unload {
        is_sleep: bool,
        reply: oneshot::Sender<Result<(), String>>,
    },
    Load {
        reply: oneshot::Sender<Result<(), String>>,
    },
}

struct SharedMetrics {
    started_unix: u64,
    loaded: AtomicBool,
    loading: AtomicBool,
    asleep: AtomicBool,
    auto_load: AtomicBool,
    external_sleep: AtomicBool,
    in_flight: AtomicUsize,
    running: AtomicUsize,
    queued: AtomicUsize,
    total_requests: AtomicU64,
    total_output_tokens: AtomicU64,
    last_request_at: AtomicU64,
    last_timings: Mutex<Option<JsonValue>>,
}

struct AppState {
    cfg: ServerConfig,
    tok: Arc<BpeTokenizer>,
    chat: Arc<ChatRenderer>,
    cmd_tx: mpsc::UnboundedSender<EngineCmd>,
    metrics: Arc<SharedMetrics>,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

// Also the extra history retained by the target sliding ring.
const PREFILL_ROWS: usize = 4096;
// A verification writes all physical rows, even the siblings rejected
// before release. Leave room for those cells past the transcript.
const MAX_REPLAY: usize = PREFILL_ROWS - TREE_ROWS;

#[derive(Default)]
struct SlotCache {
    // Only rows originating in prefill are canonical input for another request.
    prompt_rows: usize,
    // Exclusive end of committed draft taps, including unreported rows.
    tap_end: usize,
    // Earliest replay position whose target attention window is still intact.
    replay_floor: usize,
    // Only a base slot owns the prefix stored across this many slots.
    span: usize,
    tokens: Vec<i32>,
    hot_prefix: usize,
    allow_retry: bool,
    in_use: bool,
}

// Retain only text that could still be the start of a stop sequence.
// Match UTF-8 text after detokenization, never hidden reasoning or tool input.
#[derive(Default)]
struct StopBuffer {
    pending: String,
    matched: Option<String>,
}

impl StopBuffer {
    // Filter final buffered text before validating pending tool calls.
    // A stop in the tail can remove all later calls from the turn.
    fn filter(&mut self, events: &mut Vec<ParseEvent>, stops: &[String]) {
        if stops.is_empty() {
            return;
        }
        events.retain_mut(|event| {
            if self.matched.is_some() {
                return false;
            }
            if let ParseEvent::Content(text) = event {
                *text = self.push(std::mem::take(text), stops);
                return !text.is_empty();
            }
            true
        });
    }

    fn push(&mut self, text: String, stops: &[String]) -> String {
        if self.matched.is_some() {
            return String::new();
        }
        if stops.is_empty() {
            return text;
        }
        let mut buf = if self.pending.is_empty() {
            text
        } else {
            self.pending.push_str(&text);
            std::mem::take(&mut self.pending)
        };
        let mut keep = 0;
        let mut first = None;
        for stop in stops.iter().filter(|s| !s.is_empty()) {
            if let Some(at) = buf.find(stop.as_str()) {
                if first.is_none_or(|pos| at < pos) {
                    first = Some(at);
                    self.matched = Some(stop.clone());
                }
            } else if first.is_none() {
                let max = buf.len().min(stop.len() - 1);
                for len in (keep + 1..=max).rev() {
                    if buf.as_bytes().ends_with(&stop.as_bytes()[..len]) {
                        keep = len;
                        break;
                    }
                }
            }
        }
        if let Some(at) = first {
            buf.truncate(at);
        } else if keep > 0 {
            // A suffix matching a valid UTF-8 prefix starts on a character boundary.
            self.pending = buf.split_off(buf.len() - keep);
        }
        buf
    }
}

struct ActiveReq {
    req: GenRequest,
    base_slot: usize,
    span_slots: usize,
    cur_pos: usize,
    anchor: i32,
    prompt_n: usize,
    cache_n: usize,
    prompt_ms: f64,
    t_decode_start: Instant,
    generated_count: usize,
    windows: usize,
    budget: Option<BudgetTiming>,
    retry_tokens: Vec<i32>,
    draft_offered: usize,
    draft_accepted: usize,
    checkpoint_hits: usize,
    checkpoint_enabled: bool,
    detok: StreamDetokenizer,
    parser: GlimmerParser,
    stop: StopBuffer,
    has_tool_calls: bool,
    finished: Option<String>,
}

// Never use a slot's old continuation unless the new request has
// independently reproduced its entire prefix, including the handoff.
// The last token of the prefix is the still-unprocessed anchor.
fn retry_block(previous: &[i32], prefix: &[i32]) -> Option<[i32; DFLASH_BLOCK]> {
    let start = prefix.len().checked_sub(1)?;
    let block = previous.get(start..start + DFLASH_BLOCK)?;
    previous
        .starts_with(prefix)
        .then(|| block.try_into().unwrap())
}

impl ActiveReq {
    fn use_answer_tree(&self, max_kv_len: usize) -> bool {
        // 32-row tree verification runs at ~same latency as 16-row linear up to 32K ctx
        // The sliding ring also reserves space for the full prefill chunk.
        const MAX_TREE_CTX: usize = 32_768;
        self.req.answer_tree && max_kv_len <= MAX_TREE_CTX
    }

    fn push_token(&mut self, tok: &BpeTokenizer, id: i32, slot_tokens: &mut Vec<i32>) {
        if self.finished.is_some() {
            return;
        }
        if self.req.tx.is_closed() {
            self.finished = Some("cancelled".into());
            return;
        }
        slot_tokens.push(id);
        self.generated_count += 1;

        if tok.is_stop_id(id) {
            self.finish_stream(tok, "stop");
            return;
        }

        let piece = self.detok.push(tok, id);
        self.feed_piece(piece);
        if self.stop.matched.is_some() {
            self.finish_stream(tok, "stop");
        } else if self.generated_count >= self.req.max_tokens {
            self.finish_stream(tok, "length");
        }
    }

    fn send_visible(&self, text: String) {
        if !text.is_empty() {
            let msg = if self.req.parse_chat {
                StreamMsg::Event(ParseEvent::Content(text))
            } else {
                StreamMsg::RawText(text)
            };
            let _ = self.req.tx.send(msg);
        }
    }

    fn send_events(&mut self, events: Vec<ParseEvent>) {
        for ev in events {
            if matches!(ev, ParseEvent::ToolCall(_)) {
                self.has_tool_calls = true;
            }
            let _ = self.req.tx.send(StreamMsg::Event(ev));
        }
    }

    fn feed_piece(&mut self, piece: String) {
        if piece.is_empty() || self.stop.matched.is_some() {
            return;
        }
        if self.req.parse_chat {
            let mut events = self.parser.feed(&piece);
            self.stop.filter(&mut events, &self.req.stop_strings);
            self.send_events(events);
        } else {
            let visible = self.stop.push(piece, &self.req.stop_strings);
            self.send_visible(visible);
        }
    }

    fn finish_stream(&mut self, _tok: &BpeTokenizer, reason: &str) {
        if self.finished.is_some() {
            return;
        }
        // A token budget hit still wins over EOS or a stop string.
        let mut truncated = reason == "length" || self.generated_count >= self.req.max_tokens;
        let tail = self.detok.flush_lossy();
        self.feed_piece(tail);
        if self.req.parse_chat {
            let result = self.req.tools.finish(
                &mut self.parser, truncated, &mut self.stop, &self.req.stop_strings,
            );
            let (events, incomplete) = match result {
                Ok(done) => done,
                Err(message) => {
                    let _ = self.req.tx.send(StreamMsg::Error(message));
                    self.finished = Some("error".into());
                    return;
                }
            };
            truncated |= incomplete;
            self.send_events(events);
        }
        let unmatched = std::mem::take(&mut self.stop.pending);
        self.send_visible(unmatched);

        let final_reason = if truncated {
            "length".to_string()
        } else if reason == "stop" && self.has_tool_calls {
            "tool_calls".to_string()
        } else {
            reason.to_string()
        };
        let timings = GenTimings {
            prompt_n: self.prompt_n,
            cache_n: self.cache_n,
            prompt_ms: self.prompt_ms,
            predicted_n: self.generated_count,
            predicted_ms: self.t_decode_start.elapsed().as_secs_f64() * 1000.0,
            decode_windows: self.windows,
            budget: self.budget,
            draft_n: self.draft_offered,
            draft_n_accepted: self.draft_accepted,
            checkpoint_hits: self.checkpoint_hits,
        };
        let _ = self.req.tx.send(StreamMsg::Done {
            finish_reason: final_reason.clone(),
            stop_sequence: self.stop.matched.take(),
            timings,
        });
        self.finished = Some(final_reason);
    }
}

fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

impl SlotCache {
    fn release(&mut self, processed: usize) {
        // A cutoff can hide the end of a verified block from the transcript.
        // A shorter request rebuilds its own draft tail, but cannot recover
        // target rows overwritten by a previous longer request.
        self.tap_end = processed;
        self.replay_floor = self.replay_floor.max(processed.saturating_sub(MAX_REPLAY));
        self.in_use = false;
    }

    fn reusable_prefix(&self, prompt: &[i32]) -> usize {
        // Only prefill rows are canonical. Tool serialization and omission of
        // reasoning can change the entire decoded suffix without changing them.
        let limit = self.prompt_rows.min(prompt.len().saturating_sub(1));
        let mut reuse = common_prefix_len(&self.tokens, &prompt[..limit]);
        if self.tap_end > crate::dflash::DFLASH_WINDOW && prompt.len() < self.tap_end {
            // A shorter tail reaches behind the oldest retained draft tap.
            // Re-ingest that whole window, never the overwritten taps.
            reuse = reuse.min(prompt.len().saturating_sub(crate::dflash::DFLASH_WINDOW));
        }
        if reuse < self.replay_floor { 0 } else { reuse }
    }
}

fn claim_slots(slots: &mut [SlotCache], base: usize, span: usize) {
    // A free continuation slot can still back an earlier base's global
    // KV. Invalidate that owner before any of its cells are reassigned.
    for (i, slot) in slots[..base].iter_mut().enumerate() {
        if i + slot.span > base {
            debug_assert!(!slot.in_use);
            *slot = SlotCache::default();
        }
    }
    for slot in &mut slots[base + 1..base + span] {
        *slot = SlotCache { in_use: true, ..Default::default() };
    }
    slots[base].in_use = true;
    slots[base].span = span;
}

fn allocate_slots(slots: &mut [SlotCache], prompt: &[i32], span: usize) -> Option<(usize, usize)> {
    let n = slots.len();
    if span == 1 {
        // Pick free slot with longest valid prefix reuse!
        let mut best_slot: Option<usize> = None;
        let mut best_reuse: usize = 0;
        let mut best_empty: Option<usize> = None;
        const SHORT_PREFIX: usize = 256;
        let mut protected = false;
        for (i, s) in slots.iter().enumerate() {
            if s.in_use {
                continue;
            }
            if s.tokens.is_empty() && best_empty.is_none() {
                best_empty = Some(i);
            }
            let max_lcp = prompt.len().saturating_sub(1);
            let valid_reuse = s.reusable_prefix(prompt);
            // Avoid evicting a repeated prompt for a different request
            // sharing just its opening. Never sacrifice a longer match
            // between occupied slots or reserve a slot against admission.
            let avoid = valid_reuse < s.hot_prefix && valid_reuse < max_lcp;
            if valid_reuse > best_reuse || (valid_reuse == best_reuse && protected && !avoid) {
                best_reuse = valid_reuse;
                best_slot = Some(i);
                protected = avoid;
            }
        }
        // Use spare capacity for a new short prefix. Keep long prefix
        // hits where the cost of rebuilding the KV cache would be high.
        if protected && best_reuse < SHORT_PREFIX && best_empty.is_some() {
            best_slot = best_empty;
            best_reuse = 0;
        }
        let chosen = best_slot
            .or(best_empty)
            .or_else(|| slots.iter().position(|s| !s.in_use))?;
        claim_slots(slots, chosen, 1);
        return Some((chosen, best_reuse));
    }

    // Contiguous multi-slot allocation for giant >65K contexts (up to 1,048,576 tokens!)
    if span > n {
        return None;
    }
    // Compare all available bases before claiming any continuation cells.
    let mut best = None;
    for base in 0..=(n - span) {
        if slots[base..base + span].iter().all(|s| !s.in_use) {
            let reuse = slots[base].reusable_prefix(prompt);
            if best.is_none_or(|(_, previous)| reuse > previous) {
                best = Some((base, reuse));
            }
        }
    }
    let (base, reuse) = best?;
    claim_slots(slots, base, span);
    Some((base, reuse))
}

fn load_gpu_runtime(
    mf: &BasaltMmap,
    cfg: &ServerConfig,
) -> Result<(GlimmerEngine, DFlashDrafter), String> {
    let mut eng = GlimmerEngine::load(mf, cfg.slots, cfg.slot_global_ctx, true, PREFILL_ROWS)?;
    let mut df = DFlashDrafter::load(mf, cfg.slots, cfg.slots)?;
    // Warm up B=1 Mega-Graph for both <256 and >=256 split buckets so first request has zero capture latency!
    let warm_short = vec![
        200000i32, 200022, 1556, 200023, 19873, 200008, 200022, 140680,
    ];
    let _ = df.generate_single_spec(
        &mut eng,
        0,
        &warm_short,
        16,
        PrecisionMode::FullW4A4,
        PrecisionMode::FullW4A4,
        true,
    );
    let warm_med = vec![19873i32; 300];
    let _ = df.generate_single_spec(
        &mut eng,
        0,
        &warm_med,
        16,
        PrecisionMode::FullW4A4,
        PrecisionMode::FullW4A4,
        true,
    );
    Ok((eng, df))
}

// Prefill samples the first token. Any further token requires room for
// every physical row of a linear verification, even on a tiny output budget.
fn prompt_fits(tokens: usize, max_tokens: usize, capacity: usize) -> bool {
    tokens > 0 && if max_tokens == 1 {
        tokens < capacity
    } else {
        can_verify(tokens, capacity)
    }
}

fn can_verify(pos: usize, capacity: usize) -> bool {
    capacity.saturating_sub(pos) >= DFLASH_BLOCK
}

fn engine_worker_loop(
    mf: Arc<BasaltMmap>,
    tok: Arc<BpeTokenizer>,
    cfg: ServerConfig,
    metrics: Arc<SharedMetrics>,
    mut cmd_rx: mpsc::UnboundedReceiver<EngineCmd>,
) {
    let mut gpu: Option<(GlimmerEngine, DFlashDrafter)> = match load_gpu_runtime(&mf, &cfg) {
        Ok(pair) => {
            metrics.loaded.store(true, Ordering::SeqCst);
            metrics.loading.store(false, Ordering::SeqCst);
            metrics.asleep.store(false, Ordering::SeqCst);
            metrics.auto_load.store(true, Ordering::SeqCst);
            metrics.external_sleep.store(false, Ordering::SeqCst);
            Some(pair)
        }
        Err(e) => {
            eprintln!("[glimmer-rs serve] FATAL initial GPU load error: {e}");
            std::process::exit(1);
        }
    };

    let mut slots: Vec<SlotCache> = (0..cfg.slots).map(|_| SlotCache::default()).collect();
    let mut pending: VecDeque<GenRequest> = VecDeque::new();
    let mut active: Vec<ActiveReq> = Vec::new();
    let mut active_set_dirty = true;
    let answer_header = tok.encode("<|eom|><|start|>assistant to=user<|message|>");

    loop {
        // Block when idle to keep CPU at 0%
        if active.is_empty() && pending.is_empty() {
            match cmd_rx.blocking_recv() {
                Some(cmd) => {
                    if !handle_cmd(
                        cmd,
                        &mf,
                        &cfg,
                        &metrics,
                        &mut gpu,
                        &mut slots,
                        &mut pending,
                        &active,
                    ) {
                        break;
                    }
                }
                None => break,
            }
        }

        // Drain any newly queued commands without blocking
        while let Ok(cmd) = cmd_rx.try_recv() {
            if !handle_cmd(
                cmd,
                &mf,
                &cfg,
                &metrics,
                &mut gpu,
                &mut slots,
                &mut pending,
                &active,
            ) {
                return;
            }
        }

        // Drop pending requests whose clients already disconnected
        while let Some(front) = pending.front() {
            if front.tx.is_closed() {
                pending.pop_front();
                metrics.queued.store(pending.len(), Ordering::SeqCst);
                metrics.in_flight.fetch_sub(1, Ordering::SeqCst);
            } else {
                break;
            }
        }

        // Admit pending requests into free slots (if GPU is loaded)
        if gpu.is_some() {
            while let Some(front) = pending.front() {
                let total_ctx_cap = cfg.slots * cfg.slot_global_ctx;
                if !prompt_fits(front.prompt_ids.len(), front.max_tokens, total_ctx_cap) {
                    let bad = pending.pop_front().unwrap();
                    metrics.queued.store(pending.len(), Ordering::SeqCst);
                    metrics.in_flight.fetch_sub(1, Ordering::SeqCst);
                    let _ = bad.tx.send(StreamMsg::Error(format!(
                        "prompt length {} leaves insufficient generation space (capacity {})",
                        bad.prompt_ids.len(),
                        total_ctx_cap
                    )));
                    continue;
                }
                let need =
                    (front.prompt_ids.len() + front.max_tokens.min(65536) + 32).min(total_ctx_cap);
                let span = ((need + cfg.slot_global_ctx - 1) / cfg.slot_global_ctx)
                    .max(1)
                    .min(cfg.slots);
                let Some((base_slot, reuse_len)) =
                    allocate_slots(&mut slots, &front.prompt_ids, span)
                else {
                    break; // No free slots yet — wait for active decode slots to finish
                };
                let req = pending.pop_front().unwrap();
                metrics.queued.store(pending.len(), Ordering::SeqCst);

                let (eng, df) = gpu.as_mut().unwrap();
                let t0 = Instant::now();
                let delta = &req.prompt_ids[reuse_len..];
                let first_tok = df.prefill_delta_with_taps(
                    eng,
                    base_slot,
                    delta,
                    reuse_len,
                    PrecisionMode::FullW4A4,
                    req.sampling,
                );
                let prompt_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let previous = &slots[base_slot].tokens;
                let allow_retry = cfg.reserve_answer
                    && req.retry_draft
                    && req.answer_tree
                    && req.parse_chat
                    && req.tools.declarations.is_empty()
                    && req.prompt_ids.len() < crate::engine::SLIDING_WINDOW;
                let retry_tokens = if allow_retry
                    && slots[base_slot].allow_retry
                    && previous.starts_with(&req.prompt_ids)
                {
                    previous[..previous.len().min(crate::engine::SLIDING_WINDOW)].to_vec()
                } else {
                    Vec::new()
                };
                slots[base_slot].hot_prefix = if previous.starts_with(&req.prompt_ids) {
                    req.prompt_ids.len()
                } else {
                    0
                };
                slots[base_slot].allow_retry = allow_retry;
                if reuse_len == 0 {
                    slots[base_slot].replay_floor = 0;
                }
                slots[base_slot].prompt_rows = req.prompt_ids.len();
                slots[base_slot].tokens.clear();
                slots[base_slot].tokens.extend_from_slice(&req.prompt_ids);

                let cur_pos = req.prompt_ids.len();
                let prompt_n = delta.len();
                let parser = req.tools.parser();
                let detok = StreamDetokenizer::new(&tok, req.parse_chat);
                let checkpoint_enabled = cfg.verification_cache
                    && req.verification_cache
                    && slots[base_slot].hot_prefix > 0
                    && !req.retry_draft;
                let mut act = ActiveReq {
                    req,
                    base_slot,
                    span_slots: span,
                    cur_pos,
                    anchor: first_tok,
                    prompt_n,
                    cache_n: reuse_len,
                    prompt_ms,
                    t_decode_start: Instant::now(),
                    generated_count: 0,
                    windows: 0,
                    budget: None,
                    retry_tokens,
                    draft_offered: 0,
                    draft_accepted: 0,
                    checkpoint_hits: 0,
                    checkpoint_enabled,
                    detok,
                    parser,
                    stop: StopBuffer::default(),
                    has_tool_calls: false,
                    finished: None,
                };
                act.push_token(&tok, first_tok, &mut slots[base_slot].tokens);
                if act.finished.is_some() {
                    slots[base_slot].release(act.cur_pos);
                    for s in base_slot + 1..base_slot + span {
                        slots[s].in_use = false;
                    }
                    metrics.in_flight.fetch_sub(1, Ordering::SeqCst);
                    metrics
                        .total_output_tokens
                        .fetch_add(act.generated_count as u64, Ordering::Relaxed);
                } else {
                    active.push(act);
                    active_set_dirty = true;
                }
                metrics.running.store(active.len(), Ordering::SeqCst);
            }
        } else if !pending.is_empty() {
            // Unloaded / asleep: reject pending requests cleanly if auto_load is disabled
            if !metrics.auto_load.load(Ordering::SeqCst) {
                while let Some(req) = pending.pop_front() {
                    metrics.in_flight.fetch_sub(1, Ordering::SeqCst);
                    let _ = req
                        .tx
                        .send(StreamMsg::Error("engine is unloaded/asleep".into()));
                }
                metrics.queued.store(0, Ordering::SeqCst);
            }
        }

        if active.is_empty() {
            continue;
        }

        // Run ONE lockstep Batched DFlash2 Zero-Sync Mega-Graph window across ALL active requests!
        let (eng, df) = gpu.as_mut().unwrap();
        let seq_ids: Vec<i32> = active.iter().map(|a| a.base_slot as i32).collect();
        let anchors: Vec<i32> = active.iter().map(|a| a.anchor).collect();
        let ctx_lens: Vec<i32> = active.iter().map(|a| a.cur_pos as i32).collect();
        let max_pos = active.iter().map(|a| a.cur_pos).max().unwrap_or(0);
        // Physical storage must cover every sibling, even though the
        // accepted path is at most one 16-token draft block.
        let tree = active.len() == 1
            && active[0].use_answer_tree(max_pos + TREE_ROWS)
            && max_pos + TREE_ROWS <= active[0].span_slots * cfg.slot_global_ctx;
        let proposal = if !tree {
            Proposal::Linear
        } else {
            let a = &active[0];
            if max_pos + TREE_ROWS <= crate::engine::SLIDING_WINDOW {
                a.budget
                    .and_then(|_| retry_block(&a.retry_tokens, &slots[a.base_slot].tokens))
                    .map_or(Proposal::Tree, Proposal::Retry)
            } else {
                Proposal::Tree
            }
        };
        let rows = if matches!(proposal, Proposal::Tree) {
            TREE_ROWS
        } else {
            DFLASH_BLOCK
        };
        let max_kv_len = max_pos + rows;
        // A cache trace must always begin at the first window. Stay on
        // the regular graph once a request joins a batch or leaves the ring.
        if !matches!(proposal, Proposal::Tree) || max_kv_len > crate::engine::SLIDING_WINDOW {
            for a in &mut active {
                a.checkpoint_enabled = false;
            }
        }
        let checkpoint_window = (active[0].checkpoint_enabled
            && active[0].windows < crate::checkpoint::WINDOWS)
            .then_some(active[0].windows);
        debug_assert!(active.iter().all(|a| a.cur_pos + rows <= a.span_slots * cfg.slot_global_ctx));
        let (committed_batch, checkpoint_hit, tree_end) = df.step_mega_batch(
            eng,
            &seq_ids,
            &anchors,
            &ctx_lens,
            active_set_dirty,
            max_kv_len,
            PrecisionMode::FullW4A4,
            true,
            proposal,
            active[0].req.max_tokens.saturating_sub(active[0].generated_count),
            checkpoint_window,
            &active.iter().map(|a| a.req.sampling).collect::<Vec<_>>(),
        );
        if checkpoint_hit {
            active[0].checkpoint_hits += 1;
        }
        active_set_dirty = false;

        let mut any_finished = false;
        for (i, committed) in committed_batch.into_iter().enumerate() {
            let a = &mut active[i];
            let n_commit = committed.len();
            a.windows += 1;
            if let Some(budget) = a.budget.as_mut() {
                match proposal {
                    Proposal::Tree => {
                        budget.tree_windows += 1;
                        match tree_end.expect("solo tree result") {
                            TreeEnd::OutputLimit => budget.tree_output_limit += 1,
                            TreeEnd::FullBlock => budget.tree_full_block += 1,
                            TreeEnd::OutsideShortlist => budget.tree_outside_shortlist += 1,
                            TreeEnd::Pruned => budget.tree_pruned += 1,
                        }
                    }
                    Proposal::Retry(_) => {
                        budget.retry_windows += 1;
                        budget.retry_accepted += n_commit - 1;
                    }
                    Proposal::Linear => {}
                }
            }
            a.draft_offered += rows - 1;
            a.draft_accepted += n_commit.saturating_sub(1);
            a.cur_pos += n_commit;
            if let Some(&last) = committed.last() {
                a.anchor = last;
            }
            for &tid in &committed {
                if a.finished.is_some() {
                    break;
                }
                a.push_token(&tok, tid, &mut slots[a.base_slot].tokens);
            }
            let capacity = a.span_slots * cfg.slot_global_ctx;
            // At the first complete decode window past half the budget, leave
            // private reasoning if necessary. Never interrupt a tool or raw completion.
            let budget = a.req.max_tokens.div_ceil(2);
            if cfg.reserve_answer
                && a.finished.is_none()
                && a.req.parse_chat
                && a.req.tools.declarations.is_empty()
                && a.parser.is_reasoning()
                && a.generated_count >= budget
                && a.generated_count.saturating_sub(n_commit) < budget
                && a.generated_count + answer_header.len() < a.req.max_tokens
                && can_verify(a.cur_pos + 1 + answer_header.len(), capacity)
            {
                // The last sampled token is still the unprocessed anchor. Commit it
                // and the recipient transition to both KV and the DFlash tap ring.
                let start = Instant::now();
                let mut delta = vec![a.anchor];
                delta.extend_from_slice(&answer_header);
                a.anchor = df.prefill_delta_with_taps(
                    eng,
                    a.base_slot,
                    &delta,
                    a.cur_pos,
                    PrecisionMode::FullW4A4,
                    a.req.sampling,
                );
                a.budget = Some(BudgetTiming {
                    windows_before: a.windows,
                    tokens_before: a.generated_count,
                    elapsed_ms: start.duration_since(a.t_decode_start).as_secs_f64() * 1000.0,
                    transition_ms: start.elapsed().as_secs_f64() * 1000.0,
                    header_tokens: answer_header.len(),
                    tree_windows: 0,
                    tree_output_limit: 0,
                    tree_full_block: 0,
                    tree_outside_shortlist: 0,
                    tree_pruned: 0,
                    retry_windows: 0,
                    retry_accepted: 0,
                });
                a.cur_pos += delta.len();
                for &id in &answer_header {
                    a.push_token(&tok, id, &mut slots[a.base_slot].tokens);
                }
                a.push_token(&tok, a.anchor, &mut slots[a.base_slot].tokens);
                active_set_dirty = true;
            }
            if a.finished.is_none() && !can_verify(a.cur_pos, capacity) {
                a.finish_stream(&tok, "length");
            }
            if a.finished.is_some() {
                any_finished = true;
            }
        }

        if any_finished {
            let mut i = 0;
            while i < active.len() {
                if active[i].finished.is_some() {
                    let done = active.remove(i);
                    slots[done.base_slot].release(done.cur_pos);
                    for s in done.base_slot + 1..done.base_slot + done.span_slots {
                        slots[s].in_use = false;
                    }
                    let t = GenTimings {
                        prompt_n: done.prompt_n,
                        cache_n: done.cache_n,
                        prompt_ms: done.prompt_ms,
                        predicted_n: done.generated_count,
                        predicted_ms: done.t_decode_start.elapsed().as_secs_f64() * 1000.0,
                        decode_windows: done.windows,
                        budget: done.budget,
                        draft_n: done.draft_offered,
                        draft_n_accepted: done.draft_accepted,
                        checkpoint_hits: done.checkpoint_hits,
                    };
                    let mut tj = t.to_json();
                    if let Some(obj) = tj.as_object_mut() {
                        obj.insert("at".into(), json!(unix_now()));
                    }
                    *metrics.last_timings.lock().unwrap() = Some(tj);
                    metrics
                        .total_output_tokens
                        .fetch_add(done.generated_count as u64, Ordering::Relaxed);
                    metrics.in_flight.fetch_sub(1, Ordering::SeqCst);
                    active_set_dirty = true;
                } else {
                    i += 1;
                }
            }
            metrics.running.store(active.len(), Ordering::SeqCst);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_cmd(
    cmd: EngineCmd,
    mf: &BasaltMmap,
    cfg: &ServerConfig,
    metrics: &SharedMetrics,
    gpu: &mut Option<(GlimmerEngine, DFlashDrafter)>,
    slots: &mut [SlotCache],
    pending: &mut VecDeque<GenRequest>,
    active: &[ActiveReq],
) -> bool {
    match cmd {
        EngineCmd::Generate(req) => {
            metrics.total_requests.fetch_add(1, Ordering::Relaxed);
            metrics.last_request_at.store(unix_now(), Ordering::Relaxed);
            metrics.in_flight.fetch_add(1, Ordering::SeqCst);
            pending.push_back(req);
            metrics.queued.store(pending.len(), Ordering::SeqCst);
            true
        }
        EngineCmd::Unload { is_sleep, reply } => {
            if !active.is_empty() || !pending.is_empty() {
                let _ = reply.send(Err("engine is busy".into()));
                return true;
            }
            *gpu = None;
            for s in slots.iter_mut() {
                *s = SlotCache::default();
            }
            metrics.loaded.store(false, Ordering::SeqCst);
            metrics.asleep.store(is_sleep, Ordering::SeqCst);
            metrics.auto_load.store(false, Ordering::SeqCst);
            metrics.external_sleep.store(is_sleep, Ordering::SeqCst);
            let _ = reply.send(Ok(()));
            true
        }
        EngineCmd::Load { reply } => {
            if gpu.is_some() {
                metrics.loaded.store(true, Ordering::SeqCst);
                metrics.asleep.store(false, Ordering::SeqCst);
                metrics.auto_load.store(true, Ordering::SeqCst);
                metrics.external_sleep.store(false, Ordering::SeqCst);
                let _ = reply.send(Ok(()));
                return true;
            }
            metrics.loading.store(true, Ordering::SeqCst);
            match load_gpu_runtime(mf, cfg) {
                Ok(pair) => {
                    *gpu = Some(pair);
                    metrics.loaded.store(true, Ordering::SeqCst);
                    metrics.loading.store(false, Ordering::SeqCst);
                    metrics.asleep.store(false, Ordering::SeqCst);
                    metrics.auto_load.store(true, Ordering::SeqCst);
                    metrics.external_sleep.store(false, Ordering::SeqCst);
                    let _ = reply.send(Ok(()));
                }
                Err(e) => {
                    metrics.loading.store(false, Ordering::SeqCst);
                    let _ = reply.send(Err(e));
                }
            }
            true
        }
    }
}

fn model_entry(state: &AppState) -> JsonValue {
    let loaded = state.metrics.loaded.load(Ordering::SeqCst);
    let asleep = state.metrics.asleep.load(Ordering::SeqCst);
    let ctx_len = state.cfg.slots * state.cfg.slot_global_ctx;
    json!({
        "id": MODEL_ID,
        "object": "model",
        "created": state.metrics.started_unix,
        "owned_by": "glimmer-rs",
        "engine": "glimmer-rs",
        "source": "preset",
        "status": { "value": if loaded { "loaded" } else { "unloaded" } },
        "asleep": asleep,
        "meta": { "n_ctx": ctx_len },
        "architecture": {
            "input_modalities": ["text"],
            "output_modalities": ["text"]
        },
        "reasoning": {
            "supported_efforts": ["xhigh", "high", "medium", "low", "none"],
            "default_effort": "xhigh"
        },
        "kv": {
            "supported": ["int8"],
            "default": "int8",
            "experimental": []
        },
        "context_length": ctx_len
    })
}

async fn handle_props(State(st): State<Arc<AppState>>) -> Json<JsonValue> {
    let ctx_len = st.cfg.slots * st.cfg.slot_global_ctx;
    Json(json!({
        "total_slots": st.cfg.slots,
        "model_alias": MODEL_ID,
        "default_generation_settings": {
            "n_ctx": ctx_len
        },
        "modalities": {
            "vision": false,
            "audio": false
        },
        "engine": "glimmer-rs"
    }))
}

async fn handle_health(State(st): State<Arc<AppState>>) -> Json<JsonValue> {
    let loaded = st.metrics.loaded.load(Ordering::SeqCst);
    let loading = st.metrics.loading.load(Ordering::SeqCst);
    let ctx_len = st.cfg.slots * st.cfg.slot_global_ctx;
    Json(json!({
        "status": "ok",
        "max_context": ctx_len,
        "model": MODEL_ID,
        "images": false,
        "api_key": false,
        "loaded": loaded,
        "loading": loading,
        "service": "glimmer-rs",
        "percent": null,
        "swap": null
    }))
}

async fn handle_models(State(st): State<Arc<AppState>>) -> Json<JsonValue> {
    // Mesh's single-engine adapter treats every listed model as resident.
    // Keep the status endpoint available while warming up or parked for another engine.
    if !st.metrics.loaded.load(Ordering::SeqCst) || st.metrics.loading.load(Ordering::SeqCst) {
        return Json(json!({"object":"list", "data":[], "models":[]}));
    }
    let m = model_entry(&st);
    Json(json!({
        "object": "list",
        "data": [m.clone()],
        "models": [m]
    }))
}

async fn handle_status(State(st): State<Arc<AppState>>) -> Json<JsonValue> {
    let loaded = st.metrics.loaded.load(Ordering::SeqCst);
    let loading = st.metrics.loading.load(Ordering::SeqCst);
    let asleep = st.metrics.asleep.load(Ordering::SeqCst);
    let auto_load = st.metrics.auto_load.load(Ordering::SeqCst);
    let external_sleep = st.metrics.external_sleep.load(Ordering::SeqCst);
    let in_flight = st.metrics.in_flight.load(Ordering::SeqCst);
    let running = st.metrics.running.load(Ordering::SeqCst);
    let queued = st.metrics.queued.load(Ordering::SeqCst);
    let reqs = st.metrics.total_requests.load(Ordering::Relaxed);
    let last_req = st.metrics.last_request_at.load(Ordering::Relaxed);
    let last_timings = st.metrics.last_timings.lock().unwrap().clone();
    let ctx_len = st.cfg.slots * st.cfg.slot_global_ctx;

    Json(json!({
        "service": "glimmer-rs",
        "model": MODEL_ID,
        "verification_cache": st.cfg.verification_cache,
        "reserve_answer": st.cfg.reserve_answer,
        "loaded": loaded,
        "loading": loading,
        "load": null,
        "asleep": asleep,
        "auto_load": auto_load,
        "external_sleep": external_sleep,
        "engine": concat!("glimmer-rs-", env!("CARGO_PKG_VERSION"), "-sm120a"),
        "started": st.metrics.started_unix,
        "uptime_s": unix_now().saturating_sub(st.metrics.started_unix),
        "cache_max_tokens": ctx_len,
        "context": {
            "native": ctx_len,
            "max_positions": ctx_len,
            "elastic_kv_ceiling": null
        },
        "concurrency": {
            "serving": st.cfg.slots,
            "requested": st.cfg.slots,
            "running": running,
            "queued": queued,
            "preempted": 0,
            "preemptions": 0
        },
        "dialects": ["/v1/chat/completions", "/v1/completions", "/v1/messages"],
        "vision": { "enabled": false, "available": false, "error": null },
        // Mesh uses these counters for idle verification. Include prefill in
        // active work even before the first decode window starts.
        "active_requests": in_flight.saturating_sub(queued).max(running),
        "waiting_requests": queued,
        "activity": {
            "requests": reqs,
            "in_flight": in_flight,
            "last_request_at": last_req
        },
        "last_timings": last_timings,
        "models": [model_entry(&st)],
        "swap": null,
        "startup": {
            "state": if loading { "loading" } else { "ready" },
            "total": 1,
            "checked": 1,
            "failed": []
        }
    }))
}

async fn handle_metrics(State(st): State<Arc<AppState>>) -> Response {
    let running = st.metrics.running.load(Ordering::SeqCst);
    let queued = st.metrics.queued.load(Ordering::SeqCst);
    let total_reqs = st.metrics.total_requests.load(Ordering::Relaxed);
    let total_toks = st.metrics.total_output_tokens.load(Ordering::Relaxed);
    let body = format!(
        "# HELP llamacpp:requests_processing Number of requests currently processing\n\
         # TYPE llamacpp:requests_processing gauge\n\
         llamacpp:requests_processing {running}\n\
         # HELP llamacpp:requests_deferred Number of requests queued\n\
         # TYPE llamacpp:requests_deferred gauge\n\
         llamacpp:requests_deferred {queued}\n\
         # HELP glimmer_requests_total Total inference requests\n\
         # TYPE glimmer_requests_total counter\n\
         glimmer_requests_total {total_reqs}\n\
         # HELP glimmer_output_tokens_total Total generated tokens\n\
         # TYPE glimmer_output_tokens_total counter\n\
         glimmer_output_tokens_total {total_toks}\n"
    );
    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
        .into_response()
}

async fn handle_unload(State(st): State<Arc<AppState>>) -> Response {
    let (tx, rx) = oneshot::channel();
    if st
        .cmd_tx
        .send(EngineCmd::Unload {
            is_sleep: false,
            reply: tx,
        })
        .is_err()
    {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "worker stopped"})),
        )
            .into_response();
    }
    match rx.await {
        Ok(Ok(())) => (StatusCode::OK, Json(json!({"status": "unloaded"}))).into_response(),
        Ok(Err(e)) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "busy", "error": e})),
        )
            .into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "worker dropped"})),
        )
            .into_response(),
    }
}

async fn handle_sleep(State(st): State<Arc<AppState>>) -> Response {
    let (tx, rx) = oneshot::channel();
    if st
        .cmd_tx
        .send(EngineCmd::Unload {
            is_sleep: true,
            reply: tx,
        })
        .is_err()
    {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "worker stopped"})),
        )
            .into_response();
    }
    match rx.await {
        Ok(Ok(())) => (StatusCode::OK, Json(json!({"status": "asleep"}))).into_response(),
        Ok(Err(e)) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "busy", "error": e})),
        )
            .into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "worker dropped"})),
        )
            .into_response(),
    }
}

async fn handle_load_or_wake(
    State(st): State<Arc<AppState>>,
    status_word: &'static str,
) -> Response {
    let (tx, rx) = oneshot::channel();
    if st.cmd_tx.send(EngineCmd::Load { reply: tx }).is_err() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "worker stopped"})),
        )
            .into_response();
    }
    match rx.await {
        Ok(Ok(())) => (StatusCode::OK, Json(json!({"status": status_word}))).into_response(),
        Ok(Err(e)) => {
            (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response()
        }
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": "worker dropped"})),
        )
            .into_response(),
    }
}

async fn handle_load(st: State<Arc<AppState>>) -> Response {
    handle_load_or_wake(st, "loaded").await
}

async fn handle_wake(st: State<Arc<AppState>>) -> Response {
    handle_load_or_wake(st, "awake").await
}

fn extract_stop_strings(req: &JsonValue) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(s) = req.get("stop").or_else(|| req.get("stop_sequences")) {
        if let Some(one) = s.as_str() {
            out.push(one.to_string());
        } else if let Some(arr) = s.as_array() {
            for item in arr {
                if let Some(st) = item.as_str() {
                    out.push(st.to_string());
                }
            }
        }
    }
    out
}

fn render_openai_prompt(
    st: &AppState,
    req: &JsonValue,
) -> Result<(String, ToolPlan), String> {
    let messages = req
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or("missing messages array")?;
    let tools = ToolPlan::prepare(req)?;
    let effort = req
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .or_else(|| {
            req.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(|v| v.as_str())
        })
        .or_else(|| {
            if req.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false) {
                Some("low")
            } else {
                None
            }
        });
    let rf = req.get("response_format");
    let prompt = st.chat.render(
        messages,
        if tools.declarations.is_empty() { None } else { Some(&tools.declarations) },
        effort,
        rf,
        true,
        tools.opening.as_deref(),
        req["loop_guard"] != false,
    )?;
    Ok((prompt, tools))
}

async fn handle_apply_template(
    State(st): State<Arc<AppState>>,
    Json(req): Json<JsonValue>,
) -> Response {
    match render_openai_prompt(&st, &req) {
        Ok((prompt, _)) => (StatusCode::OK, Json(json!({ "prompt": prompt }))).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

async fn handle_tokenize(State(st): State<Arc<AppState>>, Json(req): Json<JsonValue>) -> Response {
    let text = req
        .get("content")
        .or_else(|| req.get("text"))
        .or_else(|| req.get("prompt"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let parse_special = req
        .get("parse_special")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let tokens = st.tok.encode_with_special(text, parse_special);
    (StatusCode::OK, Json(json!({ "tokens": tokens }))).into_response()
}

async fn handle_detokenize(
    State(st): State<Arc<AppState>>,
    Json(req): Json<JsonValue>,
) -> Response {
    let ids: Vec<i32> = req
        .get("tokens")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_i64().map(|n| n as i32))
                .collect()
        })
        .unwrap_or_default();
    let content = st.tok.decode(&ids);
    (StatusCode::OK, Json(json!({ "content": content }))).into_response()
}

async fn handle_mesh_count_tokens(
    State(st): State<Arc<AppState>>,
    Json(req): Json<JsonValue>,
) -> Response {
    let ctx_len = st.cfg.slots * st.cfg.slot_global_ctx;
    let prompt = if req.get("messages").is_some() {
        match render_openai_prompt(&st, &req) {
            Ok((p, _)) => p,
            Err(e) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response();
            }
        }
    } else if let Some(p) = req.get("prompt").and_then(|v| v.as_str()) {
        p.to_string()
    } else if let Some(inp) = req.get("input").and_then(|v| v.as_str()) {
        inp.to_string()
    } else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "Expected messages, prompt, or input" })),
        )
            .into_response();
    };
    let count = st.tok.encode(&prompt).len();
    (
        StatusCode::OK,
        Json(json!({
            "input_tokens": count,
            "max_model_len": ctx_len.saturating_sub(64)
        })),
    )
        .into_response()
}

fn tool_calls_to_openai_json(calls: &[ParsedToolCall]) -> Vec<JsonValue> {
    calls
        .iter()
        .map(|c| {
            json!({
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.name,
                    "arguments": serde_json::to_string(&c.arguments).unwrap_or_else(|_| "{}".into())
                }
            })
        })
        .collect()
}

fn check_prompt(st: &AppState, tokens: usize, budget: usize) -> Result<(), Response> {
    let capacity = st.cfg.slots * st.cfg.slot_global_ctx;
    if prompt_fits(tokens, budget, capacity) {
        return Ok(());
    }
    let message = if tokens == 0 {
        "prompt must not be empty".to_string()
    } else {
        format!("prompt length {tokens} leaves insufficient generation space (capacity {capacity})")
    };
    Err((StatusCode::BAD_REQUEST, Json(json!({
        "error": {"type":"invalid_request_error", "message":message}
    }))).into_response())
}

const MISSING_END: &str = "generation ended without a terminal event";

fn stream_error(message: &str) -> SseEvent {
    let err = json!({"error":{"message":message, "type":"server_error"}});
    SseEvent::default().data(err.to_string())
}

async fn handle_chat_completions(
    State(st): State<Arc<AppState>>,
    Json(req): Json<JsonValue>,
) -> Response {
    let (prompt, tools) = match render_openai_prompt(&st, &req) {
        Ok(x) => x,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": { "message": e, "type": "invalid_request_error" } })),
            )
                .into_response();
        }
    };
    let prompt_ids = st.tok.encode(&prompt);
    let max_tokens = req
        .get("max_completion_tokens")
        .or_else(|| req.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(8192)
        .clamp(1, 65536);
    if let Err(response) = check_prompt(&st, prompt_ids.len(), max_tokens) {
        return response;
    }
    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = req
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let stop_strings = extract_stop_strings(&req);
    let prompt_len = prompt_ids.len();
    let sampling = match Sampling::parse(&req, prompt_len) {
        Ok(opts) => opts,
        Err(e) => return (StatusCode::BAD_REQUEST,
            Json(json!({"error":{"type":"invalid_request_error","message":e}}))).into_response(),
    };

    let (tx, mut rx) = mpsc::unbounded_channel::<StreamMsg>();
    let gen_req = GenRequest {
        sampling,
        prompt_ids,
        max_tokens,
        stop_strings,
        tools,
        parse_chat: true,
        verification_cache: req
            .get("verification_cache")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        retry_draft: req
            .get("retry_draft")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        answer_tree: req
            .get("answer_tree")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        tx,
    };
    if st.cmd_tx.send(EngineCmd::Generate(gen_req)).is_err() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": { "message": "engine unavailable" } })),
        )
            .into_response();
    }

    let id = format!(
        "chatcmpl-{}",
        &uuid::Uuid::new_v4().simple().to_string()[..16]
    );
    let created = unix_now();

    if stream {
        let sse_stream = async_stream_chat(id, created, prompt_len, include_usage, rx);
        return Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    // Non-streaming aggregation
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    let mut finish_reason = "stop".to_string();
    let mut timings_opt: Option<GenTimings> = None;

    while let Some(msg) = rx.recv().await {
        match msg {
            StreamMsg::Event(ParseEvent::Content(s)) => content.push_str(&s),
            StreamMsg::Event(ParseEvent::Reasoning(s)) => reasoning.push_str(&s),
            StreamMsg::Event(ParseEvent::ToolCall(tc)) => tool_calls.push(tc),
            StreamMsg::RawText(s) => content.push_str(&s),
            StreamMsg::Done {
                finish_reason: fr,
                timings,
                ..
            } => {
                finish_reason = fr;
                timings_opt = Some(timings);
                break;
            }
            StreamMsg::Error(e) => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({ "error": { "message": e, "type": "server_error" } })),
                )
                    .into_response();
            }
        }
    }

    let mut message = Map::new();
    message.insert("role".into(), json!("assistant"));
    if content.is_empty() && !tool_calls.is_empty() {
        message.insert("content".into(), JsonValue::Null);
    } else {
        message.insert("content".into(), json!(content));
    }
    if !reasoning.is_empty() {
        message.insert("reasoning_content".into(), json!(reasoning));
    }
    if !tool_calls.is_empty() {
        message.insert(
            "tool_calls".into(),
            json!(tool_calls_to_openai_json(&tool_calls)),
        );
    }

    let Some(timings) = timings_opt else {
        return (StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error":{"message":MISSING_END,"type":"server_error"}}))).into_response();
    };
    let comp_tokens = timings.predicted_n;
    let mut resp = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_ID,
        "choices": [{
            "index": 0,
            "message": JsonValue::Object(message),
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": comp_tokens,
            "total_tokens": prompt_len + comp_tokens
        }
    });
    resp["timings"] = timings.to_json();
    (StatusCode::OK, Json(resp)).into_response()
}

fn async_stream_chat(
    id: String,
    created: u64,
    prompt_len: usize,
    include_usage: bool,
    rx: mpsc::UnboundedReceiver<StreamMsg>,
) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    struct ChatSseState {
        id: String,
        created: u64,
        prompt_len: usize,
        include_usage: bool,
        rx: mpsc::UnboundedReceiver<StreamMsg>,
        sent_role: bool,
        tool_idx: usize,
        done: bool,
        pending_events: VecDeque<SseEvent>,
    }

    let init = ChatSseState {
        id,
        created,
        prompt_len,
        include_usage,
        rx,
        sent_role: false,
        tool_idx: 0,
        done: false,
        pending_events: VecDeque::new(),
    };

    futures_util::stream::unfold(init, |mut s| async move {
        if let Some(ev) = s.pending_events.pop_front() {
            return Some((Ok(ev), s));
        }
        if s.done {
            return None;
        }
        if !s.sent_role {
            s.sent_role = true;
            let chunk = json!({
                "id": s.id,
                "object": "chat.completion.chunk",
                "created": s.created,
                "model": MODEL_ID,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant" },
                    "finish_reason": null
                }]
            });
            return Some((Ok(SseEvent::default().data(chunk.to_string())), s));
        }
        while let Some(msg) = s.rx.recv().await {
            match msg {
                StreamMsg::Event(ParseEvent::Reasoning(txt)) => {
                    let chunk = json!({
                        "id": s.id,
                        "object": "chat.completion.chunk",
                        "created": s.created,
                        "model": MODEL_ID,
                        "choices": [{
                            "index": 0,
                            "delta": { "reasoning_content": txt },
                            "finish_reason": null
                        }]
                    });
                    return Some((Ok(SseEvent::default().data(chunk.to_string())), s));
                }
                StreamMsg::Event(ParseEvent::Content(txt)) | StreamMsg::RawText(txt) => {
                    let chunk = json!({
                        "id": s.id,
                        "object": "chat.completion.chunk",
                        "created": s.created,
                        "model": MODEL_ID,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": txt },
                            "finish_reason": null
                        }]
                    });
                    return Some((Ok(SseEvent::default().data(chunk.to_string())), s));
                }
                StreamMsg::Event(ParseEvent::ToolCall(tc)) => {
                    let idx = s.tool_idx;
                    s.tool_idx += 1;
                    let args_str =
                        serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into());
                    let chunk = json!({
                        "id": s.id,
                        "object": "chat.completion.chunk",
                        "created": s.created,
                        "model": MODEL_ID,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": idx,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": { "name": tc.name, "arguments": args_str }
                                }]
                            },
                            "finish_reason": null
                        }]
                    });
                    return Some((Ok(SseEvent::default().data(chunk.to_string())), s));
                }
                StreamMsg::Done {
                    finish_reason,
                    timings,
                    ..
                } => {
                    let mut final_chunk = json!({
                        "id": s.id,
                        "object": "chat.completion.chunk",
                        "created": s.created,
                        "model": MODEL_ID,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason
                        }],
                        "timings": timings.to_json()
                    });
                    if s.include_usage {
                        final_chunk.as_object_mut().unwrap().insert(
                            "usage".into(),
                            json!({
                                "prompt_tokens": s.prompt_len,
                                "completion_tokens": timings.predicted_n,
                                "total_tokens": s.prompt_len + timings.predicted_n
                            }),
                        );
                    }
                    s.pending_events
                        .push_back(SseEvent::default().data("[DONE]"));
                    s.done = true;
                    return Some((Ok(SseEvent::default().data(final_chunk.to_string())), s));
                }
                StreamMsg::Error(e) => {
                    s.pending_events
                        .push_back(SseEvent::default().data("[DONE]"));
                    s.done = true;
                    return Some((Ok(stream_error(&e)), s));
                }
            }
        }
        s.done = true;
        s.pending_events.push_back(SseEvent::default().data("[DONE]"));
        Some((Ok(stream_error(MISSING_END)), s))
    })
}

async fn handle_completions(
    State(st): State<Arc<AppState>>,
    Json(req): Json<JsonValue>,
) -> Response {
    let prompt = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    let prompt_ids = st.tok.encode(prompt);
    let max_tokens = req
        .get("max_tokens")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(512)
        .clamp(1, 65536);
    if let Err(response) = check_prompt(&st, prompt_ids.len(), max_tokens) {
        return response;
    }
    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let stop_strings = extract_stop_strings(&req);
    let prompt_len = prompt_ids.len();
    let sampling = match Sampling::parse(&req, prompt_len) {
        Ok(opts) => opts,
        Err(e) => return (StatusCode::BAD_REQUEST,
            Json(json!({"error":{"type":"invalid_request_error","message":e}}))).into_response(),
    };

    let (tx, rx) = mpsc::unbounded_channel::<StreamMsg>();
    if st
        .cmd_tx
        .send(EngineCmd::Generate(GenRequest {
            sampling,
            prompt_ids,
            max_tokens,
            stop_strings,
            tools: ToolPlan::default(),
            parse_chat: false,
            answer_tree: false,
            retry_draft: false,
            verification_cache: false,
            tx,
        }))
        .is_err()
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "engine unavailable"})),
        )
            .into_response();
    }

    completion_response(rx, prompt_len, stream).await
}

async fn completion_response(
    mut rx: mpsc::UnboundedReceiver<StreamMsg>,
    prompt_len: usize,
    stream: bool,
) -> Response {
    let id = format!("cmpl-{}", &uuid::Uuid::new_v4().simple().to_string()[..16]);
    let created = unix_now();

    if stream {
        let s = futures_util::stream::unfold(
            (id, created, prompt_len, rx, false, VecDeque::new()),
            |(id, created, prompt_len, mut rx, mut done, mut pend)| async move {
                if let Some(ev) = pend.pop_front() {
                    return Some((
                        Ok::<SseEvent, Infallible>(ev),
                        (id, created, prompt_len, rx, done, pend),
                    ));
                }
                if done {
                    return None;
                }
                while let Some(msg) = rx.recv().await {
                    match msg {
                        StreamMsg::RawText(txt) => {
                            let c = json!({
                                "id": id, "object": "text_completion", "created": created, "model": MODEL_ID,
                                "choices": [{ "index": 0, "text": txt, "finish_reason": null }]
                            });
                            return Some((
                                Ok(SseEvent::default().data(c.to_string())),
                                (id, created, prompt_len, rx, done, pend),
                            ));
                        }
                        StreamMsg::Done {
                            finish_reason,
                            timings,
                            ..
                        } => {
                            let c = json!({
                                "id": id, "object": "text_completion", "created": created, "model": MODEL_ID,
                                "choices": [{ "index": 0, "text": "", "finish_reason": finish_reason }],
                                "usage": { "prompt_tokens": prompt_len, "completion_tokens": timings.predicted_n, "total_tokens": prompt_len + timings.predicted_n },
                                "timings": timings.to_json()
                            });
                            pend.push_back(SseEvent::default().data("[DONE]"));
                            done = true;
                            return Some((
                                Ok(SseEvent::default().data(c.to_string())),
                                (id, created, prompt_len, rx, done, pend),
                            ));
                        }
                        StreamMsg::Error(e) => {
                            pend.push_back(SseEvent::default().data("[DONE]"));
                            return Some((
                                Ok(stream_error(&e)),
                                (id, created, prompt_len, rx, true, pend),
                            ));
                        }
                        StreamMsg::Event(_) => {}
                    }
                }
                done = true;
                pend.push_back(SseEvent::default().data("[DONE]"));
                Some((
                    Ok(stream_error(MISSING_END)),
                    (id, created, prompt_len, rx, done, pend),
                ))
            },
        );
        return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
    }

    let mut text = String::new();
    let mut finish_reason = "stop".to_string();
    let mut timings_opt = None;
    while let Some(msg) = rx.recv().await {
        match msg {
            StreamMsg::RawText(s) => text.push_str(&s),
            StreamMsg::Done {
                finish_reason: fr,
                timings,
                ..
            } => {
                finish_reason = fr;
                timings_opt = Some(timings);
                break;
            }
            StreamMsg::Error(e) => {
                return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({ "error": e })))
                    .into_response();
            }
            _ => {}
        }
    }
    let Some(timings) = timings_opt else {
        return (StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"error":{"message":MISSING_END,"type":"server_error"}}))).into_response();
    };
    let comp_tokens = timings.predicted_n;
    let mut resp = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": MODEL_ID,
        "choices": [{ "index": 0, "text": text, "finish_reason": finish_reason }],
        "usage": { "prompt_tokens": prompt_len, "completion_tokens": comp_tokens, "total_tokens": prompt_len + comp_tokens }
    });
    resp["timings"] = timings.to_json();
    (StatusCode::OK, Json(resp)).into_response()
}

mod messages;

/// Convert Anthropic `/v1/messages` request into OpenAI-style messages + tools
fn anthropic_to_openai_req(req: &JsonValue) -> JsonValue {
    let mut messages = Vec::new();
    if let Some(sys) = req.get("system") {
        if let Some(s) = sys.as_str() {
            messages.push(json!({ "role": "system", "content": s }));
        } else if let Some(arr) = sys.as_array() {
            let joined: String = arr
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n");
            if !joined.is_empty() {
                messages.push(json!({ "role": "system", "content": joined }));
            }
        }
    }
    if let Some(arr) = req.get("messages").and_then(|v| v.as_array()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            if let Some(s) = m.get("content").and_then(|v| v.as_str()) {
                messages.push(json!({ "role": role, "content": s }));
            } else if let Some(blocks) = m.get("content").and_then(|v| v.as_array()) {
                let mut text_parts = Vec::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();
                let mut reasoning = String::new();
                for b in blocks {
                    let bt = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match bt {
                        "text" => {
                            if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                text_parts.push(t.to_string());
                            }
                        }
                        "thinking" => {
                            if let Some(t) = b.get("thinking").and_then(|v| v.as_str()) {
                                reasoning.push_str(t);
                            }
                        }
                        "tool_use" => {
                            let id = b.get("id").and_then(|v| v.as_str()).unwrap_or("");
                            let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            let inp = b.get("input").cloned().unwrap_or_else(|| json!({}));
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": { "name": name, "arguments": inp }
                            }));
                        }
                        "tool_result" => {
                            let id = b.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("");
                            let content_str = match b.get("content") {
                                Some(JsonValue::String(s)) => s.clone(),
                                Some(JsonValue::Array(a)) => a
                                    .iter()
                                    .filter_map(|x| x.get("text").and_then(|t| t.as_str()))
                                    .collect::<Vec<_>>()
                                    .join("\n"),
                                Some(other) => other.to_string(),
                                None => String::new(),
                            };
                            // The native template only sees text for tool results.
                            // Keep failed empty results distinct from successful ones.
                            let content_str = if b["is_error"] == true {
                                format!("[Tool error]\n{content_str}")
                            } else {
                                content_str
                            };
                            tool_results.push(json!({
                                "role": "tool",
                                "tool_call_id": id,
                                "content": content_str
                            }));
                        }
                        _ => {}
                    }
                }
                if !tool_results.is_empty() {
                    for tr in tool_results {
                        messages.push(tr);
                    }
                }
                if !text_parts.is_empty() || !tool_calls.is_empty() || !reasoning.is_empty() {
                    let mut obj = Map::new();
                    obj.insert("role".into(), json!(role));
                    obj.insert("content".into(), json!(text_parts.join("\n")));
                    if !reasoning.is_empty() {
                        obj.insert("reasoning_content".into(), json!(reasoning));
                    }
                    if !tool_calls.is_empty() {
                        obj.insert("tool_calls".into(), json!(tool_calls));
                    }
                    messages.push(JsonValue::Object(obj));
                }
            }
        }
    }
    let mut out = Map::new();
    out.insert("messages".into(), JsonValue::Array(messages));
    out.insert("loop_guard".into(), req["loop_guard"].clone());
    if let Some(tools) = req.get("tools").and_then(|v| v.as_array()) {
        let converted: Vec<JsonValue> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.get("name").cloned().unwrap_or(json!("")),
                        "description": t.get("description").cloned().unwrap_or(json!("")),
                        "parameters": t.get("input_schema").cloned().unwrap_or_else(|| json!({}))
                    }
                })
            })
            .collect();
        out.insert("tools".into(), JsonValue::Array(converted));
    }
    JsonValue::Object(out)
}

async fn handle_anthropic_count_tokens(
    State(st): State<Arc<AppState>>,
    Json(req): Json<JsonValue>,
) -> Response {
    let oai = match messages::prepare(&req) {
        Ok(prepared) => prepared,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
    };
    match render_openai_prompt(&st, &oai) {
        Ok((prompt, _)) => {
            let n = st.tok.encode(&prompt).len();
            (StatusCode::OK, Json(json!({ "input_tokens": n }))).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    }
}

async fn handle_anthropic_messages(
    State(st): State<Arc<AppState>>,
    Json(req): Json<JsonValue>,
) -> Response {
    let oai = match messages::prepare(&req) {
        Ok(prepared) => prepared,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
    };
    let (prompt, tools) = match render_openai_prompt(&st, &oai) {
        Ok(x) => x,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))).into_response(),
    };
    let prompt_ids = st.tok.encode(&prompt);
    let prompt_len = prompt_ids.len();
    let sampling = match Sampling::parse(&req, prompt_len) {
        Ok(opts) => opts,
        Err(e) => return (StatusCode::BAD_REQUEST,
            Json(json!({"error":{"type":"invalid_request_error","message":e}}))).into_response(),
    };
    let max_tokens = req
        .get("max_tokens")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(4096)
        .clamp(1, 65536);
    if let Err(response) = check_prompt(&st, prompt_ids.len(), max_tokens) {
        return response;
    }
    let stop_strings = extract_stop_strings(&req);
    let (tx, rx) = mpsc::unbounded_channel::<StreamMsg>();
    if st
        .cmd_tx
        .send(EngineCmd::Generate(GenRequest {
            sampling,
            prompt_ids,
            max_tokens,
            stop_strings,
            tools,
            parse_chat: true,
            verification_cache: req
                .get("verification_cache")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true),
            retry_draft: req
                .get("retry_draft")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false),
            answer_tree: req
                .get("answer_tree")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true),
            tx,
        }))
        .is_err()
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": "engine unavailable" })),
        )
            .into_response();
    }

    messages::respond(rx, prompt_len, req["stream"] == true, req["thinking"]["type"] == "disabled").await
}

pub fn run_server(cfg: ServerConfig) {
    let mf = Arc::new(BasaltMmap::open(&cfg.model_path).expect("open basalt model"));
    let tok = Arc::new(BpeTokenizer::from_basalt(&mf).expect("load tokenizer"));
    let chat = Arc::new(ChatRenderer::from_basalt(&mf).expect("load chat_template.jinja"));

    let metrics = Arc::new(SharedMetrics {
        started_unix: unix_now(),
        loaded: AtomicBool::new(false),
        loading: AtomicBool::new(true),
        asleep: AtomicBool::new(false),
        auto_load: AtomicBool::new(true),
        external_sleep: AtomicBool::new(false),
        in_flight: AtomicUsize::new(0),
        running: AtomicUsize::new(0),
        queued: AtomicUsize::new(0),
        total_requests: AtomicU64::new(0),
        total_output_tokens: AtomicU64::new(0),
        last_request_at: AtomicU64::new(0),
        last_timings: Mutex::new(None),
    });

    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<EngineCmd>();

    let w_mf = mf.clone();
    let w_tok = tok.clone();
    let w_cfg = cfg.clone();
    let w_metrics = metrics.clone();
    std::thread::Builder::new()
        .name("glimmer-gpu-worker".into())
        .spawn(move || {
            // A dead worker would leave a healthy-looking HTTP server with no GPU.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                engine_worker_loop(w_mf, w_tok, w_cfg, w_metrics, cmd_rx)
            }))
            .is_err()
            {
                std::process::exit(1);
            }
        })
        .expect("spawn gpu worker");

    let state = Arc::new(AppState {
        cfg: cfg.clone(),
        tok,
        chat,
        cmd_tx,
        metrics,
    });

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    rt.block_on(async move {
        let app = Router::new()
            .route("/health", get(handle_health))
            .route("/props", get(handle_props))
            .route("/v1/models", get(handle_models))
            .route("/v1/status", get(handle_status))
            .route("/metrics", get(handle_metrics))
            .route("/unload", post(handle_unload))
            .route("/load", post(handle_load))
            .route("/sleep", post(handle_sleep))
            .route("/wake", post(handle_wake))
            .route("/apply-template", post(handle_apply_template))
            .route("/tokenize", post(handle_tokenize))
            .route("/detokenize", post(handle_detokenize))
            .route("/v1/mesh/count_tokens", post(handle_mesh_count_tokens))
            .route("/v1/chat/completions", post(handle_chat_completions))
            .route("/v1/completions", post(handle_completions))
            .route("/v1/messages", post(handle_anthropic_messages))
            .route(
                "/v1/messages/count_tokens",
                post(handle_anthropic_count_tokens),
            )
            .route("/v1/v1/messages", post(handle_anthropic_messages))
            .route(
                "/v1/v1/messages/count_tokens",
                post(handle_anthropic_count_tokens),
            )
            .with_state(state);

        let addr = format!("{}:{}", cfg.host, cfg.port);
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .unwrap_or_else(|e| panic!("bind {addr} failed: {e}"));
        eprintln!(
            "[glimmer-rs serve] Listening on http://{addr} (model={MODEL_ID}, slots={}, ctx={})",
            cfg.slots,
            cfg.slots * cfg.slot_global_ctx
        );
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
            .expect("axum serve");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn raw_completion_never_swallows_failure_or_premature_end() {
        for explicit in [true, false] {
            for stream in [true, false] {
                let (tx, rx) = mpsc::unbounded_channel();
                tx.send(StreamMsg::RawText("prefix".into())).unwrap();
                if explicit {
                    tx.send(StreamMsg::Error("worker unavailable".into())).unwrap();
                }
                drop(tx);
                let response = completion_response(rx, 2, stream).await;
                let status = response.status();
                let body = axum::body::to_bytes(response.into_body(), 8192).await.unwrap();
                let text = std::str::from_utf8(&body).unwrap();
                let expected = if explicit { "worker unavailable" } else { "terminal event" };
                if stream {
                    let frames: Vec<_> = text.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
                    assert_eq!(frames.len(), 3, "{text}");
                    assert!(frames[0].contains("prefix"));
                    assert!(frames[1].contains("error") && frames[1].contains(expected));
                    assert_eq!(frames[2], "[DONE]");
                } else {
                    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
                    assert!(text.contains(expected));
                }
            }
        }
    }

    #[test]
    fn early_exit_cannot_retain_a_prefix_with_overwritten_draft_taps() {
        for (visible, processed, expected) in [
            (2048, 2062, 1), // length after two tokens
            (2047, 2062, 0), // receiver disappeared
            (4096, 4108, 2049), // exact append can also need lost taps
            (2040, 2048, 2039),  // surplus, no wrap
            (4096, 4095, 4095),  // ordinary append
        ] {
            let mut slots = [SlotCache::default()];
            let mut ids = vec![42; visible];
            assert_eq!(allocate_slots(&mut slots, &ids, 1), Some((0, 0)));
            slots[0].tokens = ids.clone();
            slots[0].prompt_rows = visible - 1;
            slots[0].release(processed);
            ids.push(43);
            if processed > crate::dflash::DFLASH_WINDOW && ids.len() < processed {
                // Target KV before the new tail can survive, but not a single
                // overwritten draft tap may be used to complete that tail.
                assert!(expected == 0 || ids.len() - expected >= crate::dflash::DFLASH_WINDOW);
            }
            assert_eq!(allocate_slots(&mut slots, &ids, 1), Some((0, expected)));
        }
    }

    #[test]
    fn admission_reserves_physical_space_for_first_verification() {
        for cap in [SLOT_GLOBAL_CTX, DEFAULT_SLOTS * SLOT_GLOBAL_CTX] {
            for remaining in 0..=DFLASH_BLOCK + 1 {
                let prompt = cap - remaining;
                assert_eq!(can_verify(prompt, cap), remaining >= DFLASH_BLOCK);
                assert_eq!(prompt_fits(prompt, 1, cap), remaining >= 1);
                for budget in [2, 65536] {
                    assert_eq!(prompt_fits(prompt, budget, cap), remaining >= DFLASH_BLOCK,
                               "capacity={cap}, remaining={remaining}, budget={budget}");
                }
            }
        }
        assert!(!prompt_fits(0, 1, MAX_CONTEXT));
        assert!(!prompt_fits(MAX_CONTEXT + 1, 1, MAX_CONTEXT));
    }

    #[test]
    fn stop_sequences_cover_splits_overlaps_and_unicode() {
        for parts in [
            vec!["hello α", "β", "🙂tail"],
            vec!["hello αβ🙂tail"],
            vec!["hel", "lo αβ", "🙂", "tail"],
        ] {
            let mut stop = StopBuffer::default();
            let stops = ["β🙂".into(), "αβ🙂".into(), "αβγ".into()];
            let result: String = parts.into_iter().map(|p| stop.push(p.into(), &stops)).collect();
            assert_eq!(result, "hello ");
            assert_eq!(stop.matched.as_deref(), Some("αβ🙂"));
            assert!(stop.pending.is_empty());
        }
        let mut stop = StopBuffer::default();
        let stops = ["aaab".into()];
        assert_eq!(stop.push("aaaa".into(), &stops), "a");
        assert_eq!(stop.push("xaaa".into(), &stops), "aaax");
        assert_eq!(stop.pending, "aaa");
        assert!(stop.matched.is_none());
    }

    #[test]
    fn reserialized_chat_reuses_only_the_prefilled_rows_even_after_cutoff() {
        for n in [8139, 121329] {
            for generated in [14, 32, 105] {
                let mut slot = SlotCache {
                    tokens: vec![1; n + generated], prompt_rows: n, ..Default::default()
                };
                // The last window may have committed beyond a capped reply.
                slot.release(n + generated + 12);
                for delta in [187, 264, 411] {
                    let mut next = vec![1; n + delta];
                    next[n] = 2;
                    assert_eq!(slot.reusable_prefix(&next), n);
                    next[n - 82] = 3;
                    assert_eq!(slot.reusable_prefix(&next), n - 82);
                    next[n - MAX_REPLAY] = 4;
                    assert_eq!(slot.reusable_prefix(&next), 0);
                }
            }
        }
    }

    #[test]
    fn repeated_long_input_rebuilds_the_draft_tail_without_stale_target_rows() {
        let n = 8139;
        let mut slot = SlotCache {
            tokens: vec![1; n + 32], prompt_rows: n, ..Default::default()
        };
        slot.release(n + 44);
        let input = vec![1; n];
        assert_eq!(slot.reusable_prefix(&input), n - crate::dflash::DFLASH_WINDOW);
        let shorter = &input[..n - 1500];
        assert_eq!(slot.reusable_prefix(shorter), shorter.len() - crate::dflash::DFLASH_WINDOW);
        // Shrinking twice cannot bring overwritten target KV back into existence.
        slot.tokens.truncate(shorter.len());
        slot.prompt_rows = shorter.len();
        slot.release(shorter.len());
        assert_eq!(slot.reusable_prefix(&input[..n - 2500]), 0);
    }

    #[test]
    fn multi_slot_affinity_selects_longest_available_valid_prefix() {
        let mut slots: [SlotCache; 6] = Default::default();
        let mut next = vec![7; 121740];
        for (base, rows) in [(1, 120000), (3, 121329)] {
            slots[base] = SlotCache {
                prompt_rows: rows, tokens: vec![7; rows + 14], span: 2, ..Default::default()
            };
            slots[base].release(rows + 13);
        }
        next[121329] = 9;
        assert_eq!(allocate_slots(&mut slots, &next, 2), Some((3, 121329)));
        assert_eq!(allocate_slots(&mut slots, &next, 2), Some((1, 120000)));
        assert_eq!(allocate_slots(&mut slots, &next, 2), None);
    }

    #[test]
    fn generated_suffix_is_replayed_from_the_last_prefill_boundary() {
        for (prompt_rows, generated, expected) in [
            (200, 128, 200), (1900, 148, 1900), (2000, 130, 2000),
            (5000, MAX_REPLAY, 5000), (5000, MAX_REPLAY + 1, 0),
            (70000, 180, 70000),
        ] {
            let n = prompt_rows + generated;
            let mut slot = SlotCache {
                tokens: vec![4; n], prompt_rows, ..Default::default()
            };
            slot.release(n);
            let mut next = vec![4; n + 20];
            assert_eq!(slot.reusable_prefix(&next), expected);
            next[n - 1] = 3;
            assert_eq!(slot.reusable_prefix(&next), expected);
            assert_eq!(slot.tokens.len(), n);
        }
    }

    #[test]
    fn append_replays_anchor_but_preserves_committed_prefix() {
        for (n, span) in [(8, 1), (4096, 1), (70000, 2)] {
            let mut slots = [SlotCache::default(), SlotCache::default()];
            slots[0].tokens = vec![4; n];
            slots[0].prompt_rows = n - 1;
            slots[0].span = span;
            let mut next = slots[0].tokens.clone();
            next.extend_from_slice(&[5, 6]);
            assert_eq!(allocate_slots(&mut slots, &next, span), Some((0, n - 1)));
            assert_eq!(slots[0].tokens.len(), n);
        }
    }

    #[test]
    fn reassigning_any_continuation_invalidates_only_its_owner() {
        let mut slots = [SlotCache::default(), SlotCache::default(),
                         SlotCache::default(), SlotCache::default()];
        let mut base = vec![101; 70000];
        assert_eq!(allocate_slots(&mut slots, &base, 2), Some((0, 0)));
        slots[0].tokens = base.clone();
        slots[0].prompt_rows = base.len() - 1;
        slots[0].in_use = false;
        slots[1].in_use = false;
        slots[3].tokens = vec![12, 13];
        slots[3].span = 1;
        assert_eq!(allocate_slots(&mut slots, &[202; 512], 1), Some((1, 0)));
        slots[1].tokens = vec![202; 512];
        slots[1].in_use = false;
        base.extend_from_slice(&[303, 304]);
        assert_eq!(allocate_slots(&mut slots, &base, 2), Some((0, 0)));
        assert_eq!(slots[3].tokens, vec![12, 13]);
    }

    #[test]
    fn hot_prefix_yields_to_exact_hits_and_busy_slots() {
        let mut slots = [
            SlotCache {
                tokens: vec![1, 2, 3, 4, 5],
                hot_prefix: 4,
                prompt_rows: 4,
                ..Default::default()
            },
            SlotCache::default(),
        ];
        assert_eq!(allocate_slots(&mut slots, &[1, 2, 7, 8], 1), Some((1, 0)));
        slots[1].tokens = vec![1, 2, 7, 8, 9];
        slots[1].prompt_rows = 4;
        slots[1].in_use = false;
        assert_eq!(allocate_slots(&mut slots, &[1, 2, 6, 7], 1), Some((1, 2)));
        assert_eq!(allocate_slots(&mut slots, &[1, 2, 6, 7], 1), Some((0, 2)));
        slots[0].in_use = false;
        slots[1].in_use = false;
        assert_eq!(allocate_slots(&mut slots, &[1, 2, 3, 4], 1), Some((0, 3)));
    }

    #[test]
    fn retries_require_a_complete_block_and_identical_history() {
        let history: Vec<i32> = (0..32).collect();
        assert!(retry_block(&history, &[]).is_none());
        assert!(retry_block(&history, &history[..18]).is_none());
        let prefix = &history[..17];
        assert_eq!(retry_block(&history, prefix).unwrap(), history[16..]);
        for i in 0..prefix.len() {
            let mut altered = prefix.to_vec();
            altered[i] += 1;
            assert!(retry_block(&history, &altered).is_none());
        }
    }
}

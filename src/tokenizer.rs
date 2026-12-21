#![allow(dead_code)]

use crate::basalt_loader::BasaltMmap;
use fancy_regex::Regex as FancyRegex;
use std::collections::HashMap;

pub const MARK_BASE: u32 = 0xF2600;

pub struct BpeTokenizer {
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, i32>,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub byte_to_char: [char; 256],
    pub char_to_byte: HashMap<char, u8>,
    pub pre_re: FancyRegex,
    pub special_tokens: Vec<(String, i32)>, // sorted longest-first
    pub id_bos: i32,
    pub id_eos: i32,
    pub id_start: i32,
    pub id_message: i32,
    pub id_eom: i32,
    pub id_eot: i32,
}

impl BpeTokenizer {
    pub fn from_basalt(mf: &BasaltMmap) -> Result<Self, String> {
        let vocab_bytes = mf
            .section_bytes("tokenizer/vocab.json")
            .ok_or("missing tokenizer/vocab.json")?;
        let merges_bytes = mf
            .section_bytes("tokenizer/merges.txt")
            .ok_or("missing tokenizer/merges.txt")?;

        let vocab_map: HashMap<String, i32> =
            serde_json::from_slice(vocab_bytes).map_err(|e| format!("vocab parse: {e}"))?;
        let max_id = vocab_map.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_token = vec![String::new(); max_id + 1];
        let mut special_tokens: Vec<(String, i32)> = Vec::new();
        for (tok, &id) in &vocab_map {
            if id >= 0 && (id as usize) < id_to_token.len() {
                id_to_token[id as usize] = tok.clone();
            }
            if id >= 200_000 || (tok.starts_with("<|") && tok.ends_with("|>")) {
                special_tokens.push((tok.clone(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let merges_str =
            std::str::from_utf8(merges_bytes).map_err(|e| format!("merges utf8: {e}"))?;
        let mut merge_ranks = HashMap::with_capacity(450_000);
        for (rank, line) in merges_str.lines().enumerate() {
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                merge_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }

        // Standard GPT-2 byte <-> unicode mapping
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1u8..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAEu8..=0xFFu8 {
            bs.push(b);
        }
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut byte_to_char = ['\0'; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        for (&b, &c) in bs.iter().zip(cs.iter()) {
            let ch = char::from_u32(c).unwrap();
            byte_to_char[b as usize] = ch;
            char_to_byte.insert(ch, b);
        }

        // Exact LLAMA_VOCAB_PRE_TYPE_GPT4O pattern from tokenizer/tokenizer.json
        let pre_pattern = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let pre_re = FancyRegex::new(pre_pattern).map_err(|e| format!("pre regex: {e}"))?;

        let id_bos = vocab_map.get("<|begin_of_text|>").copied().unwrap_or(200000);
        let id_eos = vocab_map.get("<|end_of_text|>").copied().unwrap_or(200001);
        let id_start = vocab_map.get("<|start|>").copied().unwrap_or(200022);
        let id_message = vocab_map.get("<|message|>").copied().unwrap_or(200023);
        let id_eom = vocab_map.get("<|eom|>").copied().unwrap_or(200007);
        let id_eot = vocab_map.get("<|eot|>").copied().unwrap_or(200008);

        Ok(Self {
            id_to_token,
            token_to_id: vocab_map,
            merge_ranks,
            byte_to_char,
            char_to_byte,
            pre_re,
            special_tokens,
            id_bos,
            id_eos,
            id_start,
            id_message,
            id_eom,
            id_eot,
        })
    }

    pub fn is_stop_id(&self, id: i32) -> bool {
        id == self.id_eot || id == self.id_eos
    }

    /// Decode a single token to raw bytes (returns None for framing control tokens if marked)
    pub fn token_bytes(&self, id: i32) -> Vec<u8> {
        if id < 0 || (id as usize) >= self.id_to_token.len() {
            return Vec::new();
        }
        let s = &self.id_to_token[id as usize];
        if id >= 200_000 || (s.starts_with("<|") && s.ends_with("|>")) {
            return s.as_bytes().to_vec();
        }
        let mut raw = Vec::with_capacity(s.len());
        for ch in s.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                raw.push(b);
            } else {
                let mut buf = [0u8; 4];
                raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        raw
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            raw.extend_from_slice(&self.token_bytes(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    /// Encode plain text WITHOUT parsing special tokens
    pub fn encode_ordinary(&self, text: &str) -> Vec<i32> {
        let mut ids = Vec::new();
        let mut cache: HashMap<&str, Vec<i32>> = HashMap::new();
        for mat in self.pre_re.find_iter(text).flatten() {
            let chunk = mat.as_str();
            if let Some(cached) = cache.get(chunk) {
                ids.extend_from_slice(cached);
                continue;
            }
            let chunk_ids = self.bpe_chunk(chunk);
            ids.extend_from_slice(&chunk_ids);
            if cache.len() < 32768 {
                cache.insert(chunk, chunk_ids);
            }
        }
        ids
    }

    /// Encode text WITH special-token parsing (exact parity with Basalt's parse_special=True!)
    pub fn encode(&self, text: &str) -> Vec<i32> {
        self.encode_with_special(text, true)
    }

    pub fn encode_with_special(&self, text: &str, parse_special: bool) -> Vec<i32> {
        if !parse_special || !text.contains("<|") {
            return self.encode_ordinary(text);
        }
        let mut ids = Vec::new();
        let mut pos = 0usize;
        let bytes = text.as_bytes();
        while pos < bytes.len() {
            // Find next "<|"
            let rest = &text[pos..];
            if let Some(rel) = rest.find("<|") {
                if rel > 0 {
                    ids.extend(self.encode_ordinary(&rest[..rel]));
                }
                let sp_start = pos + rel;
                let sp_rest = &text[sp_start..];
                let mut matched = None;
                for (tok, id) in &self.special_tokens {
                    if sp_rest.starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
                if let Some((len, id)) = matched {
                    ids.push(id);
                    pos = sp_start + len;
                } else {
                    // Not a special token: emit "<|" as ordinary text
                    ids.extend(self.encode_ordinary("<|"));
                    pos = sp_start + 2;
                }
            } else {
                ids.extend(self.encode_ordinary(rest));
                break;
            }
        }
        ids
    }

    fn bpe_chunk(&self, chunk: &str) -> Vec<i32> {
        let mut word: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        if word.is_empty() {
            return Vec::new();
        }
        if word.len() == 1 {
            if let Some(&id) = self.token_to_id.get(&word[0]) {
                return vec![id];
            }
            return Vec::new();
        }
        // Fast path: whole chunk directly in vocab
        let whole: String = word.concat();
        if let Some(&id) = self.token_to_id.get(&whole) {
            return vec![id];
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.merge_ranks.get(&(word[i].clone(), word[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", word[best_idx], word[best_idx + 1]);
            word[best_idx] = merged;
            word.remove(best_idx + 1);
            if word.len() == 1 {
                break;
            }
        }
        let mut out = Vec::with_capacity(word.len());
        for w in word {
            if let Some(&id) = self.token_to_id.get(&w) {
                out.push(id);
            }
        }
        out
    }
}

/// Incremental UTF-8 streaming detokenizer that emits private-use marks for Glimmer framing tokens
pub struct StreamDetokenizer {
    pending: Vec<u8>,
    id_start: i32,
    id_message: i32,
    id_eom: i32,
    id_eot: i32,
    id_eos: i32,
    mark_controls: bool,
}

pub const M_START: char = '\u{F2602}';
pub const M_MESSAGE: char = '\u{F2603}';
pub const M_EOM: char = '\u{F2604}';
pub const M_EOT: char = '\u{F2605}';

impl StreamDetokenizer {
    pub fn new(tok: &BpeTokenizer, mark_controls: bool) -> Self {
        Self {
            pending: Vec::new(),
            id_start: tok.id_start,
            id_message: tok.id_message,
            id_eom: tok.id_eom,
            id_eot: tok.id_eot,
            id_eos: tok.id_eos,
            mark_controls,
        }
    }

    pub fn push(&mut self, tok: &BpeTokenizer, id: i32) -> String {
        if self.mark_controls {
            let mark = if id == self.id_start {
                Some(M_START)
            } else if id == self.id_message {
                Some(M_MESSAGE)
            } else if id == self.id_eom {
                Some(M_EOM)
            } else if id == self.id_eot || id == self.id_eos {
                Some(M_EOT)
            } else {
                None
            };
            if let Some(m) = mark {
                let mut out = self.flush_lossy();
                out.push(m);
                return out;
            }
        } else if id == self.id_eot || id == self.id_eos {
            return self.flush_lossy();
        }
        self.pending.extend_from_slice(&tok.token_bytes(id));
        self.drain_valid_utf8()
    }

    fn drain_valid_utf8(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap());
                        self.pending.drain(..valid);
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len);
                    } else {
                        // Incomplete multi-byte UTF-8 sequence at end; wait for next token!
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush_lossy(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

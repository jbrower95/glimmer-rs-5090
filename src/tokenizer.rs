use crate::basalt_loader::BasaltMmap;
use std::collections::HashMap;

pub struct BpeTokenizer {
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, i32>,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub byte_to_char: [char; 256],
    pub char_to_byte: HashMap<char, u8>,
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
        for (tok, &id) in &vocab_map {
            if id >= 0 && (id as usize) < id_to_token.len() {
                id_to_token[id as usize] = tok.clone();
            }
        }

        let merges_str = std::str::from_utf8(merges_bytes).map_err(|e| format!("merges utf8: {e}"))?;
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

        Ok(Self {
            id_to_token,
            token_to_id: vocab_map,
            merge_ranks,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            if id < 0 || (id as usize) >= self.id_to_token.len() {
                continue;
            }
            let s = &self.id_to_token[id as usize];
            if s.starts_with("<|") && s.ends_with("|>") {
                raw.extend_from_slice(s.as_bytes());
                continue;
            }
            for ch in s.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    raw.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    /// Lightweight GPT-4o-style pre-tokenization + BPE encoding (sufficient for ASCII/code/prose testing & exact verification)
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut ids = Vec::new();
        let chunks = pre_split_ascii(text);
        for chunk in chunks {
            let mut word: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();
            if word.len() <= 1 {
                if let Some(w) = word.first() {
                    if let Some(&id) = self.token_to_id.get(w) {
                        ids.push(id);
                    }
                }
                continue;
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
            for w in word {
                if let Some(&id) = self.token_to_id.get(&w) {
                    ids.push(id);
                }
            }
        }
        ids
    }
}

fn pre_split_ascii(s: &str) -> Vec<&str> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let b = bytes[i];
        if b == b'\r' || b == b'\n' {
            while i < n && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                i += 1;
            }
            out.push(&s[start..i]);
        } else if b.is_ascii_digit() {
            let mut cnt = 0;
            while i < n && bytes[i].is_ascii_digit() && cnt < 3 {
                i += 1;
                cnt += 1;
            }
            out.push(&s[start..i]);
        } else if b == b' ' && i + 1 < n && bytes[i + 1].is_ascii_alphabetic() {
            i += 1;
            while i < n && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            out.push(&s[start..i]);
        } else if b.is_ascii_alphabetic() {
            while i < n && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            out.push(&s[start..i]);
        } else if b == b' ' && i + 1 < n && !bytes[i + 1].is_ascii_whitespace() && !bytes[i + 1].is_ascii_alphanumeric() {
            i += 1;
            while i < n && !bytes[i].is_ascii_whitespace() && !bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            out.push(&s[start..i]);
        } else if b.is_ascii_whitespace() {
            while i < n && bytes[i].is_ascii_whitespace() && bytes[i] != b'\r' && bytes[i] != b'\n' {
                i += 1;
            }
            // Leave trailing space attached to next word if followed by non-space
            if i - start > 1 && i < n && !bytes[i].is_ascii_whitespace() {
                i -= 1;
            }
            out.push(&s[start..i]);
        } else {
            while i < n && !bytes[i].is_ascii_whitespace() && !bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            out.push(&s[start..i]);
        }
    }
    out
}

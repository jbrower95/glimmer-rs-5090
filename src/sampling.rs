//! Wire defaults from Muse-Glimmer-1.5-30B-NVFP4/generation_config.json.
//! Keep in sync with the Sampling layout in cuda/sampling.cu.
use crate::engine::VOCAB;
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Sampling {
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub prompt_len: i32,
    pub prefill_offset: i32,
}
const _: () = assert!(std::mem::size_of::<Sampling>() == 32);

/// Part of the graph key. Only sampled lanes read the shortlist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sampler {
    Greedy,
    Tile64,
    Full,
}

impl Sampler {
    pub fn for_batch(batch: &[Sampling]) -> Self {
        let mut mode = Self::Greedy;
        for lane in batch.iter().filter(|lane| !lane.greedy()) {
            if lane.top_k > 64 {
                return Self::Full;
            }
            mode = Self::Tile64;
        }
        mode
    }
}

impl Sampling {
    pub fn parse(req: &Value, prompt_len: usize) -> Result<Self, String> {
        let number = |key: &str, default: f32, max: f32| match &req[key] {
            Value::Null => Ok(default),
            v => v
                .as_f64()
                .filter(|&f| f >= 0.0 && f <= max as f64)
                .map(|f| f as f32)
                .ok_or_else(|| format!("invalid {key}")),
        };
        let top_k = match &req["top_k"] {
            Value::Null => 64,
            v => match v.as_i64() {
                Some(-1 | 0) => VOCAB as i32,
                Some(n) if n > 0 => n.min(VOCAB as i64) as i32,
                _ => return Err("top_k must be a positive integer, 0 or -1".into()),
            },
        };
        let seed = match &req["seed"] {
            Value::Null => uuid::Uuid::new_v4().as_u64_pair().0,
            v => v
                .as_u64()
                .or_else(|| v.as_i64().map(|i| i as u64))
                .ok_or("seed must be a 64-bit integer")?,
        };
        Ok(Self {
            seed,
            temperature: number("temperature", 1.0, f32::MAX)?,
            top_p: number("top_p", 0.95, 1.0)?,
            top_k,
            min_p: number("min_p", 0.0, 1.0)?,
            prompt_len: prompt_len as i32,
            prefill_offset: 0,
        })
    }

    pub fn greedy(&self) -> bool {
        self.temperature == 0.0 || self.top_k == 1 || self.top_p == 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn meta_defaults_and_independent_streams() {
        let a = Sampling::parse(&json!({}), 83).unwrap();
        assert_eq!(
            (a.temperature, a.top_p, a.top_k, a.min_p),
            (1.0, 0.95, 64, 0.0)
        );
        assert!(!a.greedy());
        assert_ne!(
            a.seed,
            Sampling::parse(&json!({"seed":null}), 83).unwrap().seed
        );
    }

    #[test]
    fn overrides_preserve_explicit_zero() {
        let a = Sampling::parse(&json!({"temperature":0,"top_p":1,"top_k":0,"seed":0}), 9).unwrap();
        assert!(a.greedy());
        assert_eq!((a.top_k, a.seed, a.prompt_len), (VOCAB as i32, 0, 9));
        for q in [json!({"top_k":1}), json!({"top_p":0})] {
            assert!(Sampling::parse(&q, 0).unwrap().greedy());
        }
        let q = json!({"temperature":0.8,"top_p":0.7,"min_p":0.03,"top_k":11,"seed":-1});
        let a = Sampling::parse(&q, 1).unwrap();
        assert_eq!(
            (a.temperature, a.top_p, a.min_p, a.top_k, a.seed),
            (0.8, 0.7, 0.03, 11, u64::MAX)
        );
    }

    #[test]
    fn sampler_tracks_widest_non_greedy_lane() {
        let defaults = Sampling::parse(&json!({}), 7).unwrap();
        let greedy = Sampling::parse(&json!({"temperature":0,"top_k":0}), 7).unwrap();
        assert_eq!(Sampler::for_batch(&[greedy]), Sampler::Greedy);
        assert_eq!(Sampler::for_batch(&[defaults, greedy]), Sampler::Tile64);
        for k in [0, -1, 65, 512] {
            let wide = Sampling::parse(&json!({"top_k":k}), 7).unwrap();
            assert_eq!(Sampler::for_batch(&[defaults, wide]), Sampler::Full);
            assert_eq!(Sampler::for_batch(&[wide, greedy, defaults]), Sampler::Full);
        }
    }

    #[test]
    fn bad_sampling_fields_fail_before_queueing() {
        for q in [
            json!({"temperature":-1}),
            json!({"top_k":1.1}),
            json!({"top_k":-2}),
            json!({"top_p":1.01}),
            json!({"seed":"0"}),
            json!({"min_p":-0.5}),
        ] {
            assert!(Sampling::parse(&q, 0).is_err());
        }
    }
}

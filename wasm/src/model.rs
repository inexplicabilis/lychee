//! Ultra-fast `.lychee` v1 binary loader & zero-allocation inference engine in Rust/WebAssembly.
//! Supports Dense Transformers, Mixture-of-Experts (MoE), Mamba/SSM, and Hybrid architectures.

use std::collections::HashMap;

use crate::json::{parse_json, JsonValue};
use crate::quant::{
    axpy_f32_simd, dequant_matvec, dequant_row, dot_f32_simd, MatVecScratch, QuantType,
};

const LYCHEE_MAGIC: &[u8; 8] = b"LYCHEE\x00\x01";
const HEADER_SIZE: usize = 64;

#[derive(Debug, Clone, Copy)]
pub struct TensorRef {
    pub dtype: QuantType,
    pub rows: usize,
    pub cols: usize,
    pub offset: usize,
    pub size: usize,
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: QuantType,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub size: usize,
}

impl TensorMeta {
    pub fn rows(&self) -> usize {
        if self.shape.len() <= 1 {
            1
        } else {
            self.shape[..self.shape.len() - 1].iter().product()
        }
    }

    pub fn cols(&self) -> usize {
        *self.shape.last().unwrap_or(&1)
    }

    pub fn as_ref(&self) -> TensorRef {
        TensorRef {
            dtype: self.dtype,
            rows: self.rows(),
            cols: self.cols(),
            offset: self.offset,
            size: self.size,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_pos: usize,
    pub norm_type: u8, // 0 = rmsnorm, 1 = rmsnorm_plus1, 2 = layernorm
    pub norm_eps: f32,
    pub hidden_act: u8, // 0 = silu, 1 = gelu_tanh, 2 = relu
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub rope_style: u8, // 0 = none, 1 = neox, 2 = normal
    pub use_pos_embd: bool,
    pub embed_scale: f32,
    pub sliding_window: usize,
    pub attn_logit_softcap: f32,
    pub final_logit_softcap: f32,
    // MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    pub router_sigmoid: bool,
    // Mamba / SSM
    pub ssm_d_state: usize,
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_dt_rank: usize,
    // Per-layer types
    pub layer_types: Vec<String>,
}

struct FfnPlan {
    gate_w: Option<TensorRef>,
    gate_b: Option<Vec<f32>>,
    up_w: TensorRef,
    up_b: Option<Vec<f32>>,
    down_w: TensorRef,
    down_b: Option<Vec<f32>>,
}

struct MoePlan {
    router_w: TensorRef,
    router_b: Option<Vec<f32>>,
    experts: Vec<FfnPlan>,
    shared: Option<FfnPlan>,
    shared_gate_w: Option<TensorRef>,
}

struct AttnPlan {
    norm_w: Vec<f32>,
    norm_b: Option<Vec<f32>>,
    q_w: TensorRef,
    q_b: Option<Vec<f32>>,
    k_w: TensorRef,
    k_b: Option<Vec<f32>>,
    v_w: TensorRef,
    v_b: Option<Vec<f32>>,
    o_w: TensorRef,
    o_b: Option<Vec<f32>>,
    q_norm_w: Option<Vec<f32>>,
    k_norm_w: Option<Vec<f32>>,
    post_norm_w: Option<Vec<f32>>,
}

struct MambaPlan {
    norm_w: Vec<f32>,
    norm_b: Option<Vec<f32>>,
    in_w: TensorRef,
    in_b: Option<Vec<f32>>,
    conv_w: Vec<f32>,
    conv_b: Option<Vec<f32>>,
    x_w: TensorRef,
    dt_w: TensorRef,
    dt_b: Option<Vec<f32>>,
    a_neg_exp: Vec<f32>, // precomputed -exp(A_log)
    d_skip: Vec<f32>,
    out_w: TensorRef,
    out_b: Option<Vec<f32>>,
}

enum SeqMixer {
    Attention(AttnPlan),
    Mamba(MambaPlan),
}

enum ChannelMixer {
    None,
    Dense {
        norm_w: Vec<f32>,
        norm_b: Option<Vec<f32>>,
        ffn: FfnPlan,
        post_norm_w: Option<Vec<f32>>,
    },
    Moe {
        norm_w: Vec<f32>,
        norm_b: Option<Vec<f32>>,
        moe: MoePlan,
        post_norm_w: Option<Vec<f32>>,
    },
}

struct LayerPlan {
    seq: SeqMixer,
    chan: ChannelMixer,
}

struct LayerCache {
    // SIMD-aligned FP32 KV cache for max speed & exact precision
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    // Mamba SSM states (kept in f32 for recurrence stability)
    conv_state: Vec<f32>,
    ssm_state: Vec<f32>,
}

struct Scratch {
    x: Vec<f32>,
    pe: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    scores: Vec<f32>,
    proj: Vec<f32>,
    ffn_g: Vec<f32>,
    ffn_u: Vec<f32>,
    ffn_out: Vec<f32>,
    moe_out: Vec<f32>,
    router_logits: Vec<f32>,
    router_probs: Vec<f32>,
    // Mamba scratch
    m_xz: Vec<f32>,
    m_u: Vec<f32>,
    m_dbl: Vec<f32>,
    m_dt: Vec<f32>,
    m_y: Vec<f32>,
    // Sampling scratch
    sample_buf: Vec<f32>,
    matvec: MatVecScratch,
}

pub struct LycheeRuntime {
    pub data: Vec<u8>,
    pub metadata_json: Vec<u8>,
    pub tokenizer_json: Vec<u8>,
    pub cfg: ModelConfig,
    // Pre-indexed tensors (zero HashMap / String lookups in hot path!)
    token_embd: TensorRef,
    pos_embd: Option<TensorRef>,
    output_norm_w: Vec<f32>,
    output_norm_b: Option<Vec<f32>>,
    lm_head: TensorRef,
    layers: Vec<LayerPlan>,
    // Precomputed RoPE tables [max_seq_len * (rope_dim / 2)]
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    // Dynamic inference state
    caches: Vec<LayerCache>,
    scratch: Scratch,
    pub max_seq_len: usize,
    pub pos: usize,
    pub logits: Vec<f32>,
    pub history: Vec<u32>,
    rng_state: u64,
}

#[inline]
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn cfg_usize(obj: &JsonValue, key: &str, default: usize) -> usize {
    obj.get(key).and_then(|v| v.as_usize()).unwrap_or(default)
}

fn cfg_f32(obj: &JsonValue, key: &str, default: f32) -> f32 {
    obj.get(key)
        .and_then(|v| v.as_f64())
        .map(|n| n as f32)
        .unwrap_or(default)
}

fn cfg_bool(obj: &JsonValue, key: &str, default: bool) -> bool {
    obj.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
}

fn cfg_str(obj: &JsonValue, key: &str, default: &str) -> String {
    obj.get(key)
        .and_then(|v| v.as_str())
        .unwrap_or(default)
        .to_string()
}

fn load_1d(data: &[u8], tensors: &HashMap<String, TensorMeta>, name: &str) -> Result<Vec<f32>, String> {
    let meta = tensors
        .get(name)
        .ok_or_else(|| format!("Missing tensor '{}'", name))?;
    let rows = meta.rows();
    let cols = meta.cols();
    let mut out = vec![0.0f32; rows * cols];
    let raw = &data[meta.offset..meta.offset + meta.size];
    let rb = meta.dtype.row_bytes(cols);
    for r in 0..rows {
        dequant_row(
            &raw[r * rb..(r + 1) * rb],
            cols,
            meta.dtype,
            &mut out[r * cols..(r + 1) * cols],
        );
    }
    Ok(out)
}

fn load_opt_1d(data: &[u8], tensors: &HashMap<String, TensorMeta>, name: &str) -> Option<Vec<f32>> {
    if tensors.contains_key(name) {
        load_1d(data, tensors, name).ok()
    } else {
        None
    }
}

fn req_ref(tensors: &HashMap<String, TensorMeta>, name: &str) -> Result<TensorRef, String> {
    tensors
        .get(name)
        .map(|m| m.as_ref())
        .ok_or_else(|| format!("Missing tensor '{}'", name))
}

fn opt_ref(tensors: &HashMap<String, TensorMeta>, name: &str) -> Option<TensorRef> {
    tensors.get(name).map(|m| m.as_ref())
}

fn build_ffn_plan(data: &[u8], tensors: &HashMap<String, TensorMeta>, prefix: &str) -> Result<FfnPlan, String> {
    Ok(FfnPlan {
        gate_w: opt_ref(tensors, &format!("{}.ffn_gate.weight", prefix)),
        gate_b: load_opt_1d(data, tensors, &format!("{}.ffn_gate.bias", prefix)),
        up_w: req_ref(tensors, &format!("{}.ffn_up.weight", prefix))?,
        up_b: load_opt_1d(data, tensors, &format!("{}.ffn_up.bias", prefix)),
        down_w: req_ref(tensors, &format!("{}.ffn_down.weight", prefix))?,
        down_b: load_opt_1d(data, tensors, &format!("{}.ffn_down.bias", prefix)),
    })
}

impl LycheeRuntime {
    pub fn from_bytes(data: Vec<u8>, max_seq_len: usize) -> Result<Self, String> {
        if data.len() < HEADER_SIZE {
            return Err("Buffer too small to be a .lychee file".into());
        }
        if &data[0..8] != LYCHEE_MAGIC {
            return Err("Invalid .lychee file magic bytes".into());
        }
        let version = read_u32(&data, 8);
        if version != 1 {
            return Err(format!("Unsupported .lychee version {}", version));
        }

        let meta_offset = read_u64(&data, 16) as usize;
        let meta_size = read_u64(&data, 24) as usize;
        let tok_offset = read_u64(&data, 32) as usize;
        let tok_size = read_u64(&data, 40) as usize;
        let tensor_count = read_u32(&data, 48) as usize;
        let table_offset = read_u64(&data, 56) as usize;

        if meta_offset + meta_size > data.len() || tok_offset + tok_size > data.len() {
            return Err("Corrupt .lychee header offsets".into());
        }

        let metadata_json = data[meta_offset..meta_offset + meta_size].to_vec();
        let tokenizer_json = data[tok_offset..tok_offset + tok_size].to_vec();

        let meta_val = parse_json(&metadata_json)?;
        let c = meta_val
            .get("config")
            .ok_or_else(|| "Missing 'config' in .lychee metadata".to_string())?;

        let hidden_size = cfg_usize(c, "hidden_size", 512);
        let num_layers = cfg_usize(c, "num_hidden_layers", 1);
        let num_heads = cfg_usize(c, "num_attention_heads", 1);
        let num_kv_heads = cfg_usize(c, "num_key_value_heads", num_heads);
        let head_dim = cfg_usize(c, "head_dim", hidden_size / num_heads.max(1));

        let layer_types: Vec<String> = c
            .get("layer_types")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|x| x.as_str().unwrap_or("attention").to_string())
                    .collect()
            })
            .unwrap_or_else(|| vec!["attention".to_string(); num_layers]);

        let norm_str = cfg_str(c, "norm_type", "rmsnorm");
        let norm_type = match norm_str.as_str() {
            "layernorm" => 2,
            "rmsnorm_plus1" => 1,
            _ => 0,
        };
        let act_str = cfg_str(c, "hidden_act", "silu");
        let hidden_act = match act_str.as_str() {
            "gelu_tanh" | "gelu" => 1,
            "relu" => 2,
            _ => 0,
        };
        let rope_str = cfg_str(c, "rope_style", "neox");
        let rope_style = match rope_str.as_str() {
            "none" => 0,
            "neox" => 1,
            _ => 2,
        };
        let router_sigmoid = cfg_str(c, "router_act", "softmax") == "sigmoid";

        let cfg = ModelConfig {
            vocab_size: cfg_usize(c, "vocab_size", 32000),
            hidden_size,
            intermediate_size: cfg_usize(c, "intermediate_size", hidden_size * 4),
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            max_pos: cfg_usize(c, "max_position_embeddings", 2048),
            norm_type,
            norm_eps: cfg_f32(c, "norm_eps", 1e-5),
            hidden_act,
            rope_theta: cfg_f32(c, "rope_theta", 10000.0),
            rope_dim: cfg_usize(c, "rope_dim", head_dim),
            rope_style,
            use_pos_embd: cfg_bool(c, "use_pos_embd", false),
            embed_scale: cfg_f32(c, "embed_scale", 1.0),
            sliding_window: cfg_usize(c, "sliding_window", 0),
            attn_logit_softcap: cfg_f32(c, "attn_logit_softcap", 0.0),
            final_logit_softcap: cfg_f32(c, "final_logit_softcap", 0.0),
            num_experts: cfg_usize(c, "num_experts", 0),
            num_experts_per_tok: cfg_usize(c, "num_experts_per_tok", 2),
            norm_topk_prob: cfg_bool(c, "norm_topk_prob", true),
            router_sigmoid,
            ssm_d_state: cfg_usize(c, "ssm_d_state", 16),
            ssm_d_conv: cfg_usize(c, "ssm_d_conv", 4),
            ssm_d_inner: cfg_usize(c, "ssm_d_inner", hidden_size * 2),
            ssm_dt_rank: cfg_usize(c, "ssm_dt_rank", (hidden_size + 15) / 16),
            layer_types,
        };

        // Parse binary tensor table
        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut cursor = table_offset;
        for _ in 0..tensor_count {
            if cursor + 2 > data.len() {
                return Err("Truncated tensor table".into());
            }
            let name_len = read_u16(&data, cursor) as usize;
            cursor += 2;
            let name = std::str::from_utf8(&data[cursor..cursor + name_len])
                .map_err(|e| e.to_string())?
                .to_string();
            cursor += name_len;
            let dtype = QuantType::from_u8(data[cursor])?;
            let ndim = data[cursor + 1] as usize;
            cursor += 2;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(read_u32(&data, cursor) as usize);
                cursor += 4;
            }
            let offset = read_u64(&data, cursor) as usize;
            let size = read_u64(&data, cursor + 8) as usize;
            cursor += 16;
            if offset + size > data.len() {
                return Err(format!("Tensor '{}' points past EOF", name));
            }
            tensors.insert(
                name,
                TensorMeta {
                    dtype,
                    shape,
                    offset,
                    size,
                },
            );
        }

        // Pre-index global tensors
        let token_embd = req_ref(&tensors, "token_embd.weight")?;
        let pos_embd = opt_ref(&tensors, "pos_embd.weight");
        let output_norm_w = load_1d(&data, &tensors, "output_norm.weight")?;
        let output_norm_b = load_opt_1d(&data, &tensors, "output_norm.bias");
        let lm_head = opt_ref(&tensors, "output.weight").unwrap_or(token_embd);

        // Pre-index all layers and pre-dequantize all 1D weights/biases
        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut max_ffn_dim = cfg.intermediate_size;
        let mut max_cols = cfg.hidden_size.max(cfg.num_heads * cfg.head_dim).max(cfg.ssm_d_inner);

        for i in 0..cfg.num_layers {
            let p = format!("blk.{}", i);
            let is_mamba = cfg
                .layer_types
                .get(i)
                .map(|s| s.starts_with("mamba"))
                .unwrap_or(false);

            let seq = if is_mamba {
                let mut a_log = load_1d(&data, &tensors, &format!("{}.ssm_a", p))?;
                for v in &mut a_log {
                    *v = -v.exp();
                }
                SeqMixer::Mamba(MambaPlan {
                    norm_w: load_1d(&data, &tensors, &format!("{}.attn_norm.weight", p))?,
                    norm_b: load_opt_1d(&data, &tensors, &format!("{}.attn_norm.bias", p)),
                    in_w: req_ref(&tensors, &format!("{}.ssm_in.weight", p))?,
                    in_b: load_opt_1d(&data, &tensors, &format!("{}.ssm_in.bias", p)),
                    conv_w: load_1d(&data, &tensors, &format!("{}.ssm_conv1d.weight", p))?,
                    conv_b: load_opt_1d(&data, &tensors, &format!("{}.ssm_conv1d.bias", p)),
                    x_w: req_ref(&tensors, &format!("{}.ssm_x.weight", p))?,
                    dt_w: req_ref(&tensors, &format!("{}.ssm_dt.weight", p))?,
                    dt_b: load_opt_1d(&data, &tensors, &format!("{}.ssm_dt.bias", p)),
                    a_neg_exp: a_log,
                    d_skip: load_1d(&data, &tensors, &format!("{}.ssm_d", p))?,
                    out_w: req_ref(&tensors, &format!("{}.ssm_out.weight", p))?,
                    out_b: load_opt_1d(&data, &tensors, &format!("{}.ssm_out.bias", p)),
                })
            } else {
                SeqMixer::Attention(AttnPlan {
                    norm_w: load_1d(&data, &tensors, &format!("{}.attn_norm.weight", p))?,
                    norm_b: load_opt_1d(&data, &tensors, &format!("{}.attn_norm.bias", p)),
                    q_w: req_ref(&tensors, &format!("{}.attn_q.weight", p))?,
                    q_b: load_opt_1d(&data, &tensors, &format!("{}.attn_q.bias", p)),
                    k_w: req_ref(&tensors, &format!("{}.attn_k.weight", p))?,
                    k_b: load_opt_1d(&data, &tensors, &format!("{}.attn_k.bias", p)),
                    v_w: req_ref(&tensors, &format!("{}.attn_v.weight", p))?,
                    v_b: load_opt_1d(&data, &tensors, &format!("{}.attn_v.bias", p)),
                    o_w: req_ref(&tensors, &format!("{}.attn_output.weight", p))?,
                    o_b: load_opt_1d(&data, &tensors, &format!("{}.attn_output.bias", p)),
                    q_norm_w: load_opt_1d(&data, &tensors, &format!("{}.attn_q_norm.weight", p)),
                    k_norm_w: load_opt_1d(&data, &tensors, &format!("{}.attn_k_norm.weight", p)),
                    post_norm_w: load_opt_1d(&data, &tensors, &format!("{}.post_attn_norm.weight", p)),
                })
            };

            let has_moe = tensors.contains_key(&format!("{}.ffn_gate_inp.weight", p));
            let has_dense = tensors.contains_key(&format!("{}.ffn_up.weight", p));

            let chan = if has_moe {
                let router_w = req_ref(&tensors, &format!("{}.ffn_gate_inp.weight", p))?;
                let router_b = load_opt_1d(&data, &tensors, &format!("{}.ffn_gate_inp.bias", p));
                let n_exp = router_w.rows.max(cfg.num_experts);
                let mut experts = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    let fp = build_ffn_plan(&data, &tensors, &format!("{}.exp.{}", p, e))?;
                    max_ffn_dim = max_ffn_dim.max(fp.up_w.rows);
                    max_cols = max_cols.max(fp.down_w.cols);
                    experts.push(fp);
                }
                let shared = if tensors.contains_key(&format!("{}.shexp.ffn_down.weight", p)) {
                    let fp = build_ffn_plan(&data, &tensors, &format!("{}.shexp", p))?;
                    max_ffn_dim = max_ffn_dim.max(fp.up_w.rows);
                    max_cols = max_cols.max(fp.down_w.cols);
                    Some(fp)
                } else {
                    None
                };
                let shared_gate_w = opt_ref(&tensors, &format!("{}.shexp.shared_gate.weight", p));
                ChannelMixer::Moe {
                    norm_w: load_1d(&data, &tensors, &format!("{}.ffn_norm.weight", p))?,
                    norm_b: load_opt_1d(&data, &tensors, &format!("{}.ffn_norm.bias", p)),
                    moe: MoePlan {
                        router_w,
                        router_b,
                        experts,
                        shared,
                        shared_gate_w,
                    },
                    post_norm_w: load_opt_1d(&data, &tensors, &format!("{}.post_ffn_norm.weight", p)),
                }
            } else if has_dense {
                let fp = build_ffn_plan(&data, &tensors, &p)?;
                max_ffn_dim = max_ffn_dim.max(fp.up_w.rows);
                max_cols = max_cols.max(fp.down_w.cols);
                ChannelMixer::Dense {
                    norm_w: load_1d(&data, &tensors, &format!("{}.ffn_norm.weight", p))?,
                    norm_b: load_opt_1d(&data, &tensors, &format!("{}.ffn_norm.bias", p)),
                    ffn: fp,
                    post_norm_w: load_opt_1d(&data, &tensors, &format!("{}.post_ffn_norm.weight", p)),
                }
            } else {
                ChannelMixer::None
            };

            layers.push(LayerPlan { seq, chan });
        }

        // Precompute RoPE cos/sin table ONCE
        let eff_max_seq = max_seq_len.min(cfg.max_pos).max(1);
        let half_rope = cfg.rope_dim / 2;
        let mut rope_cos = Vec::new();
        let mut rope_sin = Vec::new();
        if cfg.rope_style != 0 && half_rope > 0 {
            rope_cos.resize(eff_max_seq * half_rope, 0.0);
            rope_sin.resize(eff_max_seq * half_rope, 0.0);
            let mut inv_freq = vec![0.0f32; half_rope];
            for i in 0..half_rope {
                inv_freq[i] = 1.0 / cfg.rope_theta.powf((2.0 * (i as f32)) / (cfg.rope_dim as f32));
            }
            for pos in 0..eff_max_seq {
                let pf = pos as f32;
                let base = pos * half_rope;
                for i in 0..half_rope {
                    let angle = pf * inv_freq[i];
                    rope_cos[base + i] = angle.cos();
                    rope_sin[base + i] = angle.sin();
                }
            }
        }

        // Allocate FP16 KV caches / SSM states
        let mut caches = Vec::with_capacity(cfg.num_layers);
        for layer in &layers {
            match layer.seq {
                SeqMixer::Mamba(_) => {
                    caches.push(LayerCache {
                        k_cache: Vec::new(),
                        v_cache: Vec::new(),
                        conv_state: vec![0.0; cfg.ssm_d_inner * cfg.ssm_d_conv],
                        ssm_state: vec![0.0; cfg.ssm_d_inner * cfg.ssm_d_state],
                    });
                }
                SeqMixer::Attention(_) => {
                    let kv_len = eff_max_seq * cfg.num_kv_heads * cfg.head_dim;
                    caches.push(LayerCache {
                        k_cache: vec![0.0f32; kv_len],
                        v_cache: vec![0.0f32; kv_len],
                        conv_state: Vec::new(),
                        ssm_state: Vec::new(),
                    });
                }
            }
        }

        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let vocab_size = lm_head.rows;
        let max_experts = cfg.num_experts.max(1);

        let scratch = Scratch {
            x: vec![0.0; hidden_size],
            pe: vec![0.0; hidden_size],
            h: vec![0.0; hidden_size],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_out: vec![0.0; q_dim],
            scores: vec![0.0; eff_max_seq],
            proj: vec![0.0; hidden_size],
            ffn_g: vec![0.0; max_ffn_dim],
            ffn_u: vec![0.0; max_ffn_dim],
            ffn_out: vec![0.0; hidden_size],
            moe_out: vec![0.0; hidden_size],
            router_logits: vec![0.0; max_experts],
            router_probs: vec![0.0; max_experts],
            m_xz: vec![0.0; cfg.ssm_d_inner * 2],
            m_u: vec![0.0; cfg.ssm_d_inner],
            m_dbl: vec![0.0; cfg.ssm_dt_rank + 2 * cfg.ssm_d_state],
            m_dt: vec![0.0; cfg.ssm_d_inner],
            m_y: vec![0.0; cfg.ssm_d_inner],
            sample_buf: vec![0.0; vocab_size],
            matvec: MatVecScratch::new(max_cols),
        };

        Ok(LycheeRuntime {
            data,
            metadata_json,
            tokenizer_json,
            cfg,
            token_embd,
            pos_embd,
            output_norm_w,
            output_norm_b,
            lm_head,
            layers,
            rope_cos,
            rope_sin,
            caches,
            scratch,
            max_seq_len: eff_max_seq,
            pos: 0,
            logits: vec![0.0; vocab_size],
            history: Vec::new(),
            rng_state: 0x9E37_79B9_7F4A_7C15,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.history.clear();
        for c in &mut self.caches {
            c.k_cache.fill(0.0);
            c.v_cache.fill(0.0);
            c.conv_state.fill(0.0);
            c.ssm_state.fill(0.0);
        }
    }

    /// Rewind KV cache position to `new_pos` (for prefix cache truncation without full reset).
    pub fn truncate_pos(&mut self, new_pos: usize) {
        if new_pos < self.pos {
            self.pos = new_pos;
            self.history.truncate(new_pos);
        }
    }

    #[inline]
    fn embed_row(data: &[u8], tref: TensorRef, idx: usize, out: &mut [f32]) {
        let clamped = idx.min(tref.rows.saturating_sub(1));
        let rb = tref.dtype.row_bytes(tref.cols);
        let start = tref.offset + clamped * rb;
        dequant_row(&data[start..start + rb], tref.cols, tref.dtype, out);
    }

    #[inline]
    fn linear_into(
        data: &[u8],
        tref: TensorRef,
        bias: Option<&[f32]>,
        x: &[f32],
        out: &mut [f32],
        mv: &mut MatVecScratch,
    ) {
        let raw = &data[tref.offset..tref.offset + tref.size];
        let out_slice = &mut out[..tref.rows];
        dequant_matvec(raw, tref.rows, tref.cols, tref.dtype, x, out_slice, mv);
        if let Some(b) = bias {
            let n = tref.rows.min(b.len());
            for i in 0..n {
                out_slice[i] += b[i];
            }
        }
    }

    #[inline]
    fn apply_norm_into(
        x: &[f32],
        w: &[f32],
        b: Option<&[f32]>,
        norm_type: u8,
        eps: f32,
        out: &mut [f32],
    ) {
        let n = x.len();
        if norm_type == 2 {
            // LayerNorm
            let mean: f32 = x.iter().sum::<f32>() / (n as f32);
            let var: f32 = x.iter().map(|&v| { let d = v - mean; d * d }).sum::<f32>() / (n as f32);
            let inv = 1.0 / (var + eps).sqrt();
            if let Some(bv) = b {
                for i in 0..n {
                    out[i] = (x[i] - mean) * inv * w[i] + bv[i];
                }
            } else {
                for i in 0..n {
                    out[i] = (x[i] - mean) * inv * w[i];
                }
            }
        } else {
            let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
            let inv = 1.0 / (ss + eps).sqrt();
            if norm_type == 1 {
                for i in 0..n {
                    out[i] = x[i] * inv * (1.0 + w[i]);
                }
            } else {
                for i in 0..n {
                    out[i] = x[i] * inv * w[i];
                }
            }
        }
    }

    pub fn forward_token(&mut self, token_id: u32) -> Result<(), String> {
        self.forward_token_opts(token_id, true)
    }

    pub fn forward_tokens(&mut self, token_ids: &[u32]) -> Result<(), String> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let last = token_ids.len() - 1;
        for (idx, &tid) in token_ids.iter().enumerate() {
            self.forward_token_opts(tid, idx == last)?;
        }
        Ok(())
    }

    pub fn forward_token_opts(&mut self, token_id: u32, compute_logits: bool) -> Result<(), String> {
        let pos = self.pos;
        if pos >= self.max_seq_len {
            return Err(format!("Exceeded max_seq_len={}", self.max_seq_len));
        }
        self.history.push(token_id);

        let hidden = self.cfg.hidden_size;
        let norm_type = self.cfg.norm_type;
        let norm_eps = self.cfg.norm_eps;
        let hidden_act = self.cfg.hidden_act;

        // 1. Embedding lookup
        Self::embed_row(&self.data, self.token_embd, token_id as usize, &mut self.scratch.x);
        if (self.cfg.embed_scale - 1.0).abs() > 1e-6 {
            let s = self.cfg.embed_scale;
            for v in &mut self.scratch.x {
                *v *= s;
            }
        }
        if let Some(pe_ref) = self.pos_embd {
            if self.cfg.use_pos_embd {
                Self::embed_row(&self.data, pe_ref, pos, &mut self.scratch.pe);
                for i in 0..hidden {
                    self.scratch.x[i] += self.scratch.pe[i];
                }
            }
        }

        // 2. Layers
        let n_heads = self.cfg.num_heads;
        let n_kv = self.cfg.num_kv_heads;
        let head_dim = self.cfg.head_dim;
        let rope_dim = self.cfg.rope_dim;
        let half_rope = rope_dim / 2;
        let rope_style = self.cfg.rope_style;
        let sliding_window = self.cfg.sliding_window;
        let attn_softcap = self.cfg.attn_logit_softcap;
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
        let group_size = (n_heads / n_kv.max(1)).max(1);
        let top_k = self.cfg.num_experts_per_tok.max(1);
        let norm_topk = self.cfg.norm_topk_prob;
        let router_sigmoid = self.cfg.router_sigmoid;
        let d_inner = self.cfg.ssm_d_inner;
        let d_conv = self.cfg.ssm_d_conv;
        let d_state = self.cfg.ssm_d_state;
        let dt_rank = self.cfg.ssm_dt_rank;

        let rope_cos_slice = if rope_style != 0 && half_rope > 0 {
            &self.rope_cos[pos * half_rope..(pos + 1) * half_rope]
        } else {
            &[]
        };
        let rope_sin_slice = if rope_style != 0 && half_rope > 0 {
            &self.rope_sin[pos * half_rope..(pos + 1) * half_rope]
        } else {
            &[]
        };

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // --- Sequence Mixer ---
            match &layer.seq {
                SeqMixer::Attention(ap) => {
                    Self::apply_norm_into(
                        &self.scratch.x,
                        &ap.norm_w,
                        ap.norm_b.as_deref(),
                        norm_type,
                        norm_eps,
                        &mut self.scratch.h,
                    );
                    Self::linear_into(&self.data, ap.q_w, ap.q_b.as_deref(), &self.scratch.h, &mut self.scratch.q, &mut self.scratch.matvec);
                    Self::linear_into(&self.data, ap.k_w, ap.k_b.as_deref(), &self.scratch.h, &mut self.scratch.k, &mut self.scratch.matvec);
                    Self::linear_into(&self.data, ap.v_w, ap.v_b.as_deref(), &self.scratch.h, &mut self.scratch.v, &mut self.scratch.matvec);

                    if let Some(ref qw) = ap.q_norm_w {
                        rmsnorm_per_head(&mut self.scratch.q, n_heads, head_dim, qw, norm_eps, norm_type == 1);
                    }
                    if let Some(ref kw) = ap.k_norm_w {
                        rmsnorm_per_head(&mut self.scratch.k, n_kv, head_dim, kw, norm_eps, norm_type == 1);
                    }

                    if rope_style != 0 && half_rope > 0 {
                        apply_rope_cached(&mut self.scratch.q, n_heads, head_dim, half_rope, rope_style, rope_cos_slice, rope_sin_slice);
                        apply_rope_cached(&mut self.scratch.k, n_kv, head_dim, half_rope, rope_style, rope_cos_slice, rope_sin_slice);
                    }

                    // Store K/V in SIMD-aligned KV cache
                    let kv_stride = n_kv * head_dim;
                    let cache = &mut self.caches[layer_idx];
                    let kv_off = pos * kv_stride;
                    cache.k_cache[kv_off..kv_off + kv_stride].copy_from_slice(&self.scratch.k);
                    cache.v_cache[kv_off..kv_off + kv_stride].copy_from_slice(&self.scratch.v);

                    // Grouped-Query Attention with SIMD128 KV cache
                    let start_t = if sliding_window > 0 && pos + 1 > sliding_window {
                        pos + 1 - sliding_window
                    } else {
                        0
                    };
                    let t_len = pos + 1 - start_t;
                    self.scratch.attn_out.fill(0.0);

                    for qh in 0..n_heads {
                        let kvh = qh / group_size;
                        let q_vec = &self.scratch.q[qh * head_dim..(qh + 1) * head_dim];
                        let mut max_s = f32::NEG_INFINITY;
                        for ti in 0..t_len {
                            let t = start_t + ti;
                            let k_off = t * kv_stride + kvh * head_dim;
                            let mut s = dot_f32_simd(q_vec, &cache.k_cache[k_off..k_off + head_dim]) * inv_sqrt_d;
                            if attn_softcap > 0.0 {
                                s = attn_softcap * (s / attn_softcap).tanh();
                            }
                            self.scratch.scores[ti] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for ti in 0..t_len {
                            let e = (self.scratch.scores[ti] - max_s).exp();
                            self.scratch.scores[ti] = e;
                            sum_e += e;
                        }
                        let inv_sum = 1.0 / sum_e;
                        let out_head = &mut self.scratch.attn_out[qh * head_dim..(qh + 1) * head_dim];
                        for ti in 0..t_len {
                            let prob = self.scratch.scores[ti] * inv_sum;
                            let t = start_t + ti;
                            let v_off = t * kv_stride + kvh * head_dim;
                            axpy_f32_simd(out_head, prob, &cache.v_cache[v_off..v_off + head_dim]);
                        }
                    }

                    Self::linear_into(&self.data, ap.o_w, ap.o_b.as_deref(), &self.scratch.attn_out, &mut self.scratch.proj, &mut self.scratch.matvec);
                    if let Some(ref pnw) = ap.post_norm_w {
                        Self::apply_norm_into(&self.scratch.proj, pnw, None, norm_type, norm_eps, &mut self.scratch.h);
                        for j in 0..hidden {
                            self.scratch.x[j] += self.scratch.h[j];
                        }
                    } else {
                        for j in 0..hidden {
                            self.scratch.x[j] += self.scratch.proj[j];
                        }
                    }
                }
                SeqMixer::Mamba(mp) => {
                    Self::apply_norm_into(&self.scratch.x, &mp.norm_w, mp.norm_b.as_deref(), norm_type, norm_eps, &mut self.scratch.h);
                    Self::linear_into(&self.data, mp.in_w, mp.in_b.as_deref(), &self.scratch.h, &mut self.scratch.m_xz, &mut self.scratch.matvec);

                    let cache = &mut self.caches[layer_idx];
                    for ch in 0..d_inner {
                        let row_off = ch * d_conv;
                        for k in 0..(d_conv - 1) {
                            cache.conv_state[row_off + k] = cache.conv_state[row_off + k + 1];
                        }
                        cache.conv_state[row_off + d_conv - 1] = self.scratch.m_xz[ch];
                        let mut acc = mp.conv_b.as_ref().map(|b| b[ch]).unwrap_or(0.0);
                        for k in 0..d_conv {
                            acc += cache.conv_state[row_off + k] * mp.conv_w[row_off + k];
                        }
                        self.scratch.m_u[ch] = silu(acc);
                    }

                    Self::linear_into(&self.data, mp.x_w, None, &self.scratch.m_u, &mut self.scratch.m_dbl, &mut self.scratch.matvec);
                    Self::linear_into(
                        &self.data,
                        mp.dt_w,
                        mp.dt_b.as_deref(),
                        &self.scratch.m_dbl[0..dt_rank],
                        &mut self.scratch.m_dt,
                        &mut self.scratch.matvec,
                    );
                    let b_vec = &self.scratch.m_dbl[dt_rank..dt_rank + d_state];
                    let c_vec = &self.scratch.m_dbl[dt_rank + d_state..dt_rank + 2 * d_state];

                    for ch in 0..d_inner {
                        let off = ch * d_state;
                        let dt_ch = softplus(self.scratch.m_dt[ch]);
                        let u_ch = self.scratch.m_u[ch];
                        let mut acc = mp.d_skip[ch] * u_ch;
                        for s in 0..d_state {
                            let da = (dt_ch * mp.a_neg_exp[off + s]).exp();
                            let db_u = dt_ch * u_ch * b_vec[s];
                            let new_h = da * cache.ssm_state[off + s] + db_u;
                            cache.ssm_state[off + s] = new_h;
                            acc += new_h * c_vec[s];
                        }
                        self.scratch.m_y[ch] = acc * silu(self.scratch.m_xz[d_inner + ch]);
                    }

                    Self::linear_into(&self.data, mp.out_w, mp.out_b.as_deref(), &self.scratch.m_y, &mut self.scratch.proj, &mut self.scratch.matvec);
                    for j in 0..hidden {
                        self.scratch.x[j] += self.scratch.proj[j];
                    }
                }
            }

            // --- Channel Mixer ---
            match &layer.chan {
                ChannelMixer::None => {}
                ChannelMixer::Dense { norm_w, norm_b, ffn, post_norm_w } => {
                    Self::apply_norm_into(&self.scratch.x, norm_w, norm_b.as_deref(), norm_type, norm_eps, &mut self.scratch.h);
                    Self::run_ffn(&self.data, ffn, hidden_act, &self.scratch.h, &mut self.scratch.ffn_g, &mut self.scratch.ffn_u, &mut self.scratch.ffn_out, &mut self.scratch.matvec);
                    if let Some(ref pnw) = post_norm_w {
                        Self::apply_norm_into(&self.scratch.ffn_out, pnw, None, norm_type, norm_eps, &mut self.scratch.proj);
                        for j in 0..hidden {
                            self.scratch.x[j] += self.scratch.proj[j];
                        }
                    } else {
                        for j in 0..hidden {
                            self.scratch.x[j] += self.scratch.ffn_out[j];
                        }
                    }
                }
                ChannelMixer::Moe { norm_w, norm_b, moe, post_norm_w } => {
                    Self::apply_norm_into(&self.scratch.x, norm_w, norm_b.as_deref(), norm_type, norm_eps, &mut self.scratch.h);
                    let n_exp = moe.router_w.rows;
                    if self.scratch.router_logits.len() < n_exp {
                        self.scratch.router_logits.resize(n_exp, 0.0);
                        self.scratch.router_probs.resize(n_exp, 0.0);
                    }
                    Self::linear_into(&self.data, moe.router_w, moe.router_b.as_deref(), &self.scratch.h, &mut self.scratch.router_logits, &mut self.scratch.matvec);
                    let rlogits = &self.scratch.router_logits[..n_exp];
                    let rprobs = &mut self.scratch.router_probs[..n_exp];
                    if router_sigmoid {
                        for i in 0..n_exp {
                            rprobs[i] = sigmoid(rlogits[i]);
                        }
                    } else {
                        softmax_into(rlogits, rprobs);
                    }

                    // Select top-k experts deterministically
                    let k = top_k.min(n_exp);
                    let mut chosen_idx = [0usize; 16];
                    let mut chosen_w = [0.0f32; 16];
                    let k_eff = k.min(16);
                    let mut used = [false; 256];
                    for slot in 0..k_eff {
                        let mut best_i = 0usize;
                        let mut best_p = f32::NEG_INFINITY;
                        for idx in 0..n_exp {
                            if idx < 256 && used[idx] {
                                continue;
                            }
                            let p = rprobs[idx];
                            if p > best_p {
                                best_p = p;
                                best_i = idx;
                            }
                        }
                        if best_i < 256 {
                            used[best_i] = true;
                        }
                        chosen_idx[slot] = best_i;
                        chosen_w[slot] = best_p;
                    }
                    if norm_topk {
                        let sum: f32 = chosen_w[..k_eff].iter().sum();
                        if sum > 0.0 {
                            let inv = 1.0 / sum;
                            for slot in 0..k_eff {
                                chosen_w[slot] *= inv;
                            }
                        }
                    }

                    self.scratch.moe_out.fill(0.0);
                    for slot in 0..k_eff {
                        let e_idx = chosen_idx[slot];
                        let w = chosen_w[slot];
                        Self::run_ffn(
                            &self.data,
                            &moe.experts[e_idx],
                            hidden_act,
                            &self.scratch.h,
                            &mut self.scratch.ffn_g,
                            &mut self.scratch.ffn_u,
                            &mut self.scratch.ffn_out,
                            &mut self.scratch.matvec,
                        );
                        for j in 0..hidden {
                            self.scratch.moe_out[j] += w * self.scratch.ffn_out[j];
                        }
                    }

                    if let Some(ref sh) = moe.shared {
                        Self::run_ffn(
                            &self.data,
                            sh,
                            hidden_act,
                            &self.scratch.h,
                            &mut self.scratch.ffn_g,
                            &mut self.scratch.ffn_u,
                            &mut self.scratch.ffn_out,
                            &mut self.scratch.matvec,
                        );
                        let mut sh_scale = 1.0f32;
                        if let Some(sg_w) = moe.shared_gate_w {
                            let mut gv = [0.0f32; 1];
                            Self::linear_into(&self.data, sg_w, None, &self.scratch.h, &mut gv, &mut self.scratch.matvec);
                            sh_scale = sigmoid(gv[0]);
                        }
                        for j in 0..hidden {
                            self.scratch.moe_out[j] += sh_scale * self.scratch.ffn_out[j];
                        }
                    }

                    if let Some(ref pnw) = post_norm_w {
                        Self::apply_norm_into(&self.scratch.moe_out, pnw, None, norm_type, norm_eps, &mut self.scratch.proj);
                        for j in 0..hidden {
                            self.scratch.x[j] += self.scratch.proj[j];
                        }
                    } else {
                        for j in 0..hidden {
                            self.scratch.x[j] += self.scratch.moe_out[j];
                        }
                    }
                }
            }
        }

        self.pos += 1;

        if !compute_logits {
            return Ok(());
        }

        // 3. Final norm + LM head
        Self::apply_norm_into(
            &self.scratch.x,
            &self.output_norm_w,
            self.output_norm_b.as_deref(),
            norm_type,
            norm_eps,
            &mut self.scratch.h,
        );
        Self::linear_into(
            &self.data,
            self.lm_head,
            None,
            &self.scratch.h,
            &mut self.logits,
            &mut self.scratch.matvec,
        );
        if self.cfg.final_logit_softcap > 0.0 {
            let cap = self.cfg.final_logit_softcap;
            let inv = 1.0 / cap;
            for v in &mut self.logits {
                *v = cap * (*v * inv).tanh();
            }
        }
        Ok(())
    }

    #[inline]
    fn run_ffn(
        data: &[u8],
        ffn: &FfnPlan,
        act: u8,
        h: &[f32],
        g_buf: &mut [f32],
        u_buf: &mut [f32],
        out: &mut [f32],
        mv: &mut MatVecScratch,
    ) {
        let inter = ffn.up_w.rows;
        if let Some(gw) = ffn.gate_w {
            Self::linear_into(data, gw, ffn.gate_b.as_deref(), h, g_buf, mv);
            Self::linear_into(data, ffn.up_w, ffn.up_b.as_deref(), h, u_buf, mv);
            for i in 0..inter {
                g_buf[i] = apply_act(g_buf[i], act) * u_buf[i];
            }
            Self::linear_into(data, ffn.down_w, ffn.down_b.as_deref(), &g_buf[..inter], out, mv);
        } else {
            Self::linear_into(data, ffn.up_w, ffn.up_b.as_deref(), h, u_buf, mv);
            for i in 0..inter {
                u_buf[i] = apply_act(u_buf[i], act);
            }
            Self::linear_into(data, ffn.down_w, ffn.down_b.as_deref(), &u_buf[..inter], out, mv);
        }
    }

    pub fn sample_next(
        &mut self,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        repeat_penalty: f32,
        seed: u64,
    ) -> u32 {
        if seed != 0 {
            self.rng_state = seed;
        }
        let n = self.logits.len();
        self.scratch.sample_buf[..n].copy_from_slice(&self.logits);
        let vec = &mut self.scratch.sample_buf[..n];

        if (repeat_penalty - 1.0).abs() > 1e-6 && !self.history.is_empty() {
            let start = self.history.len().saturating_sub(64);
            let mut seen = [u32::MAX; 64];
            let mut n_seen = 0usize;
            for &tid in &self.history[start..] {
                if (tid as usize) < n && !seen[..n_seen].contains(&tid) {
                    if n_seen < 64 {
                        seen[n_seen] = tid;
                        n_seen += 1;
                    }
                    let v = &mut vec[tid as usize];
                    if *v > 0.0 {
                        *v /= repeat_penalty;
                    } else {
                        *v *= repeat_penalty;
                    }
                }
            }
        }

        if temperature <= 0.0 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in vec.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as u32;
        }

        let inv_t = 1.0 / temperature;
        let mut candidates: Vec<(usize, f32)> = vec.iter().enumerate().map(|(i, &v)| (i, v * inv_t)).collect();

        // O(V) partial selection instead of O(V log V) full sort!
        let k = if top_k > 0 && (top_k as usize) < candidates.len() {
            let k = top_k as usize;
            candidates.select_nth_unstable_by(k, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            candidates.truncate(k);
            k
        } else {
            candidates.len()
        };
        candidates[..k].sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let max_l = candidates[0].1;
        let mut sum = 0.0f32;
        for c in &mut candidates {
            c.1 = (c.1 - max_l).exp();
            sum += c.1;
        }
        let inv_sum = 1.0 / sum;
        for c in &mut candidates {
            c.1 *= inv_sum;
        }

        if top_p > 0.0 && top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for c in &candidates {
                cum += c.1;
                keep += 1;
                if cum >= top_p {
                    break;
                }
            }
            candidates.truncate(keep.max(1));
            let re_sum: f32 = candidates.iter().map(|c| c.1).sum();
            let inv_re = 1.0 / re_sum;
            for c in &mut candidates {
                c.1 *= inv_re;
            }
        }

        let r = self.next_rand_f32();
        let mut acc = 0.0f32;
        for &(idx, p) in &candidates {
            acc += p;
            if r <= acc {
                return idx as u32;
            }
        }
        candidates.last().map(|c| c.0 as u32).unwrap_or(0)
    }

    fn next_rand_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let u = (x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 40;
        (u as f32) / ((1u32 << 24) as f32)
    }
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-60.0, 60.0);
    1.0 / (1.0 + (-xc).exp())
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.clamp(-60.0, 20.0).exp().ln_1p()
    }
}

#[inline(always)]
fn gelu_tanh(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
}

#[inline(always)]
fn apply_act(x: f32, act: u8) -> f32 {
    match act {
        0 => silu(x),
        1 => gelu_tanh(x),
        2 => x.max(0.0),
        _ => silu(x),
    }
}

fn softmax_into(src: &[f32], dst: &mut [f32]) {
    let max_v = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for i in 0..src.len() {
        let e = (src[i] - max_v).exp();
        dst[i] = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for v in dst.iter_mut() {
        *v *= inv;
    }
}

fn rmsnorm_per_head(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    w: &[f32],
    eps: f32,
    plus1: bool,
) {
    for h in 0..n_heads {
        let slice = &mut vec[h * head_dim..(h + 1) * head_dim];
        let ss: f32 = slice.iter().map(|&v| v * v).sum::<f32>() / (head_dim as f32);
        let inv = 1.0 / (ss + eps).sqrt();
        if plus1 {
            for d in 0..head_dim {
                slice[d] = slice[d] * inv * (1.0 + w[d]);
            }
        } else {
            for d in 0..head_dim {
                slice[d] = slice[d] * inv * w[d];
            }
        }
    }
}

#[inline]
fn apply_rope_cached(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    half: usize,
    rope_style: u8,
    cos: &[f32],
    sin: &[f32],
) {
    if rope_style == 1 {
        // NeoX (split-half)
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in 0..half {
                let c = cos[i];
                let s = sin[i];
                let x1 = vec[base + i];
                let x2 = vec[base + i + half];
                vec[base + i] = x1 * c - x2 * s;
                vec[base + i + half] = x1 * s + x2 * c;
            }
        }
    } else {
        // Normal (interleaved)
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in 0..half {
                let c = cos[i];
                let s = sin[i];
                let x1 = vec[base + 2 * i];
                let x2 = vec[base + 2 * i + 1];
                vec[base + 2 * i] = x1 * c - x2 * s;
                vec[base + 2 * i + 1] = x1 * s + x2 * c;
            }
        }
    }
}

use ndarray::{Array2, ArrayView1, ArrayView2, Axis, concatenate, s};

use crate::config::{TextConfig, VisionConfig};
use crate::vision::VisionLayer;
use crate::weights::{Attn, Block, KVCache};

pub fn rms_norm(x: ArrayView2<f32>, w: ArrayView1<f32>, eps: f32) -> Array2<f32> {
    let mut out = Array2::zeros(x.dim()); // x.dim(): [token수, 가중치 수]

    for (i, row) in x.axis_iter(Axis(0)).enumerate() {
        let n = row.len() as f32;

        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / n;

        let rms = (mean_sq + eps).sqrt();

        for ((o, &xi), &wi) in out.row_mut(i).iter_mut().zip(row.iter()).zip(w.iter()) {
            *o = (xi / rms) * wi
        }
    }

    out
}

pub fn rope_tables(
    seq_len: usize,
    head_dim: usize,
    base: f32,
    partial_factor: f32,
) -> (Array2<f32>, Array2<f32>) {
    let half = head_dim / 2;
    let rope_angles = (partial_factor * head_dim as f32 / 2.0) as usize;

    let mut cos_table = Array2::zeros((seq_len, half));
    let mut sin_table = Array2::zeros((seq_len, half));

    for pos in 0..seq_len {
        for i in 0..half {
            let theta = if i < rope_angles {
                base.powf(-2.0 * i as f32 / head_dim as f32)
            } else {
                0.0
            };

            let angle = pos as f32 * theta;
            let (s, c) = angle.sin_cos();

            cos_table[[pos, i]] = c;
            sin_table[[pos, i]] = s;
        }
    }
    (cos_table, sin_table)
}

pub fn apply_rope(q: &mut Array2<f32>, cos_table: &Array2<f32>, sin_table: &Array2<f32>) {
    let half = q.dim().1 / 2;

    for pos in 0..q.dim().0 {
        for i in 0..half {
            let x = q[[pos, i]];
            let y = q[[pos, i + half]];

            let cos = cos_table[[pos, i]];
            let sin = sin_table[[pos, i]];

            q[[pos, i]] = x * cos - y * sin;
            q[[pos, i + half]] = x * sin + y * cos;
        }
    }
}

pub fn rope_tables_2d(
    positions: &[(usize, usize)],
    head_dim: usize,
    base: f32,
) -> (Array2<f32>, Array2<f32>) {
    let half = head_dim / 2;
    let n_freq = half / 2;

    let inv_freq: Vec<f32> = (0..n_freq)
        .map(|i| 1.0 / base.powf((2 * i) as f32 / half as f32))
        .collect();

    let n = positions.len();
    let mut cos = Array2::<f32>::zeros((n, head_dim));
    let mut sin = Array2::<f32>::zeros((n, head_dim));

    for (p, &(x, y)) in positions.iter().enumerate() {
        for (axis, pos) in [(0, x), (1, y)] {
            let off = axis * half;
            for i in 0..n_freq {
                let angle = pos as f32 * inv_freq[i];
                let (s, c) = angle.sin_cos();

                cos[[p, off + i]] = c;
                cos[[p, off + i + n_freq]] = c;
                sin[[p, off + i]] = s;
                sin[[p, off + i + n_freq]] = s;
            }
        }
    }

    (cos, sin)
}

pub fn apply_rope_2d(
    x: &mut Array2<f32>,
    cos: &Array2<f32>,
    sin: &Array2<f32>,
    num_heads: usize,
    head_dim: usize,
) {
    let half = head_dim / 2;
    let quarter = half / 2;

    for p in 0..x.nrows() {
        for h in 0..num_heads {
            for axis in 0..2 {
                let xb = h * head_dim + axis * half;
                let tb = axis * half;
                for j in 0..quarter {
                    let a = x[[p, xb + j]];
                    let b = x[[p, xb + j + quarter]];
                    let c = cos[[p, tb + j]];
                    let s = sin[[p, tb + j]];
                    x[[p, xb + j]] = a * c - b * s;
                    x[[p, xb + j + quarter]] = b * c + a * s;
                }
            }
        }
    }
}

pub fn mlp(
    x: ArrayView2<f32>,
    gate_proj: ArrayView2<f32>,
    up_proj: ArrayView2<f32>,
    down_proj: ArrayView2<f32>,
) -> Array2<f32> {
    let gate = x.dot(&gate_proj.t());
    let up = x.dot(&up_proj.t());

    let mut hidden = gate.mapv(gelu);
    hidden = hidden * up;

    hidden.dot(&down_proj.t())
}

pub fn vision_mlp(x: ArrayView2<f32>, l: &VisionLayer) -> Array2<f32> {
    let gate = l.gate.forward(x);
    let gate = gate.mapv(gelu);
    let up = l.up.forward(x);
    let mid = &gate * &up;
    l.down.forward(mid.view())
}

fn gelu(x: f32) -> f32 {
    let c = (2.0 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x.powi(3))).tanh())
}

fn attention(
    x: ArrayView2<f32>,
    kv: (&Array2<f32>, &Array2<f32>),
    shared: bool,
    attn: &Attn,
    cos_table: &Array2<f32>,
    sin_table: &Array2<f32>,
    cfg: &TextConfig,
    is_sliding: bool,
) -> (Array2<f32>, Array2<f32>, Array2<f32>) {
    let head_dim = if is_sliding {
        cfg.head_dim
    } else {
        cfg.global_head_dim
    };

    // KV Share 이전 Layer에서 전달받은 kv가 있다면 복사하여 사용, 없다면 새로 생성한다.
    let (k, v) = if shared {
        (kv.0.clone(), kv.1.clone())
    } else {
        let mut k = x.dot(&attn.attn_k.t());
        k = rms_norm(k.view(), attn.k_norm.view(), cfg.rms_norm_eps);
        apply_rope(&mut k, cos_table, sin_table);
        let v = x.dot(&attn.attn_v.t());

        // gemma4에서는 v를 정규화 할 때 별도의 가중치가 없는것을 확인함
        let v = rms_norm_v(v.view(), cfg.rms_norm_eps);

        (
            concatenate(Axis(0), &[kv.0.view(), k.view()]).unwrap(),
            concatenate(Axis(0), &[kv.1.view(), v.view()]).unwrap(),
        )
    };
    let offset = k.nrows() - x.nrows();

    let q = x.dot(&attn.attn_q.t());

    let mut head_out: Vec<Array2<f32>> = Vec::new();

    for head_idx in 0..cfg.num_attention_heads {
        let q_head = q
            .slice(s![.., head_idx * head_dim..head_idx * head_dim + head_dim])
            .to_owned();
        let mut q_head_norm = rms_norm(q_head.view(), attn.q_norm.view(), cfg.rms_norm_eps);
        apply_rope(&mut q_head_norm, cos_table, sin_table);

        // score [T, T]
        let mut score = q_head_norm.dot(&k.t());

        masking(&mut score, is_sliding, cfg.sliding_window, offset);
        softmax(&mut score);

        let head_out_v = score.dot(&v);
        head_out.push(head_out_v);
    }

    let head_out: Vec<_> = head_out.iter().map(|a| a.view()).collect();
    let concat = concatenate(Axis(1), &head_out).unwrap();

    let out = concat.dot(&attn.attn_o.t());

    (out, k, v)
}

fn vision_attention(
    x: ArrayView2<f32>,
    l: &VisionLayer,
    cos: &Array2<f32>,
    sin: &Array2<f32>,
    cfg: &VisionConfig,
) -> Array2<f32> {
    let n = x.nrows();
    let heads = cfg.num_attention_heads;
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;

    let q = l.q.forward(x);
    let k = l.k.forward(x);
    let v = l.v.forward(x);

    let q = q.into_shape_with_order((n * heads, hd)).unwrap();
    let q = rms_norm(q.view(), l.q_norm.view(), eps);
    let mut q = q.into_shape_with_order((n, heads * hd)).unwrap();

    let k = k.into_shape_with_order((n * heads, hd)).unwrap();
    let k = rms_norm(k.view(), l.k_norm.view(), eps);
    let mut k = k.into_shape_with_order((n, heads * hd)).unwrap();

    let v = v.into_shape_with_order((n * heads, hd)).unwrap();
    let v = rms_norm_v(v.view(), eps);
    let v = v.into_shape_with_order((n, heads * hd)).unwrap();

    apply_rope_2d(&mut q, cos, sin, heads, hd);
    apply_rope_2d(&mut k, cos, sin, heads, hd);

    let mut out = Array2::<f32>::zeros((n, heads * hd));

    for h in 0..heads {
        let cols = s![.., h * hd..(h + 1) * hd];
        let qh = q.slice(cols);
        let kh = k.slice(cols);
        let vh = v.slice(cols);

        let mut scores = qh.dot(&kh.t());
        softmax(&mut scores);
        out.slice_mut(cols).assign(&scores.dot(&vh));
    }

    l.o.forward(out.view())
}

fn masking(score: &mut Array2<f32>, is_sliding: bool, sliding_window: usize, offset: usize) {
    let (nq, nk) = score.dim();

    for i in 0..nq {
        let qi = offset + i;
        for j in 0..nk {
            if j > qi {
                score[[i, j]] = f32::NEG_INFINITY;
            } else if is_sliding && qi - j > sliding_window {
                score[[i, j]] = f32::NEG_INFINITY;
            }
        }
    }
}

fn softmax(x: &mut Array2<f32>) {
    for mut row in x.axis_iter_mut(Axis(0)) {
        let max_value = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

        let mut sum = 0.0;

        for i in row.iter_mut() {
            *i = (*i - max_value).exp();
            sum += *i;
        }

        for i in row.iter_mut() {
            *i /= sum;
        }
    }
}

// 반복되는 Layer 내부 연산 구현
#[allow(dead_code)]
pub fn decoder_block(
    x: ArrayView2<f32>,
    kv: (&Array2<f32>, &Array2<f32>),
    shared: bool,
    block: &Block,
    per_layer_input: ArrayView2<f32>,
    cos_table: &Array2<f32>,
    sin_table: &Array2<f32>,
    cfg: &TextConfig,
    is_sliding: bool,
) -> (Array2<f32>, Array2<f32>, Array2<f32>) {
    // Attention
    let residual = x.to_owned();
    let h = rms_norm(x, block.norm.input_norm.view(), cfg.rms_norm_eps);
    let (h, k, v) = attention(
        h.view(),
        kv,
        shared,
        &block.attn,
        cos_table,
        sin_table,
        cfg,
        is_sliding,
    );

    let h = rms_norm(h.view(), block.norm.post_attn_norm.view(), cfg.rms_norm_eps);
    let h = residual + h;

    // MLP
    let residual = h.clone();
    let h = rms_norm(h.view(), block.norm.pre_ffn_norm.view(), cfg.rms_norm_eps);
    let h = mlp(
        h.view(),
        block.mlp.gate_proj.view(),
        block.mlp.up_proj.view(),
        block.mlp.down_proj.view(),
    );
    let h = rms_norm(h.view(), block.norm.post_ffn_norm.view(), cfg.rms_norm_eps);
    let h = residual + h;

    // Per Layer Embedding
    let residual = h.clone();
    let mut h = h.dot(&block.ple.input_gate.t());
    h = h.mapv(gelu);
    h = h * per_layer_input;
    h = h.dot(&block.ple.projection.t());
    h = rms_norm(h.view(), block.ple.post_norm.view(), cfg.rms_norm_eps);
    h = residual + h;

    (h * block.ple.scalar, k, v)
}

pub fn vision_block(
    x: ArrayView2<f32>,
    l: &VisionLayer,
    cos: &Array2<f32>,
    sin: &Array2<f32>,
    cfg: &VisionConfig,
) -> Array2<f32> {
    let eps = cfg.rms_norm_eps;

    let residual = x.to_owned();
    let mut h = rms_norm(x, l.norm.input_norm.view(), eps);
    h = vision_attention(h.view(), l, cos, sin, cfg);
    h = rms_norm(h.view(), l.norm.post_attn_norm.view(), eps);
    h = residual + h;

    let residual = h.clone();
    h = rms_norm(h.view(), l.norm.pre_ffn_norm.view(), eps);
    h = vision_mlp(h.view(), l);
    h = rms_norm(h.view(), l.norm.post_ffn_norm.view(), eps);
    residual + h
}

pub fn argmax(x: ArrayView1<f32>) -> usize {
    let mut best_idx = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

pub fn rms_norm_v(x: ArrayView2<f32>, eps: f32) -> Array2<f32> {
    let mut out = Array2::zeros(x.dim());

    for (i, row) in x.axis_iter(Axis(0)).enumerate() {
        let n = row.len() as f32;
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / n;
        let rms = (mean_sq + eps).sqrt();

        for (o, &xi) in out.row_mut(i).iter_mut().zip(row.iter()) {
            *o = xi / rms;
        }
    }
    out
}

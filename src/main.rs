mod config;
mod loader;
mod operation;
mod vision;
mod weights;

use std::iter::zip;

use config::{Config, ProcessorConfig};
use ndarray::{Array2, Array3, ArrayView, Axis, Dimension, s};
use ndarray_npy::read_npy;
use operation::{rope_tables_2d, vision_block};
use tokenizers::Tokenizer;
use vision::preprocess;
use weights::Weights;

fn main() {
    let cfg = Config::load_config("gemma-4-e2b/config.json");

    let mut prc_cfg = ProcessorConfig::load_processor_config("gemma-4-e2b/processor_config.json");
    prc_cfg.image_processor.max_soft_tokens = 70;

    let w = Weights::weights_load("gemma-4-e2b/model.safetensors", &cfg);
    let tokenizer = Tokenizer::from_file("gemma-4-e2b/tokenizer.json").unwrap();

    println!(
        "{}",
        w.generate_with_image(
            "test_480x288.png",
            "This image shows", // prompt
            &tokenizer,
            &cfg,
            &prc_cfg,
            30 // max token
        )
    );
}

// 두 Array 요소별 차를 절댓값으로 변환해 가장 큰 값을 반환한다. 두 Array가 일치하는지 비교
fn max_diff<D: Dimension>(arr1: ArrayView<f32, D>, arr2: ArrayView<f32, D>) -> f32 {
    assert_eq!(arr1.shape(), arr2.shape(), "shape does not match");

    let mut max = 0.0;
    for (a1, a2) in zip(arr1, arr2) {
        if a1.is_nan() || a2.is_nan() {
            panic!("NaN found");
        }
        let a = (a1 - a2).abs();
        if a > max {
            max = a;
        }
    }

    max
}

fn verify_vision_input(w: &Weights, prc_cfg: &ProcessorConfig) {
    // Rust 전처리
    let input = preprocess("test_480x288.png", prc_cfg);
    let n = input.pixels.nrows(); // 540

    // 1. 전처리 픽셀: [1, 630, 768] → 배치 축 제거 → 앞 540행
    let pv: Array2<f32> = read_npy::<_, Array3<f32>>("ref/pixel_values.npy")
        .unwrap()
        .remove_axis(Axis(0));
    println!(
        "pixels      : {:e}",
        max_diff(input.pixels.view(), pv.slice(s![..n, ..]))
    );

    // 2. 좌표: [1, 630, 2] (i64) → 배치 축 제거 → 앞 540행과 하나씩 비교
    let pos: Array2<i64> = read_npy::<_, Array3<i64>>("ref/image_position_ids.npy")
        .unwrap()
        .remove_axis(Axis(0));
    let mismatch = input
        .positions
        .iter()
        .enumerate()
        .filter(|&(i, &(x, y))| pos[[i, 0]] != x as i64 || pos[[i, 1]] != y as i64)
        .count();
    println!("positions   : {mismatch} mismatches / {n}");

    // 3. 패치 임베딩: [1, 630, 768] → 배치 축 제거 → 앞 540행
    let out = w.vision.patch_embed(&input);
    let pe: Array2<f32> = read_npy::<_, Array3<f32>>("ref/patch_embed.npy")
        .unwrap()
        .remove_axis(Axis(0));
    let pe = pe.slice(s![..n, ..]);
    println!("patch_embed : {:e}", max_diff(out.view(), pe));

    // 위치별: 왼쪽 위 / 가운데 / 오른쪽 아래
    for idx in [0, 285, n - 1] {
        println!(
            "  patch {idx:>3} {:?}: {:e}",
            input.positions[idx],
            max_diff(out.row(idx), pe.row(idx)),
        );
    }
}

fn verify_encoder(w: &Weights, cfg: &Config, prc_cfg: &ProcessorConfig) {
    let vcfg = &cfg.vision_config;
    let input = preprocess("test_480x288.png", prc_cfg);
    let n = input.pixels.nrows();
    let pe = w.vision.patch_embed(&input);

    // 층 0
    let (cos, sin) = rope_tables_2d(
        &input.positions,
        vcfg.head_dim,
        vcfg.rope_parameters.rope_theta,
    );
    let l0 = vision_block(pe.view(), &w.vision.layers[0], &cos, &sin, vcfg);
    let ref0: Array2<f32> = read_npy::<_, Array3<f32>>("ref/enc_layer0.npy")
        .unwrap()
        .remove_axis(Axis(0));
    report("enc_layer0", &l0, &ref0, n, &input.positions);

    // 16층
    let out = w.vision.encode(pe, &input.positions, vcfg);
    let ref16: Array2<f32> = read_npy::<_, Array3<f32>>("ref/enc_out.npy")
        .unwrap()
        .remove_axis(Axis(0));
    report("enc_out", &out, &ref16, n, &input.positions);
}

fn report(name: &str, out: &Array2<f32>, refa: &Array2<f32>, n: usize, pos: &[(usize, usize)]) {
    let r = refa.slice(s![..n, ..]);
    println!("{name}: {:e}", max_diff(out.view(), r));
    for idx in [0, 285, n - 1] {
        println!(
            "  patch {idx:>3} {:?}: {:e}",
            pos[idx],
            max_diff(out.row(idx), r.row(idx))
        );
    }
    let max_abs = r.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    println!(
        "  max |ref| = {:e}, relative = {:e}",
        max_abs,
        max_diff(out.view(), r) / max_abs
    );
}

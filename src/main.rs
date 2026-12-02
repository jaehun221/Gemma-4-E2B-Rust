mod config;
mod loader;
mod operation;
mod vision;
mod weights;

use config::{Config, ProcessorConfig};
use tokenizers::Tokenizer;
use weights::Weights;

fn main() {
    let cfg = Config::load_config("gemma-4-e2b/config.json");

    let mut prc_cfg = ProcessorConfig::load_processor_config("gemma-4-e2b/processor_config.json");
    prc_cfg.image_processor.max_soft_tokens = 70;

    let w = Weights::weights_load("gemma-4-e2b/model.safetensors", &cfg);
    let tokenizer = Tokenizer::from_file("gemma-4-e2b/tokenizer.json").unwrap();

    let out = w.generate(
        "The capital of France is",
        None,
        &tokenizer,
        &cfg,
        &prc_cfg,
        30,
    );
    println!("{out}");

    let out = w.generate(
        "This image shows",
        Some("test_480x288.png"),
        &tokenizer,
        &cfg,
        &prc_cfg,
        30,
    );
    println!("{out}");
}

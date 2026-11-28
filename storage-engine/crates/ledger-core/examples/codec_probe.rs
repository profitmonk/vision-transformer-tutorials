//! Measure how the codec pipeline options compress a file, and how a delta
//! against a base file would do (the planned `delta` transform, §5.4).
//!
//!   cargo run --release --example codec_probe -- <file> [base_file]

use ledger_core::frame::{encode_chunk, Stage, LARGE_FRAME_SIZE};
use std::time::Instant;

fn measure(label: &str, data: &[u8], stages: &[Stage]) {
    let t = Instant::now();
    // Encode in 4 MiB pieces, like large-profile chunks.
    let stored: usize = data
        .chunks(4 * 1024 * 1024)
        .map(|c| encode_chunk(c, stages, Some(LARGE_FRAME_SIZE)).unwrap().len())
        .sum();
    let secs = t.elapsed().as_secs_f64();
    println!(
        "  {label:<34} {:>8.1} MB  ratio {:>5.2}×  {:>6.0} MB/s",
        stored as f64 / 1e6,
        data.len() as f64 / stored as f64,
        data.len() as f64 / 1e6 / secs
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = std::fs::read(&args[0]).expect("read file");
    println!("{} ({:.1} MB)", args[0], data.len() as f64 / 1e6);
    measure("zstd(3)", &data, &[Stage::Zstd(3)]);
    measure("zstd(19)  [cold recompaction]", &data, &[Stage::Zstd(19)]);
    measure("byte_group(2) + zstd(3)", &data, &[Stage::ByteGroup(2), Stage::Zstd(3)]);
    if let Some(base) = args.get(1) {
        let base = std::fs::read(base).expect("read base");
        let n = data.len().min(base.len());
        let xor: Vec<u8> = data[..n].iter().zip(&base[..n]).map(|(a, b)| a ^ b).collect();
        println!("delta against {} (XOR, then pipeline):", args[1]);
        measure("xor + zstd(3)", &xor, &[Stage::Zstd(3)]);
        measure("xor + byte_group(2) + zstd(3)", &xor, &[Stage::ByteGroup(2), Stage::Zstd(3)]);
    }
}

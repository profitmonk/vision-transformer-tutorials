//! Throughput of verified vs unverified range reads (ARCHITECTURE.md §3.1).
//!
//!   cargo run --release --example range_bench -- <repo folder> <path>... [--reads N]
//!
//! For each file in the latest snapshot: N random 64 KiB reads, then the whole
//! file in sequential 1 MiB reads, unverified (`get_chunk_range`: frames
//! decoded, no hashing) and verified (`get_chunk_range_verified`: Bao
//! outboards). Both use a precomputed chunk map; the `read_file_range` column
//! adds the per-call commit, tree and manifest lookups. Also prints the
//! outboard overhead.

use ledger_core::objects::ChunkRef;
use ledger_core::{Kind, ObjectId, Repo};
use std::path::Path;
use std::time::Instant;

/// File-range read through a chunk map, the same mapping as `Repo::write_file_range`.
fn read(repo: &Repo, chunks: &[(u64, ChunkRef)], offset: u64, len: u64, verified: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(len as usize);
    let i = chunks.partition_point(|(start, c)| start + c.len <= offset);
    let (mut at, end) = (offset, offset + len);
    for (start, c) in &chunks[i..] {
        if at >= end {
            break;
        }
        let (id, n) = (ObjectId::new(Kind::Chunk, c.hash), (start + c.len).min(end) - at);
        out.extend(if verified {
            repo.store.get_chunk_range_verified(&id, at - start, n).unwrap()
        } else {
            repo.store.get_chunk_range(&id, at - start, n).unwrap()
        });
        at += n;
    }
    assert_eq!(out.len() as u64, len);
    out
}

/// Seconds to run `f` over every (offset, len).
fn time(ranges: &[(u64, u64)], mut f: impl FnMut(u64, u64)) -> f64 {
    let t = Instant::now();
    for &(o, l) in ranges {
        f(o, l);
    }
    t.elapsed().as_secs_f64()
}

fn mb_s(bytes: u64, secs: f64) -> String {
    format!("{:>5.0} MB/s", bytes as f64 / 1e6 / secs)
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let reads = match args.iter().position(|a| a == "--reads") {
        Some(i) => {
            let n = args[i + 1].parse().unwrap();
            args.drain(i..i + 2);
            n
        }
        None => 2000,
    };
    let repo = Repo::open(Path::new(&args[0])).unwrap();
    let head = repo.head().unwrap().expect("no snapshot");
    let tree = repo.read_commit(&head).unwrap().tree_id();
    let outboards: std::collections::HashMap<ObjectId, u64> =
        repo.store.outboards().unwrap().into_iter().map(|(id, l)| (id, l.size)).collect();
    for rel in &args[1..] {
        let rel = Path::new(rel);
        let manifest = repo.lookup(&tree, rel).unwrap().unwrap().object_id().unwrap();
        let mut chunks = Vec::new();
        let mut size = 0;
        for c in repo.manifest_chunks(&manifest).unwrap() {
            let len = c.len;
            chunks.push((size, c));
            size += len;
        }
        let ob_bytes: u64 = chunks.iter().filter_map(|(_, c)| outboards.get(&ObjectId::new(Kind::Chunk, c.hash))).sum();
        println!(
            "{} ({:.0} MB, {} chunks): outboards {:.2} MB = {:.3}% of plaintext",
            rel.display(),
            size as f64 / 1e6,
            chunks.len(),
            ob_bytes as f64 / 1e6,
            ob_bytes as f64 * 100.0 / size as f64
        );

        const RANDOM_LEN: u64 = 64 * 1024;
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let random: Vec<(u64, u64)> = (0..reads)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % (size - RANDOM_LEN), RANDOM_LEN)
            })
            .collect();
        const SEQ_LEN: u64 = 1 << 20;
        let seq: Vec<(u64, u64)> = (0..size.div_ceil(SEQ_LEN)).map(|i| (i * SEQ_LEN, SEQ_LEN.min(size - i * SEQ_LEN))).collect();

        for (label, ranges, bytes) in [("random 64 KiB", &random, reads as u64 * RANDOM_LEN), ("sequential 1 MiB", &seq, size)] {
            let unv = time(ranges, |o, l| drop(read(&repo, &chunks, o, l, false)));
            let ver = time(ranges, |o, l| drop(read(&repo, &chunks, o, l, true)));
            let api = time(ranges, |o, l| drop(repo.read_file_range(&head, rel, o, l).unwrap()));
            println!(
                "  {label:<17} unverified {} ({:>5.0}/s)   verified {} ({:>5.0}/s, {:+.0}%)   read_file_range {}",
                mb_s(bytes, unv),
                ranges.len() as f64 / unv,
                mb_s(bytes, ver),
                ranges.len() as f64 / ver,
                (unv / ver - 1.0) * 100.0,
                mb_s(bytes, api)
            );
        }
        let t = Instant::now();
        repo.write_file_content(&manifest, &mut std::io::sink()).unwrap();
        println!("  whole file, full-chunk verification (`ledger cat`): {}", mb_s(size, t.elapsed().as_secs_f64()));
    }
}

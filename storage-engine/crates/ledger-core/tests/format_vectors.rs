//! Format test vectors pinned in specs/formats.md.
//!
//! If any of these fail, the on-disk format changed. That requires a format
//! version bump and a migration, never a silent update of the expected values.

use ledger_core::frame::{decode_delta_chunk, encode_chunk, encode_delta_chunk, Stage};
use ledger_core::objects::{Author, ChunkRef, Commit, EntryKind, Manifest, Tree, TreeEntry};
use ledger_core::{outboard, ObjectId};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sample_manifest() -> Manifest {
    Manifest {
        size: 5,
        profile: "doc".into(),
        chunks: vec![ChunkRef { hash: *ObjectId::for_chunk(b"hello").hash(), len: 5 }],
        children: vec![],
    }
}

fn sample_tree() -> Tree {
    Tree {
        entries: vec![TreeEntry {
            name: b"hello.txt".to_vec(),
            kind: EntryKind::File,
            mode: 0o644,
            size: 5,
            target: sample_manifest().id().hash().to_vec(),
            mtime_ns: Some(1_700_000_000_000_000_000),
        }],
    }
}

fn sample_commit() -> Commit {
    Commit {
        tree: *sample_tree().id().hash(),
        parents: vec![],
        author: Author::human("alice"),
        session: None,
        time: "2026-01-01T00:00:00.000Z".into(),
        message: "first".into(),
        meta: vec![],
    }
}

#[test]
fn chunk_ids() {
    assert_eq!(ObjectId::for_chunk(b"hello").to_string(), PINNED_CHUNK_HELLO);
}

#[test]
fn manifest_encoding() {
    let m = sample_manifest();
    assert_eq!(hex(&m.encode()), PINNED_MANIFEST_CBOR);
    assert_eq!(m.id().to_string(), PINNED_MANIFEST_ID);
}

#[test]
fn tree_encoding() {
    let t = sample_tree();
    assert_eq!(hex(&t.encode()), PINNED_TREE_CBOR);
    assert_eq!(t.id().to_string(), PINNED_TREE_ID);
}

#[test]
fn commit_encoding() {
    assert_eq!(sample_commit().id().to_string(), PINNED_COMMIT_ID);
}

#[test]
fn chunk_frame_layout() {
    // "hello" is too small to compress, so the stored pipeline is empty.
    let enc = encode_chunk(b"hello", &[Stage::Zstd(3)], None).unwrap();
    assert_eq!(hex(&enc), PINNED_FRAME_HELLO);
}

/// Delta vector (§3, `xor` stage): base is bytes 0, 7, 14, … (mod 256); the
/// target differs from it in two bytes.
fn delta_sample() -> (Vec<u8>, Vec<u8>) {
    let base: Vec<u8> = (0..64u32).map(|i| (i * 7) as u8).collect();
    let mut target = base.clone();
    target[10] ^= 0x01;
    target[41] ^= 0x80;
    (base, target)
}

fn delta_stages() -> [Stage; 2] {
    [Stage::ByteGroup(2), Stage::Zstd(3)]
}

#[test]
fn delta_frame_layout() {
    let (base, target) = delta_sample();
    let base_id = ObjectId::for_chunk(&base);
    assert_eq!(base_id.to_string(), PINNED_DELTA_BASE_ID);
    assert_eq!(ObjectId::for_chunk(&target).to_string(), PINNED_DELTA_TARGET_ID);
    // The pinned frame must keep decoding, whatever zstd version wrote it.
    let pinned = unhex(PINNED_DELTA_FRAME);
    assert_eq!(decode_delta_chunk(&pinned, &base).unwrap(), target);
    // Today's encoder writes the same header and pipeline (the zstd bytes
    // after it are not pinned: encoders may differ across zstd versions).
    let enc = encode_delta_chunk(&target, &base_id, &base, &delta_stages(), None).unwrap();
    assert_eq!(hex(&enc[..PINNED_DELTA_HEADER.len() / 2]), PINNED_DELTA_HEADER);
    assert_eq!(decode_delta_chunk(&enc, &base).unwrap(), target);
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// 40,000 bytes: three 16 KiB groups, so two parent nodes (root, then its left child).
fn outboard_input() -> Vec<u8> {
    (0..40_000u32).map(|i| (i % 251) as u8).collect()
}

#[test]
fn outboard_layout() {
    // The body (after the 16-byte header) is byte-identical to a bao-tree
    // pre-order outboard with 16 KiB chunk groups (cross-checked once).
    let d = outboard_input();
    let (root, ob) = outboard::build(&d);
    assert_eq!(ObjectId::for_chunk(&d).to_string(), PINNED_OUTBOARD_CHUNK_ID);
    assert_eq!(&root, ObjectId::for_chunk(&d).hash());
    assert_eq!(hex(&ob), PINNED_OUTBOARD);
    // Verifying group 1 (bytes 16384..32768) needs the root and its left child.
    assert_eq!(outboard::needed_nodes(40_000, 16_384, 32_768), vec![0, 1]);
}

#[test]
#[ignore]
fn print_vectors() {
    let (base, target) = delta_sample();
    let enc = encode_delta_chunk(&target, &ObjectId::for_chunk(&base), &base, &delta_stages(), None).unwrap();
    println!("d base  {}", ObjectId::for_chunk(&base));
    println!("d id    {}", ObjectId::for_chunk(&target));
    println!("d frame {}", hex(&enc));
    println!("chunk   {}", ObjectId::for_chunk(b"hello"));
    println!("m cbor  {}", hex(&sample_manifest().encode()));
    println!("m id    {}", sample_manifest().id());
    println!("t cbor  {}", hex(&sample_tree().encode()));
    println!("t id    {}", sample_tree().id());
    println!("k id    {}", sample_commit().id());
    println!("frame   {}", hex(&encode_chunk(b"hello", &[Stage::Zstd(3)], None).unwrap()));
    println!("ob id   {}", ObjectId::for_chunk(&outboard_input()));
    println!("obao    {}", hex(&outboard::build(&outboard_input()).1));
}

const PINNED_CHUNK_HELLO: &str = "c_5khrmpntq2bjexseshc6ldklwnig56gbj23yvbxjbdcwestheahq";
const PINNED_MANIFEST_CBOR: &str = "85010563646f6381825820ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200f0580";
const PINNED_MANIFEST_ID: &str = "m_6lx6z423w53l4imn7l432gvtv42teedrsq2ipr6cypsyrgzrscpq";
const PINNED_TREE_CBOR: &str = "820181864968656c6c6f2e747874001901a4055820f2efecf35bb776be218dfaf9bd1ab3af35321071943487c7c2c3e5889b31909f1b17979cfe362a0000";
const PINNED_TREE_ID: &str = "t_xdnsjckxnka6kxz3vxkvwjwztae5s5v3tbeohmed7dj44iwmqo3q";
const PINNED_COMMIT_ID: &str = "k_sb27nz4njzqbuonjuxtxn7oxqqgvnvsdc5mngveo2uof75vie4ra";
const PINNED_FRAME_HELLO: &str = "4c474332010000000500000005000000000000000100800100000000000000000000000500000068656c6c6f";
const PINNED_DELTA_BASE_ID: &str = "c_sgdz5pu4xqnqhz6rj3vqkkwohml4mzsbmcmlkrpswbymqyslzffa";
const PINNED_DELTA_TARGET_ID: &str = "c_o5fgiqyhjdv5iuvdrdgemeg6vwluo53azm57purvvenvhm2lg46a";
const PINNED_DELTA_FRAME: &str = "4c474332010000004000000040000000000000003400838263786f72582091879ebe9cbc1b03e7d14eeb052ace3b17c666416098b545f2b070c8624bc94a826262670282647a737464030100000000000000000000001a00000028b52ffd20408d000048000000000001008000020060c39ac008";
/// The pinned frame up to and including `frame_count` (78 bytes).
const PINNED_DELTA_HEADER: &str = "4c474332010000004000000040000000000000003400838263786f72582091879ebe9cbc1b03e7d14eeb052ace3b17c666416098b545f2b070c8624bc94a826262670282647a7374640301000000";
const PINNED_OUTBOARD_CHUNK_ID: &str = "c_ztjswrkeujgfb67pwje6ccupz3ocnytzjr46xcsevudddpyh6u7q";
const PINNED_OUTBOARD: &str = "4c474f3101040000409c0000000000001e03bf3657c5076623059f21d92f2ec634dd276b07e3760625c73416f343d857083663d9bddc14d40cc2f3869e01c5bebde7632dfea165eda38af01d93d5045b5384f9b342c6cb86badedcbe662b0e980476a8db17db3cc1f13b19329749ab1f406632eceb31aa6735f072ad0554f5963f4082b5139978455b44f67732cf949d";

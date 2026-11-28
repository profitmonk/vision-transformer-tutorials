//! Format test vectors pinned in specs/formats.md.
//!
//! If any of these fail, the on-disk format changed. That requires a format
//! version bump and a migration, never a silent update of the expected values.

use ledger_core::frame::{encode_chunk, Stage};
use ledger_core::objects::{Author, ChunkRef, Commit, EntryKind, Manifest, Tree, TreeEntry};
use ledger_core::ObjectId;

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

#[test]
#[ignore]
fn print_vectors() {
    println!("chunk   {}", ObjectId::for_chunk(b"hello"));
    println!("m cbor  {}", hex(&sample_manifest().encode()));
    println!("m id    {}", sample_manifest().id());
    println!("t cbor  {}", hex(&sample_tree().encode()));
    println!("t id    {}", sample_tree().id());
    println!("k id    {}", sample_commit().id());
    println!("frame   {}", hex(&encode_chunk(b"hello", &[Stage::Zstd(3)], None).unwrap()));
}

const PINNED_CHUNK_HELLO: &str = "c_5khrmpntq2bjexseshc6ldklwnig56gbj23yvbxjbdcwestheahq";
const PINNED_MANIFEST_CBOR: &str = "85010563646f6381825820ea8f163db38682925e4491c5e58d4bb3506ef8c14eb78a86e908c5624a67200f0580";
const PINNED_MANIFEST_ID: &str = "m_6lx6z423w53l4imn7l432gvtv42teedrsq2ipr6cypsyrgzrscpq";
const PINNED_TREE_CBOR: &str = "820181864968656c6c6f2e747874001901a4055820f2efecf35bb776be218dfaf9bd1ab3af35321071943487c7c2c3e5889b31909f1b17979cfe362a0000";
const PINNED_TREE_ID: &str = "t_xdnsjckxnka6kxz3vxkvwjwztae5s5v3tbeohmed7dj44iwmqo3q";
const PINNED_COMMIT_ID: &str = "k_sb27nz4njzqbuonjuxtxn7oxqqgvnvsdc5mngveo2uof75vie4ra";
const PINNED_FRAME_HELLO: &str = "4c474332010000000500000005000000000000000100800100000000000000000000000500000068656c6c6f";

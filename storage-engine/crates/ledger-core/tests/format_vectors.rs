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

// ----- Encrypted repositories (specs/formats.md §11.6) -----

use ledger_core::crypto::{context, MasterKey, RepoKeys};
use ledger_core::frame::{decode_chunk_sealed, encode_chunk_sealed};
use ledger_core::Kind;

/// The fixed master key of the encrypted vectors: 32 bytes of 0x42.
fn vector_keys() -> RepoKeys {
    RepoKeys::derive(&MasterKey::from_bytes([0x42; 32]))
}

/// Keyed IDs, the encrypted frame of "hello" and a keyed, encrypted outboard
/// under the fixed master key. The AEAD and outboard keystream bytes were
/// cross-checked once against libsodium (`crypto_aead_xchacha20poly1305_ietf`,
/// `crypto_stream_xchacha20`). Encryption is deterministic (synthetic nonces),
/// so the whole frame is pinned.
#[test]
fn encrypted_vectors() {
    let k = vector_keys();
    assert_eq!(hex(k.id_key()), PINNED_ENC_ID_KEY);
    let id = ObjectId::for_chunk_keyed(Some(k.id_key()), b"hello");
    assert_eq!(id.to_string(), PINNED_ENC_CHUNK_HELLO);
    assert_ne!(id.to_string(), PINNED_CHUNK_HELLO);
    assert_eq!(
        ObjectId::for_object_keyed(Some(k.id_key()), Kind::Manifest, &unhex(PINNED_MANIFEST_CBOR)).to_string(),
        PINNED_ENC_MANIFEST_ID
    );
    let frame = encode_chunk_sealed(b"hello", &[Stage::Zstd(3)], None, Some(&k.sealer(&id))).unwrap();
    assert_eq!(hex(&frame), PINNED_ENC_FRAME_HELLO);
    assert_eq!(decode_chunk_sealed(&unhex(PINNED_ENC_FRAME_HELLO), Some(&k.sealer(&id))).unwrap(), b"hello");

    let d = outboard_input();
    let (root, mut ob) = outboard::build_keyed(Some(k.id_key()), &d);
    let oid = ObjectId::new(Kind::Chunk, root);
    assert_eq!(oid.to_string(), PINNED_ENC_OUTBOARD_CHUNK_ID);
    assert_eq!(hex(&ob), PINNED_ENC_OUTBOARD);
    k.crypt_outboard(&oid, 0, &mut ob);
    assert_eq!(hex(&ob), PINNED_ENC_OUTBOARD_STORED);
}

const PINNED_ENC_ID_KEY: &str = "1672d48b8ee69f526a3d175ba78ea49a33030df93aea8e82865892867bd1137d";
const PINNED_ENC_CHUNK_HELLO: &str = "c_2mo5u7gdpa54yemyfcdfjifhqatlng6iwvpfoshi662iuwzgumka";
const PINNED_ENC_MANIFEST_ID: &str = "m_l2y2j6u6vvbwgtv5ix4hio2lf5diht4lxu4gkp4mwqpoihhgk3rq";
const PINNED_ENC_FRAME_HELLO: &str = "4c474332010100000500000005000000000000002900b7c0e6a7eeeb9a5005949d392a1aeeed7d543ae3f7d200a0a1238b29c1dca7767abfb1385d4b248fa70100000000000000000000002d000000b7b4b22ec7d8a62afd2b77b3cb515ca50d9f11a41c364f073ef691ad4c1a9783f3c93847dd65e0459f0b539e98";
const PINNED_ENC_OUTBOARD_CHUNK_ID: &str = "c_wjsenzzsmzdc4piidcfjjnjblfyuxtmgricaogqzswnpufydcyfa";
const PINNED_ENC_OUTBOARD: &str = "4c474f3101040000409c00000000000041c78e778bf40f8708696df90cc2c84c70ebaf5128381de4d6ff0622c585585d37488c90d4eae8a8e62cd38b5f3f0578c7d0f03867ca0ffba55659d92d9b48c035aaf121264c6a9cd634bbf16bc4af6f230feec3ef5d1265c8371e4851b190077c00e998f134bbeeba728bf5eefc961ba95c496636b2fe183b2496ed47cdaf83";
const PINNED_ENC_OUTBOARD_STORED: &str = "4c474f3101040000409c0000000000009facfdd599222e9d55ecf00162fdefea98ffd91fd995b18c189d6fbd680bd7dc9dbe88f8c979e1e56702511d4163cc406fa6e6d57ec49a99f836ef2ad48a951e13349e16667cfde89ab977c28f625883a0ddaf0d3928ea9c0585123972529fc2f8000349a0e76925f5baa0c1350ffb5caeb41dc5e44ea71d8601b96053955f43";

#[test]
#[ignore]
fn print_encrypted_vectors() {
    let k = vector_keys();
    let id = ObjectId::for_chunk_keyed(Some(k.id_key()), b"hello");
    println!("id_key  {}", hex(k.id_key()));
    for (name, ctx) in [("enc", context::ENC), ("nonce", context::NONCE), ("ob", context::OUTBOARD)] {
        println!("{name}_key {}", hex(&blake3::derive_key(ctx, &[0x42; 32])));
    }
    println!("kchunk  {id}");
    println!("kmani   {}", ObjectId::for_object_keyed(Some(k.id_key()), Kind::Manifest, &unhex(PINNED_MANIFEST_CBOR)));
    println!("kframe  {}", hex(&encode_chunk_sealed(b"hello", &[Stage::Zstd(3)], None, Some(&k.sealer(&id))).unwrap()));
    let d = outboard_input();
    let (root, mut ob) = outboard::build_keyed(Some(k.id_key()), &d);
    let oid = ObjectId::new(Kind::Chunk, root);
    println!("kob id  {oid}");
    println!("kob     {}", hex(&ob));
    let nk = blake3::derive_key(context::NONCE, &[0x42; 32]);
    let n = blake3::Hasher::new_keyed(&nk).update(b"LGO1").update(oid.hash()).finalize();
    println!("kob nonce {}", hex(&n.as_bytes()[..24]));
    k.crypt_outboard(&oid, 0, &mut ob);
    println!("kob enc {}", hex(&ob));
}

//! Index + search over real repositories built with ledger-core.

use ledger_core::gc::{gc, GcOptions};
use ledger_core::objects::Author;
use ledger_core::repo::{Repo, SnapshotOptions};
use ledger_core::{session, ObjectId};
use ledger_index::db::IndexDb;
use ledger_index::embed::{model, Embedder, HashEmbedder};
use ledger_index::search::{search, Hit, Mode, SearchOptions};
use ledger_index::{index, index_path, prune, stats, IndexOptions};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

fn write(root: &Path, rel: &str, data: impl AsRef<[u8]>) {
    let p = root.join(rel);
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(p, data).unwrap();
}

fn snap(repo: &mut Repo) -> ObjectId {
    let mut o = SnapshotOptions::new("test", Author::human("t"));
    o.allow_empty = true;
    repo.snapshot(&o).unwrap().commit.unwrap()
}

fn open_db(repo: &Repo) -> IndexDb {
    IndexDb::open(&index_path(repo)).unwrap()
}

const EMB: HashEmbedder = HashEmbedder { dim: 64 };

fn run_index(repo: &Repo, db: &mut IndexDb) -> ledger_index::IndexReport {
    index(repo, db, Some(&EMB), &IndexOptions::default()).unwrap()
}

fn find(repo: &Repo, db: &IndexDb, q: &str, o: SearchOptions) -> Vec<Hit> {
    search(repo, db, Some(&EMB), q, &o).unwrap().hits
}

fn paths(h: &[Hit]) -> Vec<String> {
    h.iter().map(|h| h.path.to_string_lossy().into_owned()).collect()
}

fn fixture() -> (tempfile::TempDir, Repo) {
    let d = tempfile::tempdir().unwrap();
    let r = d.path();
    write(r, "README.md", "# Project\n\nThis project frobnicates widgets.\nSee docs for details.\n");
    write(r, "src/lib.rs", "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\n// The quantum flux capacitor lives here.\npub fn flux() {}\n");
    write(r, "docs/guide.txt", "Line one.\nLine two mentions zebras.\nLine three.\n");
    let mut repo = Repo::init(r).unwrap();
    snap(&mut repo);
    (d, repo)
}

#[test]
fn index_and_keyword_search_with_lines_and_snippets() {
    let (_d, repo) = fixture();
    let mut db = open_db(&repo);
    let rep = run_index(&repo, &mut db);
    assert_eq!(rep.indexed_text, 3);
    let o = || SearchOptions { mode: Mode::Keyword, ..Default::default() };
    let h = find(&repo, &db, "flux capacitor", o());
    assert_eq!(paths(&h), vec!["src/lib.rs"]);
    assert_eq!(h[0].line, 5);
    assert!(h[0].snippet.contains("quantum flux capacitor"), "{:?}", h[0].snippet);
    let h = find(&repo, &db, "zebras", o());
    assert_eq!((h[0].line, h[0].snippet.as_str()), (2, "Line two mentions zebras."));
    // Hybrid and semantic modes run (hash embedder: lexical overlap only).
    let h = find(&repo, &db, "zebras", SearchOptions::default());
    assert_eq!(paths(&h)[0], "docs/guide.txt");
    let h = find(&repo, &db, "frobnicates widgets", SearchOptions { mode: Mode::Semantic, ..Default::default() });
    assert_eq!(paths(&h)[0], "README.md");
    // Filters.
    let h = find(&repo, &db, "line OR project OR flux", SearchOptions { mode: Mode::Keyword, path: Some("src".into()), ..Default::default() });
    assert_eq!(paths(&h), vec!["src/lib.rs"]);
    let h = find(&repo, &db, "line project flux", SearchOptions { mode: Mode::Keyword, path: Some("**/*.txt".into()), ..Default::default() });
    assert_eq!(paths(&h), vec!["docs/guide.txt"]);
    let h = find(&repo, &db, "line project flux", SearchOptions { mode: Mode::Keyword, types: vec!["md".into()], ..Default::default() });
    assert_eq!(paths(&h), vec!["README.md"]);
    // FTS5 syntax in user input is treated as text, not operators.
    assert!(find(&repo, &db, "\"unbalanced AND (", o()).is_empty());
    assert!(find(&repo, &db, "NEAR(x y) * ^", o()).is_empty());
}

/// With the store outside the folder (PLAT-1), the index lives with the
/// store, never in the user's folder.
#[test]
fn index_lives_in_an_external_store() {
    use ledger_core::repo::{InitOptions, StorePlacement};
    let d = tempfile::tempdir().unwrap();
    let (folder, store, data) = (d.path().join("f"), d.path().join("store"), d.path().join("data"));
    write(&folder, "a.txt", "external store armadillo\n");
    let opts = InitOptions { placement: StorePlacement::External(Some(store.clone())), data_dir: Some(data), sync: Some(None), encryption: None, join_keys: None };
    let (mut repo, _) = Repo::init_with(&folder, &opts).unwrap();
    snap(&mut repo);
    let mut db = open_db(&repo);
    run_index(&repo, &mut db);
    assert!(index_path(&repo).starts_with(store.canonicalize().unwrap()));
    assert!(!folder.join(".ledger").exists());
    assert_eq!(find(&repo, &db, "armadillo", SearchOptions { mode: Mode::Keyword, ..Default::default() }).len(), 1);
}

#[test]
fn int8_and_binary_vectors_agree_on_the_best_match() {
    let (_d, repo) = fixture();
    let mut db = open_db(&repo);
    index(&repo, &mut db, Some(&EMB), &IndexOptions { int8_vectors: true, ..Default::default() }).unwrap();
    let n: i64 = db.conn.query_row("SELECT count(*) FROM vec_q8", [], |r| r.get(0)).unwrap();
    assert_eq!(n, 3);
    let sem = SearchOptions { mode: Mode::Semantic, ..Default::default() };
    let with_int8 = find(&repo, &db, "quantum flux capacitor", sem.clone());
    db.conn.execute("DELETE FROM vec_q8", []).unwrap();
    let binary = find(&repo, &db, "quantum flux capacitor", sem);
    assert_eq!(with_int8[0].path, binary[0].path);
    assert_eq!(paths(&binary)[0], "src/lib.rs");
}

#[test]
fn time_travel_finds_deleted_file_only_as_of_earlier_commit() {
    let (d, mut repo) = fixture();
    write(d.path(), "old/plan.txt", "The secret rendezvous is at the lighthouse.\n");
    let c1 = snap(&mut repo);
    fs::remove_dir_all(d.path().join("old")).unwrap();
    let c2 = snap(&mut repo);
    let mut db = open_db(&repo);
    run_index(&repo, &mut db);
    let at = |c| SearchOptions { commit: Some(c), mode: Mode::Keyword, ..Default::default() };
    assert_eq!(paths(&find(&repo, &db, "lighthouse", at(c1))), vec!["old/plan.txt"]);
    assert!(find(&repo, &db, "lighthouse", at(c2)).is_empty());
    assert!(find(&repo, &db, "lighthouse", SearchOptions { mode: Mode::Keyword, ..Default::default() }).is_empty());
    // Semantic search obeys the scope too.
    let sem = |c| SearchOptions { commit: Some(c), mode: Mode::Semantic, ..Default::default() };
    assert!(paths(&find(&repo, &db, "lighthouse rendezvous", sem(c1))).contains(&"old/plan.txt".to_string()));
    assert!(!paths(&find(&repo, &db, "lighthouse rendezvous", sem(c2))).contains(&"old/plan.txt".to_string()));
}

#[test]
fn same_content_in_many_snapshots_and_paths_is_indexed_once() {
    let (d, mut repo) = fixture();
    for i in 0..5 {
        write(d.path(), &format!("copies/c{i}.txt"), "identical words about pelicans\n");
    }
    for i in 0..20 {
        write(d.path(), "counter.txt", format!("snapshot number {i}\n"));
        snap(&mut repo);
    }
    let mut db = open_db(&repo);
    let rep = run_index(&repo, &mut db);
    // 3 fixture files + 1 shared copy + 20 versions of counter.txt.
    assert_eq!(rep.contents, 24);
    let s = stats(&db).unwrap();
    assert_eq!(s.docs, 24);
    let h = find(&repo, &db, "pelicans", SearchOptions { mode: Mode::Keyword, ..Default::default() });
    assert_eq!(h.len(), 1, "one hit per content");
    assert_eq!(h[0].path, PathBuf::from("copies/c0.txt"));
    assert_eq!(h[0].other_paths.len(), 4);
}

#[test]
fn incremental_index_reads_only_new_content() {
    let (d, mut repo) = fixture();
    let mut db = open_db(&repo);
    assert_eq!(run_index(&repo, &mut db).indexed_text, 3);
    let again = run_index(&repo, &mut db);
    assert_eq!((again.indexed_text, again.already_indexed, again.bytes_read), (0, 3, 0));
    write(d.path(), "new.txt", "a brand new file about otters\n");
    snap(&mut repo);
    let r = run_index(&repo, &mut db);
    assert_eq!((r.indexed_text, r.already_indexed), (1, 3));
    // Keyword-only runs leave vectors to a later run, which re-embeds.
    write(d.path(), "kw.txt", "keyword only content about badgers\n");
    snap(&mut repo);
    let r = index(&repo, &mut db, None, &IndexOptions::default()).unwrap();
    assert_eq!(r.indexed_text, 1);
    assert_eq!(stats(&db).unwrap().vectors, 4);
    assert_eq!(run_index(&repo, &mut db).indexed_text, 1);
    assert_eq!(stats(&db).unwrap().vectors, 5);
    // Deleting the index loses nothing: it rebuilds (SRCH-1).
    drop(db);
    fs::remove_file(index_path(&repo)).unwrap();
    let mut db = open_db(&repo);
    assert_eq!(run_index(&repo, &mut db).indexed_text, 5);
}

#[test]
fn gc_prune_removes_dead_content_and_pruned_commits_are_refused() {
    let (d, mut repo) = fixture();
    write(d.path(), "tmp.txt", "ephemeral narwhal notes\n");
    let old = snap(&mut repo);
    fs::remove_file(d.path().join("tmp.txt")).unwrap();
    snap(&mut repo);
    let mut db = open_db(&repo);
    run_index(&repo, &mut db);
    assert_eq!(stats(&db).unwrap().docs, 4);
    let kw = || SearchOptions { mode: Mode::Keyword, commit: Some(old), ..Default::default() };
    assert_eq!(find(&repo, &db, "narwhal", kw()).len(), 1);
    gc(&mut repo, &GcOptions { keep_days: Some(0.0), keep_min: 1, grace: Duration::ZERO, ..Default::default() }).unwrap();
    let r = prune(&repo, &mut db).unwrap();
    assert_eq!((r.docs_removed, r.docs_kept), (1, 3));
    let n: i64 = db.conn.query_row("SELECT count(*) FROM fts WHERE fts MATCH 'narwhal'", [], |r| r.get(0)).unwrap();
    assert_eq!(n, 0, "FTS rows of pruned content are gone");
    let err = search(&repo, &db, Some(&EMB), "narwhal", &kw()).unwrap_err();
    assert!(err.to_string().contains("not a retained snapshot"), "{err}");
}

#[test]
fn ignored_paths_are_never_indexed_or_returned() {
    let d = tempfile::tempdir().unwrap();
    let r = d.path();
    write(r, ".ledgerignore", "build/\n");
    write(r, "build/out.txt", "generated artifact mentions walrus\n");
    write(r, "secret.env", "API_TOKEN=walrus-hunter2\n");
    write(r, "keep.txt", "the walrus is fine\n");
    let mut repo = Repo::init(r).unwrap();
    snap(&mut repo); // build/ is not in the tree at all
    // secret.env was snapshotted; the user then adds a rule for it.
    write(r, ".ledgerignore", "build/\nsecret.env\n");
    let mut db = open_db(&repo);
    let rep = run_index(&repo, &mut db);
    assert_eq!(rep.contents, 2, "keep.txt and .ledgerignore only");
    let h = find(&repo, &db, "walrus", SearchOptions { mode: Mode::Keyword, ..Default::default() });
    assert_eq!(paths(&h), vec!["keep.txt"]);
}

#[test]
fn robustness_binary_huge_invalid_utf8_utf16() {
    let d = tempfile::tempdir().unwrap();
    let r = d.path();
    let mut bin = vec![0u8; 50_000];
    bin[100..110].copy_from_slice(b"needlebin!");
    write(r, "data.bin", &bin);
    write(r, "noext", &bin);
    write(r, "photo.jpg", b"needlejpg looks like text but is media");
    let mut huge = "needlehuge line\n".repeat(400_000).into_bytes(); // 6.4 MB > 4 MiB cap
    huge.truncate(6_400_000);
    write(r, "huge.log", &huge);
    let mut latin1 = b"caf\xe9 needlelatin ".to_vec();
    latin1.extend("plain ascii text ".repeat(20).as_bytes());
    write(r, "latin1.txt", &latin1);
    write(r, "garbage.txt", [0xC3u8, 0x28, 0xA0, 0xA1].repeat(500));
    let utf16: Vec<u8> = [0xFF, 0xFE].into_iter().chain("first line\nsecond needleutf line\n".encode_utf16().flat_map(|u| u.to_le_bytes())).collect();
    write(r, "wide.txt", &utf16);
    write(r, "empty.txt", "");
    write(r, "oneline.min.js", format!("var a={};needleminified;", "x".repeat(20_000)));
    let mut repo = Repo::init(r).unwrap();
    snap(&mut repo);
    let mut db = open_db(&repo);
    let rep = run_index(&repo, &mut db);
    assert!(rep.errors.is_empty(), "{:?}", rep.errors);
    let kw = || SearchOptions { mode: Mode::Keyword, ..Default::default() };
    assert!(find(&repo, &db, "needlebin", kw()).is_empty());
    assert!(find(&repo, &db, "needlejpg", kw()).is_empty());
    assert!(find(&repo, &db, "needlehuge", kw()).is_empty());
    assert_eq!(rep.skipped.get("too_large"), Some(&1));
    // noext and garbage.txt by content; data.bin and photo.jpg by extension.
    assert_eq!(rep.skipped.get("binary"), Some(&2), "{:?}", rep.skipped);
    assert_eq!(rep.skipped.get("media"), Some(&2));
    assert_eq!(rep.skipped.get("empty"), Some(&1));
    let h = find(&repo, &db, "needlelatin", kw());
    assert_eq!(paths(&h), vec!["latin1.txt"]);
    assert!(h[0].snippet.starts_with("caf\u{FFFD} needlelatin"), "{:?}", h[0].snippet);
    let h = find(&repo, &db, "needleutf", kw());
    assert_eq!((paths(&h), h[0].line, h[0].snippet.as_str()), (vec!["wide.txt".to_string()], 2, "second needleutf line"));
    let h = find(&repo, &db, "needleminified", kw());
    assert_eq!(paths(&h), vec!["oneline.min.js"]);
    assert!(h[0].snippet.chars().count() <= 161);
}

/// SRCH-6: content comes from the store, never the working folder.
#[test]
fn indexing_reads_the_store_not_the_working_folder() {
    let (d, repo) = fixture();
    // Working copy changed (and made unreadable) after the snapshot.
    let p = d.path().join("docs/guide.txt");
    fs::write(&p, "now it talks about giraffes\n").unwrap();
    fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o000)).unwrap();
    let mut db = open_db(&repo);
    let rep = run_index(&repo, &mut db);
    assert!(rep.errors.is_empty());
    let kw = || SearchOptions { mode: Mode::Keyword, ..Default::default() };
    assert_eq!(paths(&find(&repo, &db, "zebras", kw())), vec!["docs/guide.txt"]);
    assert!(find(&repo, &db, "giraffes", kw()).is_empty());
    fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o644)).unwrap();
}

/// SRCH-2: indexing doesn't need (or wait for) the repository lock.
#[test]
fn indexing_runs_while_another_process_holds_the_lock() {
    let (d, repo) = fixture();
    drop(repo);
    let holder = Repo::open(d.path()).unwrap(); // the "snapshotting" process
    let (tx, rx) = std::sync::mpsc::channel();
    let root = d.path().to_path_buf();
    std::thread::spawn(move || {
        let repo = Repo::open_read_only(&root).unwrap();
        let mut db = open_db(&repo);
        tx.send(run_index(&repo, &mut db).indexed_text).unwrap();
    });
    assert_eq!(rx.recv_timeout(Duration::from_secs(20)).unwrap(), 3);
    drop(holder);
}

#[test]
fn encrypted_repository_is_refused() {
    // A real encrypted repository: the index would hold its terms and
    // embeddings in plaintext, so indexing and search must refuse (SRCH-5).
    let d = tempfile::tempdir().unwrap();
    write(d.path(), "notes.txt", "a confidential note about penguins\n");
    let (mut repo, _recovery) =
        Repo::init_encrypted(d.path(), "pass phrase", ledger_core::keys::KdfParams::insecure_for_tests()).unwrap();
    snap(&mut repo);
    let mut db = open_db(&repo);
    let e = index(&repo, &mut db, Some(&EMB), &IndexOptions::default()).unwrap_err();
    assert!(e.to_string().contains("encrypted"), "{e}");
    assert!(search(&repo, &db, None, "x", &SearchOptions::default()).is_err());
}

#[test]
fn session_filter_limits_to_files_the_session_changed() {
    let (d, mut repo) = fixture();
    let st = session::start(&mut repo, "agent", "agent --go").unwrap();
    write(d.path(), "agent/notes.txt", "the agent wrote about penguins\n");
    write(d.path(), "src/lib.rs", "pub fn add() {}\n// penguins were refactored here\n");
    session::finish(&mut repo, st.id, "agent").unwrap();
    write(d.path(), "later.txt", "penguins added by the user later\n");
    snap(&mut repo);
    let mut db = open_db(&repo);
    run_index(&repo, &mut db);
    let mut h = paths(&find(&repo, &db, "penguins", SearchOptions { mode: Mode::Keyword, session: Some(st.id), ..Default::default() }));
    h.sort();
    assert_eq!(h, vec!["agent/notes.txt", "src/lib.rs"]);
    assert_eq!(find(&repo, &db, "penguins", SearchOptions { mode: Mode::Keyword, ..Default::default() }).len(), 3);
}

// ---------- Tests that need the real embedding model ----------
//
// They run when the model is in the cache (`ledger index` downloads it, or
// set LEDGER_MODEL_DIR), and are skipped otherwise.

fn real_model(lazy: bool) -> Option<ledger_index::embed::StaticEmbedder> {
    let cache = model::default_cache_dir().ok()?;
    let spec = model::spec(model::DEFAULT_MODEL).unwrap();
    if !model::is_cached(spec, &cache) {
        eprintln!("skipping: {} not cached in {}", spec.name, cache.display());
        return None;
    }
    Some(model::load(spec.name, &cache, None, false, lazy).unwrap())
}

/// Token ids from the reference Hugging Face `tokenizers` library for the
/// model's tokenizer.json (with [UNK] removed, as Model2Vec does).
#[test]
fn wordpiece_matches_reference_tokenizer() {
    let Some(m) = real_model(true) else { return };
    let cases: &[(&str, &[u32])] = &[
        ("Hello, World! Café naïve résumé", &[6598, 16, 1094, 5, 6674, 14749, 12752]),
        ("kmalloc_array(n, sizeof(*p), GFP_KERNEL);", &[1469, 7101, 9091, 41, 8146, 12, 56, 16, 1952, 10259, 12, 14, 58, 13, 16, 55861, 41, 15299, 13, 31]),
        ("delete expired invoices older than 90 days", &[29579, 12741, 30002, 2086, 1090, 2944, 1426]),
        ("日本語 テキスト", &[870, 882, 956, 719, 29233, 29239, 29246]),
        ("x86_64 CONFIG_DEBUG_FS=y #include <linux/fs.h>", &[32516, 41, 3191, 30163, 41, 31149, 41, 31962, 33, 67, 7, 1427, 32, 10609, 19, 31962, 18, 50, 34]),
        ("Ünïcödé ﬁ ligature — dash", &[26266, 990, 7024, 10250, 523, 10460]),
    ];
    for (text, want) in cases {
        assert_eq!(m.token_ids(text), *want, "{text}");
    }
}

#[test]
fn semantic_search_finds_meaning_not_just_words() {
    let Some(m) = real_model(false) else { return };
    let d = tempfile::tempdir().unwrap();
    let r = d.path();
    write(r, "ops/billing-cleanup.md", "# Billing maintenance\n\nEvery quarter we delete expired invoices from the archive bucket to free space.\n");
    write(r, "notes/weather.txt", "Forecast: sunny with light winds, highs of 24 degrees.\n");
    write(r, "src/parser.rs", "fn parse_header(buf: &[u8]) -> Result<Header> {\n    // read the magic number and version\n}\n");
    write(r, "recipes/bread.md", "Mix flour, water, salt and yeast. Knead for ten minutes and let it rise.\n");
    write(r, "hr/onboarding.md", "New employees receive a laptop and an access badge on their first day.\n");
    let mut repo = Repo::init(r).unwrap();
    snap(&mut repo);
    let mut db = open_db(&repo);
    index(&repo, &mut db, Some(&m), &IndexOptions::default()).unwrap();
    let lazy = real_model(true).unwrap();
    for (q, want) in [
        ("remove old receipts", "ops/billing-cleanup.md"),
        ("what will the temperature be tomorrow", "notes/weather.txt"),
        ("how to bake a loaf", "recipes/bread.md"),
        ("decode file format signature", "src/parser.rs"),
        ("what do new hires get", "hr/onboarding.md"),
    ] {
        let sem = search(&repo, &db, Some(&lazy as &dyn Embedder), q, &SearchOptions { mode: Mode::Semantic, ..Default::default() }).unwrap();
        assert_eq!(sem.hits[0].path, PathBuf::from(want), "semantic: {q}");
        let hy = search(&repo, &db, Some(&lazy as &dyn Embedder), q, &SearchOptions::default()).unwrap();
        assert_eq!(hy.hits[0].path, PathBuf::from(want), "hybrid: {q}");
    }
    // The headline case shares no word with its target: keyword search alone misses it.
    let kw = search(&repo, &db, None, "remove old receipts", &SearchOptions { mode: Mode::Keyword, ..Default::default() }).unwrap();
    assert!(kw.hits.is_empty(), "{:?}", kw.hits);
}

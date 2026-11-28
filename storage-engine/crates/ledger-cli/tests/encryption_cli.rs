//! `ledger init --encrypt` end to end (REQUIREMENTS.md §12).

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn ledger(dir: &Path, env: &[(&str, &str)], args: &[&str]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ledger"));
    c.arg("-C").arg(dir).args(args);
    for v in ["LEDGER_PASSPHRASE", "LEDGER_RECOVERY_KEY", "LEDGER_NEW_PASSPHRASE"] {
        c.env_remove(v);
    }
    c.envs(env.iter().copied()).output().unwrap()
}

fn ok(dir: &Path, env: &[(&str, &str)], args: &[&str]) -> String {
    let out = ledger(dir, env, args);
    assert!(out.status.success(), "ledger {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn fails(dir: &Path, env: &[(&str, &str)], args: &[&str]) -> String {
    let out = ledger(dir, env, args);
    assert!(!out.status.success(), "ledger {args:?} should fail");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn init_encrypt_snapshot_unlock_and_change_passphrase() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("secret-plans.txt"), b"attack at dawn").unwrap();
    let pw = [("LEDGER_PASSPHRASE", "pw one")];
    let out = ok(root, &pw, &["init", "--encrypt"]);
    assert!(out.contains("Recovery key"), "{out}");
    let recovery = out.lines().map(str::trim).find(|l| l.len() == 64 && l.matches('-').count() == 12).expect("recovery key line").to_string();
    assert_eq!(fs::read_to_string(root.join(".ledger/FORMAT")).unwrap(), "1+enc\n");
    assert!(ok(root, &pw, &["key", "status"]).contains("Encrypted"));

    fs::write(root.join("secret-plans.txt"), b"attack at noon").unwrap();
    ok(root, &pw, &["snapshot", "-m", "two"]);
    assert_eq!(ok(root, &pw, &["cat", "HEAD~1", "secret-plans.txt"]), "attack at dawn");
    assert!(ok(root, &pw, &["verify"]).starts_with("OK"));

    let err = fails(root, &[("LEDGER_PASSPHRASE", "wrong")], &["log"]);
    assert!(err.contains("wrong passphrase"), "{err}");
    assert!(!err.contains("panicked"), "{err}");

    // The recovery key unlocks, and sets a new passphrase.
    let rk = [("LEDGER_RECOVERY_KEY", recovery.as_str()), ("LEDGER_NEW_PASSPHRASE", "pw two")];
    ok(root, &rk, &["key", "passwd"]);
    fails(root, &pw, &["log"]);
    assert!(ok(root, &[("LEDGER_PASSPHRASE", "pw two")], &["log"]).contains("two"));
}

#[test]
fn sessions_do_not_leak_the_passphrase_to_the_command() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("a.txt"), b"a").unwrap();
    let pw = [("LEDGER_PASSPHRASE", "session pw")];
    ok(root, &pw, &["init", "--encrypt"]);
    let out = ok(root, &pw, &["run", "--no-checkpoints", "--", "sh", "-c", "echo env-has:$LEDGER_PASSPHRASE:; echo changed > a.txt"]);
    assert!(out.contains("env-has::"), "{out}");
    assert!(!out.contains("session pw"), "{out}");
    assert!(ok(root, &pw, &["sessions"]).contains("1"));
}

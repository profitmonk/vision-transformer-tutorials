//! Ledger core: content-addressed snapshots, diff, restore and agent sessions.
//!
//! See `ARCHITECTURE.md` and `specs/formats.md` in the repository root.

pub mod chunker;
pub mod crypto;
pub mod delta;
pub mod diff;
pub mod frame;
pub mod gc;
pub mod id;
pub mod keys;
pub mod meta;
pub mod location;
pub mod objects;
pub mod outboard;
pub mod platform;
pub mod remote;
pub mod remote_keys;
pub mod repo;
pub mod restore;
pub mod session;
pub mod store;
pub mod sync;
pub mod transfer;
pub mod verify;

#[cfg(kani)]
mod kani_proofs;

pub use id::{Kind, ObjectId};
pub use repo::{Repo, Snapshot, SnapshotOptions};

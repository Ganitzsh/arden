//! Shared plumbing for every Arden crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of the first rule, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`pad`]: the keys of the keyboard's stand-in gamepad.
//! * [`legacy`]: the old name's switches, folder and settings file, read after a rename.

pub mod config;
pub mod legacy;
pub mod logging;
pub mod pad;
pub mod policy;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};

// rebrand:keep-begin (this essay is about the old names: the rename tool leaves it as it is)
//! The old name, still read after the project is renamed.
//!
//! The rename (the parent fork's `REBRAND.md`, applied by the parent fork's `rebrand/rebrand.py`) changes the
//! prefix of every switch, the folder under `%LOCALAPPDATA%` and the settings file's name. Players
//! have the old ones: `setx VICTORY_HOME`, switches in launchers and shortcuts, `--set VICTORY_X=1`
//! in their own scripts, a `victory-settings.txt` the F1 menu has written for months, and saves,
//! gigabytes of shader caches (3.0 GB on the RX 7900 XTX rig, 2026-12-03) and NVIDIA's files in
//! `%LOCALAPPDATA%\victory`. Asking each of them to
//! rename all of that by hand, or losing a settings file silently because no line of it starts
//! with the new prefix any more (`play::parse_menu` keeps only those), is what this module avoids:
//! at the very start of the program, before any switch is read, [`adopt`] gives every old name
//! its new one, and the old folder and settings file go on being used where the new ones do not
//! exist yet.
//!
//! The 480-odd switches are read in some 1,200 places (`asked_for!`, `toggled!`, `env::var_os`),
//! and more are added every week on every branch. Accepting both prefixes at each of those places
//! would be a change to all of them and a rule every new one must remember; copying the old names
//! into the new ones once, here, changes nothing else. The cost is a pass over the environment at
//! start (a few hundred variables).
//!
//! Before the rename `PREFIX` and `OLD_PREFIX` are the same and every function here does nothing:
//! the module can be merged onto any branch ahead of the rename. Lines marked `rebrand:keep` are
//! the ones the rename tool leaves as they are.
//!
//! shortcut: the old names are adopted for as long as this module exists. REBRAND.md proposes two
//! releases with a notice at each start that names them, then its removal.
// rebrand:keep-end

use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// The prefix of every switch.
pub const PREFIX: &str = "ARDEN_";
/// The project's word in folder and file names (`%LOCALAPPDATA%\<NAME>`, `<NAME>-settings.txt`).
pub const NAME: &str = "arden";
/// The same, before the rename.
const OLD_PREFIX: &str = "VICTORY_"; // rebrand:keep
const OLD_NAME: &str = "victory"; // rebrand:keep

/// Whether the old names differ from the new ones (after the rename).
pub fn renamed() -> bool {
    PREFIX != OLD_PREFIX
}

/// The settings file the F1 menu writes in the home folder.
pub fn settings_file_name() -> String {
    format!("{NAME}-settings.txt")
}

/// `name` with `old` replaced by `new` at its start, compared without case (Windows reads
/// environment names that way); any other name as it is.
fn swap_prefix<'a>(name: &'a str, old: &str, new: &str) -> Cow<'a, str> {
    match name.get(..old.len()) {
        Some(head) if head.eq_ignore_ascii_case(old) && old != new => Cow::Owned(format!("{new}{}", &name[old.len()..])),
        _ => Cow::Borrowed(name),
    }
}

/// A switch's name in the new spelling: the old prefix becomes [`PREFIX`] after the rename.
pub fn key(name: &str) -> Cow<'_, str> {
    swap_prefix(name, OLD_PREFIX, PREFIX)
}

/// Whether a value looks like a path: those are kept as they are (a folder may well be called
/// like the old name).
fn path_like(value: &str) -> bool {
    value.contains(['\\', '/', ':'])
}

/// A value with old names in it rewritten: switch names (the A/B switch lists them) and the
/// crates' names in a log filter (`<old>_loader=trace`). Paths are kept.
fn swap_value<'a>(value: &'a str, old_prefix: &str, new_prefix: &str, old_name: &str, new_name: &str) -> Cow<'a, str> {
    if old_prefix == new_prefix || path_like(value) {
        return Cow::Borrowed(value);
    }
    let crates = (format!("{old_name}_"), format!("{new_name}_"));
    if !value.contains(old_prefix) && !value.contains(&crates.0) {
        return Cow::Borrowed(value);
    }
    Cow::Owned(value.replace(old_prefix, new_prefix).replace(&crates.0, &crates.1))
}

/// A value in the new spelling (see [`swap_value`]).
pub fn value(value: &str) -> Cow<'_, str> {
    swap_value(value, OLD_PREFIX, PREFIX, OLD_NAME, NAME)
}

/// The variables to set so that every old name has its new one: `(new name, value)` for each old
/// name whose new name is not set. A new name that is set wins.
fn adoptions(vars: &[(String, String)], old_prefix: &str, new_prefix: &str, old_name: &str, new_name: &str) -> Vec<(String, String)> {
    if old_prefix == new_prefix {
        return Vec::new();
    }
    let set = |n: &str| vars.iter().any(|(k, _)| k.eq_ignore_ascii_case(n));
    vars.iter()
        .filter_map(|(k, v)| {
            let new = swap_prefix(k, old_prefix, new_prefix);
            let Cow::Owned(new) = new else { return None };
            (!set(&new)).then(|| (new, swap_value(v, old_prefix, new_prefix, old_name, new_name).into_owned()))
        })
        .collect()
}

/// Which home folder to use when none is named: the new `<base>\<new_name>` if it exists, else
/// the old `<base>\<old_name>` if that exists (the player's settings, saves and caches), else the
/// new one, made later by whoever writes to it.
fn home_in(base: &Path, old_name: &str, new_name: &str) -> PathBuf {
    let new = base.join(new_name);
    let old = base.join(old_name);
    if old_name != new_name && !new.is_dir() && old.is_dir() { old } else { new }
}

/// The settings file's text with old names rewritten, line by line: `NAME=value` lines get the new
/// prefix and their values [`value`]'s rewriting; comments and other lines are kept.
fn settings_text(text: &str, old_prefix: &str, new_prefix: &str, old_name: &str, new_name: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let body = line.trim_end_matches(['\r', '\n']);
        let end = &line[body.len()..];
        match body.split_once('=') {
            Some((k, v)) if !body.trim_start().starts_with('#') => {
                out.push_str(&swap_prefix(k.trim(), old_prefix, new_prefix));
                out.push('=');
                out.push_str(&swap_value(v.trim(), old_prefix, new_prefix, old_name, new_name));
            }
            _ => out.push_str(body),
        }
        out.push_str(end);
    }
    out
}

/// In `home`: the old settings file copied to the new name, rewritten, when only the old one
/// exists. The old file is left where it is (an older build still reads it).
fn settings_in(home: &Path, old_prefix: &str, new_prefix: &str, old_name: &str, new_name: &str) -> std::io::Result<bool> {
    let new = home.join(format!("{new_name}-settings.txt"));
    let old = home.join(format!("{old_name}-settings.txt"));
    if old_name == new_name || new.exists() || !old.is_file() {
        return Ok(false);
    }
    let text = std::fs::read_to_string(&old)?;
    std::fs::write(&new, settings_text(&text, old_prefix, new_prefix, old_name, new_name))?;
    Ok(true)
}

/// `path`, or the same file under the old name when only that one exists (a `arden.toml` kept
/// from before the rename). Before the rename: `path`.
pub fn existing(path: &Path) -> PathBuf {
    existing_in(path, OLD_NAME, NAME)
}

fn existing_in(path: &Path, old_name: &str, new_name: &str) -> PathBuf {
    let old = path.file_name().and_then(|n| n.to_str()).filter(|n| n.contains(new_name)).map(|n| path.with_file_name(n.replace(new_name, old_name)));
    match old {
        Some(old) if old_name != new_name && !path.exists() && old.is_file() => old,
        _ => path.to_path_buf(),
    }
}

/// What [`adopt`] did, for the start to say.
#[derive(Debug, Default)]
pub struct Adopted {
    /// Old switch names given their new name.
    pub names: Vec<String>,
    /// The old home folder, used because the new one does not exist.
    pub home: Option<PathBuf>,
    /// The old settings file, copied to the new name.
    pub settings: Option<PathBuf>,
}

impl Adopted {
    /// One line for the console, or `None` when nothing old was found.
    pub fn notice(&self) -> Option<String> {
        let mut parts = Vec::new();
        if !self.names.is_empty() {
            parts.push(format!("{} setting(s) under the old prefix {OLD_PREFIX} read as {PREFIX} (rename them: {})", self.names.len(), self.names.join(" ")));
        }
        if let Some(home) = &self.home {
            parts.push(format!("the old folder {} is used", home.display()));
        }
        if let Some(file) = &self.settings {
            parts.push(format!("the settings of {} were copied to {}", file.display(), settings_file_name()));
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }
}

/// Gives the old names their new ones: to be called first in `main`, before any thread starts and
/// any switch is read. Does nothing before the rename.
pub fn adopt() -> Adopted {
    let mut done = Adopted::default();
    if !renamed() {
        return done;
    }
    let vars: Vec<(String, String)> =
        std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?))).collect();
    for (k, v) in adoptions(&vars, OLD_PREFIX, PREFIX, OLD_NAME, NAME) {
        // SAFETY: called first in `main`, while this process has no other thread.
        unsafe { std::env::set_var(&k, v) };
        done.names.push(swap_prefix(&k, PREFIX, OLD_PREFIX).into_owned());
    }
    let home_var = format!("{PREFIX}HOME");
    let home = match std::env::var_os(&home_var).filter(|v| !v.is_empty()) {
        Some(home) => Some(PathBuf::from(home)),
        None => std::env::var_os("LOCALAPPDATA").map(|base| {
            let home = home_in(Path::new(&base), OLD_NAME, NAME);
            if home.ends_with(OLD_NAME) {
                // SAFETY: as above.
                unsafe { std::env::set_var(&home_var, &home) };
                done.home = Some(home.clone());
            }
            home
        }),
    };
    if let Some(home) = home
        && let Ok(true) = settings_in(&home, OLD_PREFIX, PREFIX, OLD_NAME, NAME)
    {
        done.settings = Some(home.join(format!("{OLD_NAME}-settings.txt")));
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn the_names_of_this_build() {
        assert_eq!(renamed(), PREFIX != OLD_PREFIX);
        assert_eq!(key(&format!("{OLD_PREFIX}X")), format!("{PREFIX}X"));
        assert_eq!(value(&format!("{OLD_PREFIX}A")), format!("{PREFIX}A"));
        if !renamed() {
            assert!(adoptions(&vars(&[(&format!("{OLD_PREFIX}X"), "1")]), OLD_PREFIX, PREFIX, OLD_NAME, NAME).is_empty());
            // (After the rename `adopt` would change this process's environment: not called.)
            assert!(adopt().notice().is_none());
        }
    }

    #[test]
    fn old_names_get_new_ones_and_new_ones_win() {
        let got = adoptions(
            &vars(&[("OLD_X", "1"), ("old_y", "2"), ("OLD_Z", "3"), ("NEW_Z", "9"), ("PATH", "C:\\")]),
            "OLD_",
            "NEW_",
            "old",
            "new",
        );
        assert_eq!(got, vars(&[("NEW_X", "1"), ("NEW_y", "2")]));
    }

    #[test]
    fn values_naming_switches_or_crates_follow_paths_do_not() {
        let v = |s| swap_value(s, "OLD_", "NEW_", "old", "new").into_owned();
        assert_eq!(v("OLD_A,OLD_B"), "NEW_A,NEW_B");
        assert_eq!(v("old_loader=trace,info"), "new_loader=trace,info");
        assert_eq!(v(r"E:\OLD_DATA\old_cache"), r"E:\OLD_DATA\old_cache");
        assert_eq!(v("1"), "1");
    }

    #[test]
    fn the_old_home_is_used_until_a_new_one_exists() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(home_in(tmp.path(), "old", "new"), tmp.path().join("new"));
        std::fs::create_dir(tmp.path().join("old")).unwrap();
        assert_eq!(home_in(tmp.path(), "old", "new"), tmp.path().join("old"));
        std::fs::create_dir(tmp.path().join("new")).unwrap();
        assert_eq!(home_in(tmp.path(), "old", "new"), tmp.path().join("new"));
    }

    #[test]
    fn a_file_under_the_old_name_is_used_until_the_new_one_exists() {
        let tmp = tempfile::tempdir().unwrap();
        let new = tmp.path().join("new.toml");
        assert_eq!(existing_in(&new, "old", "new"), new);
        std::fs::write(tmp.path().join("old.toml"), "").unwrap();
        assert_eq!(existing_in(&new, "old", "new"), tmp.path().join("old.toml"));
        std::fs::write(&new, "").unwrap();
        assert_eq!(existing_in(&new, "old", "new"), new);
        assert_eq!(existing(&new), new);
    }

    #[test]
    fn the_settings_file_is_copied_once_with_new_names() {
        let tmp = tempfile::tempdir().unwrap();
        let old = tmp.path().join("old-settings.txt");
        std::fs::write(&old, "# saved by F1\r\nOLD_MENU_RES=4k\r\nOLD_AB = OLD_A\nOLD_CACHE_DIR=D:\\old\\cache\n").unwrap();
        assert!(settings_in(tmp.path(), "OLD_", "NEW_", "old", "new").unwrap());
        let new = std::fs::read_to_string(tmp.path().join("new-settings.txt")).unwrap();
        assert_eq!(new, "# saved by F1\r\nNEW_MENU_RES=4k\r\nNEW_AB=NEW_A\nNEW_CACHE_DIR=D:\\old\\cache\n");
        assert!(old.is_file(), "the old file stays for older builds");
        std::fs::write(&old, "OLD_MENU_RES=1080p\n").unwrap();
        assert!(!settings_in(tmp.path(), "OLD_", "NEW_", "old", "new").unwrap(), "only once");
    }
}

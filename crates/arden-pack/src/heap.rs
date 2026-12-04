//! `[heap_hooks]`: the places of a title's stores into its shader-visible
//! view heap, for `arden_loader::heap_sites` (`ARDEN_HEAP_HOOKS=1`).
//!
//! A site is a window of the image (place, length, BLAKE3-64), where the
//! patched span starts in it, whether the flags it leaves are read after it,
//! the title's TLS-array loads in the window (by index into `tls`), and a
//! recipe (by index into `recipes`): the span's instructions, written as
//! words of our own, one per instruction:
//!
//! - `p<n>`: `n` bytes left as they are (they must not depend on where they are);
//! - `q<n>.<d>`: `n` bytes whose 4 bytes at `d` are a displacement from the
//!   instruction's end (moved to point where they pointed);
//! - `s<n><note>`: a store of `n` bytes that is hooked; the note says what
//!   it wrote: `r` a descriptor record, `o` other bytes (the frame
//!   allocator's own lists), `f` a slot given back to the pool, `l` a link
//!   of a pool's free list (the store becomes a call).
//!
//! The pool hooks' places (`pool`) are the same kind of rows, plus the
//! copy's call and the switch table whose entries are made to point at the
//! stubs.

use serde::Deserialize;

/// What a hooked store says of what it wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Note {
    Record,
    Other,
    Freed,
    Link,
}

/// One instruction of a recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Plain(u16),
    Relative(u16, u16),
    Store(u16, Note),
}

impl Step {
    pub fn bytes(self) -> u16 {
        match self {
            Step::Plain(n) | Step::Relative(n, _) | Step::Store(n, _) => n,
        }
    }

    fn parse(word: &str) -> Option<Step> {
        let (kind, rest) = word.split_at_checked(1)?;
        match kind {
            "p" => Some(Step::Plain(rest.parse().ok()?)),
            "q" => {
                let (n, d) = rest.split_once('.')?;
                Some(Step::Relative(n.parse().ok()?, d.parse().ok()?))
            }
            "s" => {
                let (n, note) = rest.split_at_checked(rest.len().checked_sub(1)?)?;
                let note = match note {
                    "r" => Note::Record,
                    "o" => Note::Other,
                    "f" => Note::Freed,
                    "l" => Note::Link,
                    _ => return None,
                };
                Some(Step::Store(n.parse().ok()?, note))
            }
            _ => None,
        }
    }

    /// The word of a step (the inverse of the parse).
    pub fn word(self) -> String {
        match self {
            Step::Plain(n) => format!("p{n}"),
            Step::Relative(n, d) => format!("q{n}.{d}"),
            Step::Store(n, note) => format!(
                "s{n}{}",
                match note {
                    Note::Record => 'r',
                    Note::Other => 'o',
                    Note::Freed => 'f',
                    Note::Link => 'l',
                }
            ),
        }
    }
}

/// A recipe's words, read.
pub fn recipe(text: &str) -> Option<Vec<Step>> {
    let steps: Option<Vec<Step>> = text.split_whitespace().map(Step::parse).collect();
    steps.filter(|s| !s.is_empty() && s.iter().all(|s| s.bytes() > 0))
}

fn default_name() -> String {
    "frame user".into()
}

/// A site's row.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Site {
    #[serde(default = "default_name")]
    pub name: String,
    /// The window's place in the image.
    pub at: u32,
    pub len: u16,
    /// The window's BLAKE3-64, as 16 hex digits.
    pub digest: String,
    /// Index into `recipes`.
    pub recipe: usize,
    /// Where the patched span starts in the window.
    #[serde(default)]
    pub span: u16,
    /// The flags the span leaves are read after it.
    #[serde(default)]
    pub flags: bool,
    /// Index into `tls` (0: the empty list, by convention).
    #[serde(default)]
    pub tls: usize,
}

/// A case of the pool switch: its index in the table and its site.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub index: usize,
    #[serde(flatten)]
    pub site: Site,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pool {
    /// The copy into a fresh slot: its window and the call's offset in it.
    pub copy_at: u32,
    pub copy_len: u16,
    pub copy_digest: String,
    #[serde(default)]
    pub copy_tls: usize,
    pub copy_call: u16,
    pub links: Vec<Site>,
    pub special: Vec<Site>,
    /// The switch's table of offsets: its window.
    pub table_at: u32,
    pub table_len: u16,
    pub table_digest: String,
    pub cases: Vec<Case>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeapHooks {
    pub recipes: Vec<String>,
    /// Lists of the title's TLS-array loads, each `[offset in the window, register]`.
    #[serde(default)]
    pub tls: Vec<Vec<[u16; 2]>>,
    pub sites: Vec<Site>,
    #[serde(default)]
    pub pool: Option<Pool>,
    /// For the loader's tests over the title's own windows (`ARDEN_HEAP_WINDOWS`, a private
    /// copy): the windows whose spans the harness runs as generated sites, and ...
    #[serde(default)]
    pub tested: Vec<u32>,
    /// ... the registers a span's addresses are made of, by window.
    #[serde(default)]
    pub setup: Vec<Setup>,
}

/// A window's registers for the loader's harness: `[register, kind, value]`, kind 1 an offset
/// into the test's title memory, 2 into memory of its own beside it, 0 a value.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Setup {
    pub at: u32,
    pub regs: Vec<[u32; 3]>,
}

impl HeapHooks {
    pub(crate) fn check(&self) -> Result<(), String> {
        for (i, r) in self.recipes.iter().enumerate() {
            recipe(r).ok_or_else(|| format!("heap_hooks recipe {i} ({r}) is not a recipe"))?;
        }
        let rows = self.sites.iter().chain(self.pool.iter().flat_map(|p| p.links.iter().chain(&p.special).chain(p.cases.iter().map(|c| &c.site))));
        for s in rows {
            if s.recipe >= self.recipes.len() || (s.tls != 0 && s.tls >= self.tls.len()) {
                return Err(format!("heap_hooks site {:#x}: recipe {} or tls list {} is not in the pack", s.at, s.recipe, s.tls));
            }
            short(&s.digest).ok_or_else(|| format!("heap_hooks site {:#x}: digest {} is not 16 hex digits", s.at, s.digest))?;
        }
        if let Some(p) = &self.pool {
            short(&p.copy_digest).ok_or("heap_hooks pool copy digest is not 16 hex digits")?;
            short(&p.table_digest).ok_or("heap_hooks pool table digest is not 16 hex digits")?;
        }
        Ok(())
    }

    /// The recipe of a row, read (checked when the pack was).
    pub fn steps(&self, site: &Site) -> Vec<Step> {
        self.recipes.get(site.recipe).and_then(|r| recipe(r)).unwrap_or_default()
    }

    /// The TLS list of a row (`[offset, register]`).
    pub fn tls_of(&self, index: usize) -> &[[u16; 2]] {
        self.tls.get(index).map_or(&[], Vec::as_slice)
    }
}

/// A BLAKE3-64 written as 16 hex digits.
pub fn short(text: &str) -> Option<u64> {
    let text = text.trim().trim_start_matches("0x");
    (text.len() == 16).then(|| u64::from_str_radix(text, 16).ok()).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipes_read_and_write_back() {
        let text = "s5r p4 q7.3 s3o s4f s2l";
        let steps = recipe(text).unwrap();
        assert_eq!(
            steps,
            [
                Step::Store(5, Note::Record),
                Step::Plain(4),
                Step::Relative(7, 3),
                Step::Store(3, Note::Other),
                Step::Store(4, Note::Freed),
                Step::Store(2, Note::Link)
            ]
        );
        assert_eq!(steps.iter().map(|s| s.word()).collect::<Vec<_>>().join(" "), text);
        for bad in ["", "x4", "s5", "s5z", "q7", "p0", "p"] {
            assert!(recipe(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn rows_must_name_what_the_pack_has() {
        let hooks = |recipe: usize, tls: usize| HeapHooks {
            recipes: vec!["s5r".into()],
            tls: vec![vec![], vec![[4, 0]]],
            sites: vec![Site { name: "n".into(), at: 1, len: 9, digest: "00000000000000ff".into(), recipe, span: 0, flags: false, tls }],
            pool: None,
            tested: Vec::new(),
            setup: Vec::new(),
        };
        assert!(hooks(0, 1).check().is_ok());
        assert!(hooks(1, 0).check().is_err());
        assert!(hooks(0, 2).check().is_err());
        assert_eq!(hooks(0, 1).tls_of(1), [[4, 0]]);
    }
}

//! A wave-wide allocation in a list made one slot per lane, for a program
//! of 64 lanes run on a 32-lane card, where a title pack names the program
//! and the places (`ARDEN_LANE_APPEND`).
//!
//! The case it was made for: a compute program that appends to two tile
//! lists, each class of lanes selected by its incoming EXEC mask, with one
//! counter bump for the whole wave and an index reversal that hands each
//! lane its slot. Split into two 32-lane halves, both halves took the same
//! wave-wide slot range and wrote over each other's tiles. The rewrite keeps
//! the masks, the counters, every address, atomic and wait, the branch
//! targets and the index reversal where they are, and has each lane reserve
//! one slot of its own: the `v_mov_b32` of the unit (inline constant 0)
//! becomes inline constant 1 (its low bit), followed by the kept
//! instructions, and the rest of the wave-wide block becomes NOPs.
//!
//! The switch, one entry per program, entries split by `;`, fields by `/`:
//!
//! ```text
//! <container digest, 32 hex>/<FNV-1a 64 of its code, 16 hex>/<code bytes>/<unit move at>/<a NOP at>/<block>=<kept>+<kept>.../<block>=...
//! ```
//!
//! Places are hex byte offsets into the program's code, a block or kept run
//! as `start-end`. The program's code must have that length and hash: any
//! other is refused (`ShaderError::Malformed`), not rewritten. An entry that
//! does not read is left out, with a warning. Unset or `0`: none. Being a
//! translator switch, it is in the shader cache's key.

use std::ops::Range;
use std::sync::OnceLock;

use crate::ShaderError;
use crate::native::{HwStage, NativeProgram};

/// One program's rewrite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Entry {
    pub container: [u8; 16],
    fnv: u64,
    len: usize,
    unit_move: usize,
    nop: usize,
    blocks: Vec<(Range<usize>, Vec<Range<usize>>)>,
}

fn range(text: &str) -> Option<Range<usize>> {
    let (a, b) = text.split_once('-')?;
    let (a, b) = (usize::from_str_radix(a.trim(), 16).ok()?, usize::from_str_radix(b.trim(), 16).ok()?);
    (a < b && a % 4 == 0 && b % 4 == 0).then_some(a..b)
}

fn parse_entry(text: &str) -> Option<Entry> {
    let mut f = text.trim().split('/');
    let digest = f.next()?.trim();
    if digest.len() != 32 {
        return None;
    }
    let mut container = [0u8; 16];
    for (i, b) in container.iter_mut().enumerate() {
        *b = u8::from_str_radix(digest.get(i * 2..i * 2 + 2)?, 16).ok()?;
    }
    let fnv = u64::from_str_radix(f.next()?.trim(), 16).ok()?;
    let len: usize = f.next()?.trim().parse().ok()?;
    let unit_move = usize::from_str_radix(f.next()?.trim(), 16).ok()?;
    let nop = usize::from_str_radix(f.next()?.trim(), 16).ok()?;
    let mut blocks = Vec::new();
    for block in f {
        let (body, kept) = block.split_once('=')?;
        let body = range(body)?;
        let kept: Vec<Range<usize>> = kept.split('+').map(range).collect::<Option<_>>()?;
        let kept_len: usize = kept.iter().map(|r| r.len()).sum();
        // Every kept run inside the block, and room for the unit move before them.
        if kept.iter().any(|r| r.start < body.start || r.end > body.end) || kept_len + 4 > body.len() {
            return None;
        }
        blocks.push((body, kept));
    }
    let inside = |r: &Range<usize>| r.end <= len;
    let ok = !blocks.is_empty()
        && unit_move % 4 == 0
        && nop % 4 == 0
        && unit_move + 4 <= len
        && nop + 4 <= len
        && blocks.iter().all(|(b, _)| inside(b));
    ok.then_some(Entry { container, fnv, len, unit_move, nop, blocks })
}

/// The entries of `value` and the ones that did not read.
pub(super) fn parse(value: Option<&str>) -> (Vec<Entry>, Vec<String>) {
    let (mut entries, mut bad) = (Vec::new(), Vec::new());
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty() && *v != "0") else {
        return (entries, bad);
    };
    for text in value.split(';').map(str::trim).filter(|t| !t.is_empty()) {
        match parse_entry(text) {
            Some(e) => entries.push(e),
            None => bad.push(text.to_owned()),
        }
    }
    (entries, bad)
}

/// `ARDEN_LANE_APPEND`'s entries, read once.
pub(super) fn entries() -> &'static [Entry] {
    static ENTRIES: OnceLock<Vec<Entry>> = OnceLock::new();
    ENTRIES.get_or_init(|| {
        let (entries, bad) = parse(std::env::var("ARDEN_LANE_APPEND").ok().as_deref());
        if !bad.is_empty() {
            eprintln!("ARDEN_LANE_APPEND: entries that do not read are left out: {bad:?}");
        }
        entries
    })
}

fn fnv1a(code: &[u8]) -> u64 {
    code.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3))
}

/// Rewrites `native` as `entry` says, once its code is the one named.
pub(super) fn rewrite(entry: &Entry, native: &mut NativeProgram) -> Result<(), ShaderError> {
    if native.stage != HwStage::Cs || !native.wave64 || native.code.len() != entry.len {
        return Err(ShaderError::Malformed("unexpected program for ARDEN_LANE_APPEND"));
    }
    if fnv1a(&native.code) != entry.fnv {
        return Err(ShaderError::Malformed("unexpected program body for ARDEN_LANE_APPEND"));
    }
    let code = &mut native.code;
    let mut unit_move: [u8; 4] = code[entry.unit_move..entry.unit_move + 4].try_into().unwrap_or_default();
    unit_move[0] |= 1;
    let nop: [u8; 4] = code[entry.nop..entry.nop + 4].try_into().unwrap_or_default();
    for (body, kept) in &entry.blocks {
        inline_append(code, body.clone(), unit_move, nop, kept);
    }
    Ok(())
}

fn inline_append(code: &mut [u8], body: Range<usize>, unit_move: [u8; 4], nop: [u8; 4], kept: &[Range<usize>]) {
    let mut append = Vec::with_capacity(body.len());
    append.extend_from_slice(&unit_move);
    for range in kept {
        append.extend_from_slice(&code[range.clone()]);
    }
    let written = append.len();
    let body = &mut code[body];
    body[..written].copy_from_slice(&append);
    for slot in body[written..].chunks_exact_mut(4) {
        slot.copy_from_slice(&nop);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: &str = "000102030405060708090a0b0c0d0e0f/0123456789abcdef/64/4/8/10-20=18-1c";

    #[test]
    #[allow(clippy::single_range_in_vec_init, reason = "a block with one kept run")]
    fn entries_read_and_bad_ones_are_named() {
        let (entries, bad) = parse(Some(&format!("{ONE}; nonsense ;{ONE}/30-34=40-44")));
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].container[15], 0x0f);
        assert_eq!((entries[0].fnv, entries[0].len, entries[0].unit_move, entries[0].nop), (0x0123_4567_89ab_cdef, 64, 4, 8));
        assert_eq!(entries[0].blocks, vec![(0x10..0x20, vec![0x18..0x1c])]);
        // A kept run outside its block, and a word that is not an entry.
        assert_eq!(bad.len(), 2);
        assert_eq!(parse(Some("0")), (vec![], vec![]));
        assert_eq!(parse(None), (vec![], vec![]));
    }

    /// The block becomes the unit move (made 1), the kept words, then NOPs.
    #[test]
    #[allow(clippy::single_range_in_vec_init, reason = "a block with one kept run")]
    fn a_block_is_rewritten_in_place() {
        let mut code: Vec<u8> = (0..64u8).collect();
        let mut unit = [4u8, 5, 6, 7];
        unit[0] |= 1;
        inline_append(&mut code, 0x10..0x20, unit, [8, 9, 10, 11], &[0x18..0x1c]);
        assert_eq!(&code[0x10..0x14], &[5, 5, 6, 7]);
        assert_eq!(&code[0x14..0x18], &[0x18, 0x19, 0x1a, 0x1b]);
        assert_eq!(&code[0x18..0x20], &[8, 9, 10, 11, 8, 9, 10, 11]);
        assert_eq!(&code[..0x10], &(0..16u8).collect::<Vec<_>>()[..]);
    }
}

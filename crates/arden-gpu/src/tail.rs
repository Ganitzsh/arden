//! The tail of a host command list: which kinds of commands were recorded
//! into it last, for the report of a list that did not close.
//!
//! Why: one run of nine with light tables (2026-12-01, RX 7900 XTX, the
//! street) ended with "a host command list did not close (0x80070057): a
//! command recorded into it was invalid", after the card had run out of room
//! for textures picked by index; three more attempts, two of them under the
//! debug layer, did not show it again. `Close` says that some command was
//! invalid and not which, and only the debug layer names one. So every build
//! keeps, for each thread, the kinds of the last [`LEN`] commands it recorded,
//! each with the D3D list it went into, and of the last texture copy its
//! subresources and box; the report of a failed `Close` gives those of its
//! list, oldest first ([`of`]).
//!
//! By thread and not by list: a barrier is recorded at one place for all
//! (`crate::barstat::rb`), which is given the D3D list alone, and a note
//! costs two stores into the thread's own memory, with no lock and nothing
//! shared. A list is recorded by the thread that closes it (a list thread
//! translates a title list from its start to its `Close`); what another
//! thread put into it is not in the closing thread's tail, and the report
//! says how many of the tail's commands were other lists'.
//!
//! What is noted: draws, dispatches, mesh dispatches and indirect executions;
//! copies of buffers, of textures (with what was copied, where the place
//! has it at hand) and of whole resources; resolves and clears;
//! barriers; and what a draw binds: pipeline, root signature, heaps, root
//! constants, root views, tables and view records (`crate::light`). Not every
//! place that records a command notes it: those of the title's own commands
//! and of a draw's preparation do (`crate::list`, `crate::draw`,
//! `crate::indirect`, the placed copies, the texture uploads).
//! `ARDEN_LIST_TAIL=0` notes nothing.

use std::cell::Cell;

use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList;
use windows::core::Interface;

/// A kind of command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Kind {
    Draw = 1,
    Indexed,
    Dispatch,
    Mesh,
    Indirect,
    CopyBuffer,
    CopyTexture,
    CopyResource,
    Resolve,
    Clear,
    Barrier,
    Pipeline,
    RootSignature,
    Heaps,
    Constants,
    RootView,
    Table,
    Records,
    Targets,
}

const NAMES: [&str; 20] = [
    "?",
    "draw",
    "indexed",
    "dispatch",
    "mesh",
    "indirect",
    "copy-buffer",
    "copy-texture",
    "copy-resource",
    "resolve",
    "clear",
    "barrier",
    "pipeline",
    "root-signature",
    "heaps",
    "constants",
    "root-view",
    "table",
    "records",
    "targets",
];

/// The commands a thread's tail holds.
const LEN: usize = 32;

thread_local! {
    /// The D3D list (its address, from bit 8 up) and the kind of each of the
    /// last [`LEN`] commands this thread noted, as a ring.
    static TAIL: [Cell<u64>; LEN] = const { [const { Cell::new(0) }; LEN] };
    /// How many this thread noted in all: the ring's next place.
    static NOTED: Cell<u32> = const { Cell::new(0) };
    /// The last texture copy this thread noted: its list, then the
    /// destination's subresource, x, y, the source's subresource, and the
    /// box's width and height (0: all of the source).
    static COPIED: Cell<(usize, [u32; 6])> = const { Cell::new((0, [0; 6])) };
}

/// `ARDEN_LIST_TAIL=0`: nothing is noted.
fn on() -> bool {
    crate::toggled!("ARDEN_LIST_TAIL")
}

/// A command of kind `kind` is recorded into `list`.
#[inline]
pub(crate) fn note(list: &ID3D12GraphicsCommandList, kind: Kind) {
    if !on() {
        return;
    }
    let at = NOTED.get();
    NOTED.set(at.wrapping_add(1));
    TAIL.with(|tail| tail[at as usize % LEN].set((list.as_raw() as u64) << 8 | kind as u64));
}

/// A texture copy is recorded into `list`: to subresource `to` at `(x, y)`,
/// from subresource `from`, `size` its box's width and height (0: all of it).
pub(crate) fn note_copy(list: &ID3D12GraphicsCommandList, to: u32, (x, y): (u32, u32), from: u32, size: (u32, u32)) {
    if !on() {
        return;
    }
    note(list, Kind::CopyTexture);
    COPIED.set((list.as_raw() as usize, [to, x, y, from, size.0, size.1]));
}

/// What this thread's tail says of `list`: the kinds of the commands it
/// noted for it among its last [`LEN`], oldest first, how many of those
/// [`LEN`] went into other lists, and the last texture copy if it was this
/// list's.
pub(crate) fn of(list: &ID3D12GraphicsCommandList) -> String {
    if !on() {
        return "no tail kept (ARDEN_LIST_TAIL=0)".to_owned();
    }
    let tag = (list.as_raw() as u64) << 8;
    let noted = NOTED.get();
    let held = (noted as usize).min(LEN) as u32;
    let (mut kinds, mut others) = (Vec::new(), 0);
    TAIL.with(|tail| {
        for i in noted.wrapping_sub(held)..noted {
            let entry = tail[i as usize % LEN].get();
            if entry & !0xff == tag {
                kinds.push(NAMES.get((entry & 0xff) as usize).copied().unwrap_or(NAMES[0]));
            } else {
                others += 1;
            }
        }
    });
    let mut text = if kinds.is_empty() {
        format!("this thread noted no command of the list among its last {held} ({others} of other lists)")
    } else {
        format!("the last commands this thread noted for it, oldest first: {} ({others} of its last {held} went into other lists)", kinds.join(" "))
    };
    let (copied, [to, x, y, from, w, h]) = COPIED.get();
    if copied == list.as_raw() as usize {
        text.push_str(&format!("; its last texture copy: to subresource {to} at ({x}, {y}) from subresource {from}, {w}x{h} (0: all)"));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names follow the kinds.
    #[test]
    fn every_kind_has_its_name() {
        assert_eq!(NAMES[Kind::Draw as usize], "draw");
        assert_eq!(NAMES[Kind::CopyTexture as usize], "copy-texture");
        assert_eq!(NAMES[Kind::Barrier as usize], "barrier");
        assert_eq!(NAMES[Kind::Records as usize], "records");
        assert_eq!(NAMES[Kind::Targets as usize], "targets");
        assert_eq!(NAMES.len(), Kind::Targets as usize + 1);
    }

    /// A thread's tail holds the last commands it noted, each with its
    /// list: a list's report names its own, oldest first, counts the others,
    /// and gives its last texture copy.
    #[test]
    fn a_lists_tail_is_its_last_commands_on_this_thread() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        if !on() {
            return;
        }
        let (Ok(a), Ok(b)) = (host.new_list(), host.new_list()) else {
            return;
        };
        // (Making the lists may have noted commands of theirs: what follows
        // is told from that by the kinds in a row.)
        note(&a.list, Kind::Pipeline);
        note(&b.list, Kind::Barrier);
        note_copy(&a.list, 3, (16, 32), 1, (64, 0));
        note(&a.list, Kind::Draw);
        let text = of(&a.list);
        assert!(text.contains("pipeline copy-texture draw ("), "{text}");
        assert!(text.ends_with("to subresource 3 at (16, 32) from subresource 1, 64x0 (0: all)"), "{text}");
        let other = of(&b.list);
        assert!(other.contains("barrier (") && !other.contains("texture copy"), "{other}");
        // Only the last of them are held.
        for _ in 0..LEN {
            note(&b.list, Kind::Dispatch);
        }
        assert!(of(&a.list).starts_with("this thread noted no command of the list among its last 32 (32 of other lists)"));
    }
}

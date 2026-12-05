/// Only the read states leave what a list's draws made ready alone.
#[test]
fn a_first_use_only_reads_in_the_read_states() {
    use super::first_use_only_reads;
    for reads in [0x20, 0x40, 0x80, 0xc0, 0x20 | 0xc0] {
        assert!(first_use_only_reads(reads), "{reads:#x}");
    }
    // Common (0), a target, unordered access, depth write, a copy's
    // sides, and a read state with one of them.
    for other in [0, 0x4, 0x8, 0x10, 0x400, 0x800, 0x40 | 0x8, 0x20 | 0x10] {
        assert!(!first_use_only_reads(other), "{other:#x}");
    }
}

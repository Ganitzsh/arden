use super::all_unique_ptrs;

#[test]
fn unique_ptr_check_guards_parallel_prelude_recording() {
    assert!(all_unique_ptrs(&[]));
    assert!(all_unique_ptrs(&[1]));
    assert!(all_unique_ptrs(&[30, 10, 20, 40]));
    assert!(!all_unique_ptrs(&[10, 20, 10, 30]));
}

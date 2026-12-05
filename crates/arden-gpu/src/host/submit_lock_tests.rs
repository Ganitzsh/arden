#[test]
fn a_place_is_named_by_its_file_under_src_and_its_line() {
    let here = std::panic::Location::caller();
    let name = super::place_name(here);
    assert!(name.starts_with("host/submit_lock_tests.rs:"), "{name}");
    assert!(!name.contains('\\'));
}

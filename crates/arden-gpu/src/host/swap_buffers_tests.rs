use super::*;

#[test]
fn fewer_back_buffers_only_without_frame_generation() {
    // Without the switch: always all of them.
    assert_eq!(swap_buffers_for(None, false, false), BUFFERS);
    assert_eq!(swap_buffers_for(None, false, true), BUFFERS);
    // With it: its count while no frame generation is asked for.
    assert_eq!(swap_buffers_for(Some(3), false, false), 3);
    // Frame generation asked for (the menu switched it on): all again.
    assert_eq!(swap_buffers_for(Some(3), false, true), BUFFERS);
    // FidelityFX's frame-generation chain: always all.
    assert_eq!(swap_buffers_for(Some(3), true, false), BUFFERS);
    assert_eq!(SWAP_BUFFERS_NOW.load(Ordering::Relaxed), BUFFERS);
}

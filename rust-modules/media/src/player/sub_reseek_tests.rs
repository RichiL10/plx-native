//! FORK (RichiL10): the Off -> image-track re-read (`sub_reseek`, `player::reseek_for_image_subtitle`).
//!
//! An image subtitle picked from Off in direct play must not wait for the demux read-ahead (the
//! fork's 96 MiB video queue) to play out: the pick re-reads once from the playhead. Every other
//! pick (text, image -> image, the cold start, a remux, a short read-ahead, the knob off) leaves
//! the demuxer alone. Package 14 keeps the pure decision here; the end-to-end pick is a TV check
//! (0.10 moved the player globals the old arrangement wrote into the Feed backend). Integer arithmetic only (the libm gate in `ci/check-deps.sh`).

use super::*;

/// Track 0 text, tracks 1 and 2 image (the shape of a Blu-ray rip with an SRT added).
const MASK: u64 = 0b110;

#[test]
fn the_decision_is_the_conjunction_of_its_facts() {
    let due = SubReseekFacts {
        knob_on: true,
        direct: true,
        side_reader: false,
        prev_idx: -1,
        new_idx: 2,
        image_mask: MASK,
        read_ahead_ms: Some(SUB_RESEEK_MIN_READ_AHEAD_MS + 1),
        seen_frame: true,
        seeking: false,
    };
    assert!(sub_reseek_due(&due));
    let each_alone_refuses = [
        SubReseekFacts { knob_on: false, ..due },
        SubReseekFacts { direct: false, ..due },
        SubReseekFacts { side_reader: true, ..due },
        SubReseekFacts { prev_idx: 1, ..due },
        SubReseekFacts { new_idx: -1, ..due },
        SubReseekFacts { new_idx: 0, ..due },
        SubReseekFacts { new_idx: 64, ..due },
        SubReseekFacts { read_ahead_ms: None, ..due },
        SubReseekFacts { read_ahead_ms: Some(SUB_RESEEK_MIN_READ_AHEAD_MS), ..due },
        SubReseekFacts { seen_frame: false, ..due },
        SubReseekFacts { seeking: true, ..due },
    ];
    for (i, f) in each_alone_refuses.iter().enumerate() {
        assert!(!sub_reseek_due(f), "case {i}: {f:?}");
    }
}

#[test]
fn the_image_mask_marks_image_tracks_in_file_order() {
    assert_eq!(image_sub_mask([false, true, true]), 0b110);
    assert_eq!(image_sub_mask(std::iter::empty::<bool>()), 0);
    let many = image_sub_mask((0..70).map(|i| i == 63 || i == 65));
    assert_eq!(many, 1u64 << 63, "a track past bit 63 is never marked");
    assert!(is_image_sub_track(63, many));
    assert!(!is_image_sub_track(64, u64::MAX));
    assert!(!is_image_sub_track(-1, u64::MAX));
}

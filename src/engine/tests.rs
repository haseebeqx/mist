//! Engine retry-classification tests.

use super::*;

#[test]
fn batch_scratch_errors_are_retryable_only_for_scratch_reservations() {
    assert!(is_retryable_batch_scratch_error(&anyhow::anyhow!(
            "host memory reserve breached (available=4019585024 extra=375000000 reserves=3221225472) while growing Metal batch scratch"
        )));
    assert!(is_retryable_batch_scratch_error(&anyhow::anyhow!(
        "memory budget exceeded while growing CPU batch scratch"
    )));
    assert!(!is_retryable_batch_scratch_error(&anyhow::anyhow!(
        "MTL KV page alloc failed (655360 bytes at page 12)"
    )));
}

#[test]
fn generation_cancellation_triggers_on_shutdown_or_closed_receiver() {
    let shutdown = AtomicBool::new(false);
    let (tx, rx) = mpsc::unbounded_channel::<GenerateEvent>();
    assert!(!generate::is_cancelled(&tx, &shutdown));

    shutdown.store(true, Ordering::Release);
    assert!(generate::is_cancelled(&tx, &shutdown));

    shutdown.store(false, Ordering::Release);
    assert!(!generate::is_cancelled(&tx, &shutdown));
    drop(rx);
    assert!(generate::is_cancelled(&tx, &shutdown));
}

#[test]
fn prefill_chunks_align_to_radix_boundaries_from_unaligned_ram_skip() {
    let pt = crate::state::HiStatePrefixCache::RADIX_PAGE_TOKENS;
    let skipped = 3 * pt + 427; // e.g. 3,499 from a RAM snapshot
    let total_prefix = 5 * pt + 679; // 5,799

    for chunk_sz in [1024usize, 256, 298] {
        let mut pos = skipped;
        let mut hit_boundaries = Vec::new();
        while pos < total_prefix {
            let take =
                generate::next_prefill_chunk_len(pos, total_prefix - pos, chunk_sz, true, pt);
            assert!(take >= 1 && take <= chunk_sz);
            pos += take;
            if pos.is_multiple_of(pt) {
                hit_boundaries.push(pos);
            }
        }
        assert_eq!(pos, total_prefix);
        assert_eq!(
            hit_boundaries,
            vec![4 * pt, 5 * pt],
            "chunk_sz={chunk_sz} must land on every radix page boundary"
        );
    }

    // Without radix alignment, chunking uses the full chunk_sz directly.
    assert_eq!(
        generate::next_prefill_chunk_len(skipped, total_prefix - skipped, 1024, false, pt),
        1024
    );
}

#[test]
fn compute_radix_prev_key_chains_passed_pages_for_unaligned_skip() {
    let pt = crate::state::HiStatePrefixCache::RADIX_PAGE_TOKENS;
    let tokens: Vec<u32> = (0..(4 * pt) as u32).collect();

    assert_eq!(
        generate::compute_radix_prev_key(&[0u8; 32], &tokens, 500, pt).unwrap(),
        [0u8; 32]
    );
    let aligned = generate::compute_radix_prev_key(&[0u8; 32], &tokens, 3 * pt, pt).unwrap();
    let unaligned =
        generate::compute_radix_prev_key(&[0u8; 32], &tokens, 3 * pt + 427, pt).unwrap();
    assert_eq!(unaligned, aligned);
    assert_ne!(unaligned, [0u8; 32]);
}

#[test]
fn final_radix_boundary_triggers_on_last_aligned_chunk_before_tail() {
    let pt = crate::state::HiStatePrefixCache::RADIX_PAGE_TOKENS;
    // Reproduces the 62,464 -> 85,428 prompt shape: chunks land at 70,656, 78,848, 84,992,
    // followed by a 435-token sub-page tail ending at 85,427.
    let cases = [
        (61 * pt, 85_428usize, 8 * pt, 83 * pt),
        (61 * pt, 83 * pt + 1, 8 * pt, 83 * pt), // exact multiple of pt (no tail)
        (6 * pt + 344, 7 * pt + 32, 8 * pt, 7 * pt), // unaligned skip + tail
        (61 * pt, 85_428usize, 256, 83 * pt),    // sub-page chunk size (CPU / retry)
    ];

    for (skipped, prompt_len, chunk_sz, expected_final_boundary) in cases {
        let rem_len = (prompt_len - 1) - skipped;
        let mut chunk_offset = 0usize;
        let mut saved_pos = (skipped / pt) * pt;
        let mut forced_at = Vec::new();

        while chunk_offset < rem_len {
            let chunk_start = skipped + chunk_offset;
            let take = generate::next_prefill_chunk_len(
                chunk_start,
                rem_len - chunk_offset,
                chunk_sz,
                true,
                pt,
            );
            chunk_offset += take;
            let pos = skipped + chunk_offset;
            let aligned_end = (pos / pt) * pt;
            let force_gdp = generate::is_final_radix_boundary(rem_len - chunk_offset, pt);
            if aligned_end > saved_pos && aligned_end < prompt_len {
                assert_eq!(pos, aligned_end, "radix save must land on exact boundary");
                if force_gdp {
                    forced_at.push(aligned_end);
                }
                saved_pos = aligned_end;
            }
        }
        assert_eq!(saved_pos, expected_final_boundary);
        assert_eq!(
            forced_at,
            vec![expected_final_boundary],
            "force_gdp must trigger on final aligned boundary for skipped={skipped}, prompt_len={prompt_len}, chunk_sz={chunk_sz}"
        );
    }
}

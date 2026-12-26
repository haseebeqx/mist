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

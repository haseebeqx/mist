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

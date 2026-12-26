//! Memory manager accounting, cap, reservation and reclamation unit tests.

use super::*;
use crate::memory::{clear_global, install_global, reserve_transient};
use std::sync::atomic::AtomicU64;

#[test]
fn host_reserve_tiers_allow_small_allocations_above_emergency_floor() {
    let mgr = MemoryManager::new(1000, 0, 0, 0, 0, 0, 0);
    let soft = mgr.host_soft_reserve_bytes();
    let near_soft = HostMemorySnapshot {
        total_ram_bytes: Some(1000),
        available_bytes: Some(soft.saturating_sub(10 * 1024 * 1024)),
        resident_bytes: None,
        pressure_level: Some(0),
        process_footprint_bytes: None,
    };
    // Normal pressure: a tiny allocation below the soft target is allowed as long as the
    // 1 GiB emergency floor remains intact.
    assert!(mgr.host_can_fit(&near_soft, 1_384_448).is_ok());
    // A big allocation that would eat into the emergency floor is rejected.
    assert!(mgr.host_can_fit(&near_soft, soft).is_err());

    let warning = HostMemorySnapshot {
        pressure_level: Some(1),
        process_footprint_bytes: None,
        ..near_soft.clone()
    };
    assert!(mgr.host_can_fit(&warning, 1_384_448).is_ok());
    let warning_low = HostMemorySnapshot {
        available_bytes: Some(mgr.host_reserve_bytes - 1),
        pressure_level: Some(1),
        process_footprint_bytes: None,
        ..near_soft.clone()
    };
    assert!(mgr.host_can_fit(&warning_low, 1).is_err());
    // Regression: warning pressure must not hard-deny ~812 MiB of KV growth while
    // ~2.45 GiB is available and the 1 GiB emergency floor remains intact.
    let observed_warning = HostMemorySnapshot {
        available_bytes: Some(2_447_261_696),
        pressure_level: Some(1),
        process_footprint_bytes: None,
        ..near_soft.clone()
    };
    assert!(mgr.host_can_fit(&observed_warning, 811_991_040).is_ok());

    let critical = HostMemorySnapshot {
        available_bytes: Some(u64::MAX / 2),
        pressure_level: Some(2),
        ..near_soft
    };
    assert!(mgr.host_can_fit(&critical, 1).is_err());
}

#[test]
fn charge_respects_caps_and_limit() {
    let mgr = MemoryManager::new(1000, 0, 300, 400, 100, 100, 100);
    mgr.charge(MemoryAccount::State, 200, "state").unwrap();
    assert_eq!(mgr.account_current(MemoryAccount::State), 200);
    let e = mgr
        .charge(MemoryAccount::State, 600, "too much")
        .unwrap_err();
    assert!(format!("{e:#}").contains("memory budget exceeded"));
    mgr.release(MemoryAccount::State, 100);
    assert_eq!(mgr.account_current(MemoryAccount::State), 100);
}

#[test]
fn growth_reclaims_evictable_caches() {
    let mgr = MemoryManager::new(1000, 0, 300, 400, 100, 100, 100);
    mgr.set_account_current(MemoryAccount::Experts, 400);
    let cached = Arc::new(AtomicU64::new(400));
    let cached_for_hook = Arc::clone(&cached);
    mgr.register_reclaimer(MemoryAccount::Experts, move |need| {
        let cur = cached_for_hook.load(Ordering::Relaxed);
        let freed = cur.min(need);
        cached_for_hook.store(cur - freed, Ordering::Relaxed);
        freed
    });
    // live = 300 weights + 400 experts = 700. Growing state by 350 needs >=50 freed.
    mgr.charge_grow(MemoryAccount::State, 350, "KV growth")
        .unwrap();
    assert_eq!(mgr.account_current(MemoryAccount::State), 350);
    assert!(mgr.account_current(MemoryAccount::Experts) <= 350);
}

#[test]
fn growth_fails_cleanly_when_no_reclaimable_memory() {
    let mgr = MemoryManager::new(1000, 0, 300, 400, 100, 100, 100);
    mgr.charge(MemoryAccount::State, 500, "state").unwrap();
    let err = mgr
        .charge_grow(MemoryAccount::State, 300, "KV page")
        .unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("KV page"), "{msg}");
    assert!(msg.contains("memory budget exceeded"), "{msg}");
    assert!(mgr.denied_reservations() >= 1);
    assert_eq!(mgr.account_current(MemoryAccount::State), 500);
}

#[test]
fn reservations_release_on_drop() {
    let mgr = MemoryManager::new(1000, 0, 300, 300, 100, 100, 100);
    let guard = mgr
        .reserve(ClaimClass::InService, 7, 500, "request")
        .unwrap();
    assert_eq!(mgr.snapshot().reserved_bytes, 500);
    let err = mgr
        .reserve(ClaimClass::InService, 8, 300, "second")
        .unwrap_err();
    assert!(format!("{err:#}").contains("reservation denied"));
    drop(guard);
    assert_eq!(mgr.snapshot().reserved_bytes, 0);
    mgr.reserve(ClaimClass::InService, 8, 300, "second")
        .unwrap();
}

#[test]
fn snapshot_serializes_and_idle_release_clears_caches() {
    let mgr = MemoryManager::new(1000, 0, 0, 500, 0, 0, 0);
    mgr.set_account_current(MemoryAccount::Experts, 400);
    let cached = Arc::new(AtomicU64::new(400));
    let ch = Arc::clone(&cached);
    mgr.register_reclaimer(MemoryAccount::Experts, move |_want| {
        ch.swap(0, Ordering::Relaxed)
    });
    let snap = mgr.snapshot();
    let json = serde_json::to_value(&snap).unwrap();
    assert!(json.get("host").is_some());
    assert!(json.get("device_allocated_bytes").is_some());
    let freed = mgr.release_reclaimable_caches();
    assert_eq!(freed, 400);
    assert_eq!(mgr.account_current(MemoryAccount::Experts), 0);
}

#[test]
fn physical_footprint_is_enforced_even_when_accounting_undercounts() {
    let mgr = MemoryManager::new(1000, 0, 200, 200, 100, 100, 100);
    mgr.charge(MemoryAccount::State, 300, "state").unwrap();
    let host = HostMemorySnapshot {
        total_ram_bytes: Some(1000),
        available_bytes: Some(800),
        resident_bytes: None,
        pressure_level: Some(0),
        process_footprint_bytes: Some(980),
    };
    let st = mgr.inner.lock().unwrap();
    assert!(mgr.fits_total_locked(&st, 100).is_ok());
    assert!(mgr.fits_total_with_host_locked(&st, &host, 100).is_err());
    assert!(mgr.fits_total_with_host_locked(&st, &host, 20).is_ok());
}

#[test]
fn dynamic_account_cap_accounts_for_footprint_and_pressure() {
    let host = |footprint: u64, pressure: u32| HostMemorySnapshot {
        total_ram_bytes: Some(1000),
        available_bytes: None,
        resident_bytes: None,
        pressure_level: Some(pressure),
        process_footprint_bytes: Some(footprint),
    };
    // Normal pressure but real footprint is 900 while logical live is 500:
    // only 300 of the 400 desired expert bytes can fit under the 1000 limit.
    let normal = MemoryManager::account_cap_with_host(1000, 500, 200, 0, &host(900, 0), 400);
    assert_eq!(normal, 300);
    // Warning sheds to 85% of total budget; critical sheds to 65%.
    let warning = MemoryManager::account_cap_with_host(1000, 700, 200, 0, &host(700, 1), 400);
    assert_eq!(warning, 350);
    let critical = MemoryManager::account_cap_with_host(1000, 700, 200, 0, &host(700, 2), 400);
    assert_eq!(critical, 150);
}

#[test]
fn transient_guard_accounts_and_releases() {
    let _lock = GLOBAL_TEST_LOCK.lock().unwrap();
    let mgr = MemoryManager::new(1000, 0, 300, 300, 100, 100, 100);
    install_global(Arc::clone(&mgr));
    {
        let g = reserve_transient(200, "scratch").unwrap();
        assert_eq!(g.bytes(), 200);
        assert_eq!(mgr.account_current(MemoryAccount::Transient), 200);
        assert_eq!(mgr.snapshot().claims.len(), 1);
    }
    assert_eq!(mgr.account_current(MemoryAccount::Transient), 0);
    assert_eq!(mgr.snapshot().claims.len(), 0);
    clear_global();
}

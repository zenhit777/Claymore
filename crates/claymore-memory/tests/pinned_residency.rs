use claymore_core::MemoryTier;
use claymore_memory::{Allocation, EvictionPolicy, MemoryBudgets, MemoryError, MemoryOrchestrator};

fn budgets() -> MemoryBudgets {
    MemoryBudgets {
        vram_soft_bytes: 10,
        vram_hard_bytes: 16,
        host_bytes: 32,
        pinned_host_bytes: 8,
        expert_cache_target_bytes: 4,
        expert_cache_max_bytes: 10,
    }
}

fn allocation(id: &str, bytes: u64, expert: bool) -> Allocation {
    Allocation {
        id: id.to_owned(),
        tier: MemoryTier::Vram,
        bytes,
        last_used_tick: 1,
        hit_count: 0,
        safe_after_tick: 1,
        expert,
    }
}

#[test]
fn pinned_resident_is_never_selected_for_general_vram_eviction() {
    let mut memory = MemoryOrchestrator::new(budgets(), EvictionPolicy::Lru).unwrap();
    memory
        .record_allocation(allocation("expert", 6, true))
        .unwrap();
    memory
        .record_allocation(allocation("activation", 4, false))
        .unwrap();
    memory.touch("expert", 1).unwrap();
    memory.touch("activation", 2).unwrap();
    memory.pin_allocation("expert").unwrap();

    let plan = memory.plan_admission(MemoryTier::Vram, 4, 10).unwrap();
    assert_eq!(plan.evict_ids, vec!["activation".to_owned()]);
}

#[test]
fn pinned_resident_is_never_selected_for_expert_cache_eviction() {
    let mut memory = MemoryOrchestrator::new(budgets(), EvictionPolicy::Lru).unwrap();
    memory
        .record_allocation(allocation("expert-a", 6, true))
        .unwrap();
    memory
        .record_allocation(allocation("expert-b", 4, true))
        .unwrap();
    memory.touch("expert-a", 1).unwrap();
    memory.touch("expert-b", 2).unwrap();
    memory.pin_allocation("expert-a").unwrap();

    let plan = memory.plan_expert_vram_admission(4, 10).unwrap();
    assert_eq!(plan.evict_ids, vec!["expert-b".to_owned()]);
}

#[test]
fn pinned_resident_cannot_be_confirmed_as_evicted() {
    let mut memory = MemoryOrchestrator::new(budgets(), EvictionPolicy::Lru).unwrap();
    memory
        .record_allocation(allocation("expert", 6, true))
        .unwrap();
    memory.pin_allocation("expert").unwrap();

    assert_eq!(
        memory.confirm_eviction("expert", 10),
        Err(MemoryError::AllocationBusy("expert".to_owned()))
    );
    assert!(memory.is_pinned("expert"));
    assert!(memory.allocation("expert").is_some());
}

#[test]
fn explicit_owner_release_clears_pin_only_after_release_confirmation() {
    let mut memory = MemoryOrchestrator::new(budgets(), EvictionPolicy::Lru).unwrap();
    memory
        .record_allocation(allocation("expert", 6, true))
        .unwrap();
    memory.pin_allocation("expert").unwrap();

    let released = memory.confirm_owner_release("expert", 10).unwrap();
    assert_eq!(released.id, "expert");
    assert!(memory.allocation("expert").is_none());
    assert!(!memory.is_pinned("expert"));
}

#[test]
fn unpin_makes_a_resident_eligible_for_eviction_again() {
    let mut memory = MemoryOrchestrator::new(budgets(), EvictionPolicy::Lru).unwrap();
    memory
        .record_allocation(allocation("expert", 6, true))
        .unwrap();
    memory.pin_allocation("expert").unwrap();
    memory.unpin_allocation("expert").unwrap();

    let plan = memory.plan_admission(MemoryTier::Vram, 6, 10).unwrap();
    assert_eq!(plan.evict_ids, vec!["expert".to_owned()]);
}

#[test]
fn pinning_unknown_allocation_is_a_typed_error() {
    let mut memory = MemoryOrchestrator::new(budgets(), EvictionPolicy::Lru).unwrap();
    assert_eq!(
        memory.pin_allocation("missing"),
        Err(MemoryError::AllocationNotFound("missing".to_owned()))
    );
}

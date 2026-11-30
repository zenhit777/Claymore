//! CPU Clover generation host for issue #61.
//!
//! This crate is a **CPU application-level host** that composes the real
//! Clover generation strategy (`claymore-model-clover`), the request/task
//! orchestration of `claymore-runtime::ScheduledRuntime`, an explicit
//! scheduler↔executor adapter ([`adapter::CloverSessionAdapter`]), the
//! generation loop and the bounded session lifecycle delivered in #36. It is
//! exercised end-to-end only on CPU against a synthetic tiny checkpoint:
//!
//! * it is **not** a serving stack — no request queue policy, no HTTP/RPC, no
//!   multi-process lifecycle;
//! * it is **not** validated for long-running operation, and it makes **no**
//!   claim of production-validated retention (C6);
//! * it never enables a GPU/VRAM/CUDA path and never requires a real
//!   checkpoint.
//!
//! The host respects the normative host contract of
//! `docs/audits/issue36-diffusion-session-retention-2026-11-29.md` §J.5:
//!
//! * **C1** — the only reclaim path is
//!   `ScheduledRuntime::retire_diffusion_session` (exposed as
//!   [`host::CloverGenerationHost::retire`]). The batch
//!   `reclaim_diffusion_sessions()` is never called from the host loop; it is
//!   legal only in tests to assert that it has nothing left to purge.
//! * **C2** — the per-session order is enforced: termination → terminal
//!   notification delivered (`on_session_end` on the owning adapter
//!   instance) → result retrieved/consumed
//!   ([`host::CloverGenerationHost::consume`]) → reclamation.
//! * **C3** — the live bound `retained_diffusion_sessions() <=
//!   sessions_en_attente` and `retained_diffusion_tasks() <=
//!   sessions_en_attente × plan steps` are measured by
//!   [`host::CloverGenerationHost::assert_bounded`], and both counters
//!   return to zero after a full drain.
//! * **C4** — when a retirement reports `reclaimed == false`, the host keeps
//!   the returned result, drives the OWNING executor
//!   (`run_diffusion_one`; an `Idle` poll flushes the deferred terminal
//!   notification) and retires again until `reclaimed == true`. The retry
//!   loop lives in [`adapter::CloverSessionAdapter::retire`] and the batch
//!   purge is never used as a workaround.
//! * **C5** — both cancellation paths are exposed:
//!   [`host::CloverGenerationHost::cancel`] carries the owning adapter
//!   (synchronous notification, following retire reclaims immediately) and
//!   [`host::CloverGenerationHost::cancel_without_executor`] defers the
//!   notification (following retire returns `reclaimed: false` until the
//!   owner is driven). The adapter-carrying path is used whenever the
//!   adapter is reachable.
//! * **C6** — nothing in this crate claims serving, long-running, or
//!   production-validated retention.

pub mod adapter;
pub mod host;
pub mod strategy;

pub use adapter::{CloverSessionAdapter, HostSessionId, QueueFailure, RetireOutcome};
pub use host::{CloverGenerationHost, CloverHostMetrics, MAX_NOTIFICATION_DELIVERY_ATTEMPTS};
pub use strategy::{CloverAdmissionSummary, CloverRequestStrategy};

use claymore_memory::DeviceMemoryError;
use claymore_model_clover::{
    CloverCheckpointError, CloverExecutorError, CloverExpertCacheError, CloverExpertScheduleError,
    CloverGraphError,
};
use claymore_runtime::{DiffusionError, ScheduledRuntimeError};
use claymore_scheduler::{SchedulerError, TaskId};
use thiserror::Error;

/// Typed failure of the Clover generation host.
#[derive(Debug, Error)]
pub enum CloverHostError {
    #[error(transparent)]
    Runtime(#[from] ScheduledRuntimeError),
    #[error(transparent)]
    Scheduler(#[from] SchedulerError),
    #[error(transparent)]
    Schedule(#[from] CloverExpertScheduleError),
    #[error(transparent)]
    Cache(#[from] CloverExpertCacheError),
    #[error(transparent)]
    Executor(#[from] CloverExecutorError),
    #[error(transparent)]
    Graph(#[from] CloverGraphError),
    #[error(transparent)]
    Checkpoint(#[from] CloverCheckpointError),
    #[error(transparent)]
    Memory(#[from] DeviceMemoryError),
    #[error("queue task {0:?} is not owned by this host adapter")]
    UnknownQueueTask(TaskId),
    #[error("host session {0:?} is unknown (already retired or never submitted)")]
    UnknownSession(HostSessionId),
    #[error("host session {session:?} is not terminal yet (state {state:?})")]
    NotTerminal {
        session: HostSessionId,
        state: claymore_runtime::DiffusionSessionState,
    },
    #[error("host session {0:?} result was not consumed; call consume() before retire()")]
    ResultNotConsumed(HostSessionId),
    #[error(
        "host session {session:?} still owes its terminal notification; drive the owner \
         (advance_session / cancel) before consuming the result"
    )]
    TerminalNotificationPending { session: HostSessionId },
    #[error("invalid request payload: {0}")]
    Payload(String),
    #[error("retirement of host session {session:?} made {attempts} attempts without reclaim")]
    RetireExhausted {
        session: HostSessionId,
        attempts: usize,
    },
}

impl From<DiffusionError> for CloverHostError {
    fn from(error: DiffusionError) -> Self {
        CloverHostError::Runtime(ScheduledRuntimeError::Diffusion(error))
    }
}

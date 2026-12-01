//! Deterministic, thread-affine task scheduling primitives for Claymore.
//!
//! The scheduler owns task state and dependency ordering only. It does not
//! spawn workers, call CUDA, allocate memory, or execute task closures. The
//! thread that constructs it is the owner thread; the `Rc` marker deliberately
//! keeps the scheduler `!Send + !Sync`. A future CUDA executor must drain the
//! transfer queue on the CUDA context's owner thread and report completion only
//! after the backend confirms it.
//!
//! Compute, transfer, and prefetch tasks share one dependency graph but have
//! separate ready queues (selected through `start_next`). Ordering within a
//! queue is priority-descending and FIFO for equal priorities.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::rc::Rc;
use thiserror::Error;

/// Opaque monotonically allocated identifier for one scheduled task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TaskId(u64);

impl TaskId {
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Queue to which a task is dispatched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskKind {
    Compute,
    Transfer,
    Prefetch,
}

/// Higher-priority ready tasks are selected first; equal priorities are FIFO.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TaskPriority {
    Low,
    Normal,
    High,
}

/// Scheduler-owned lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    Blocked,
    Ready,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl TaskState {
    const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

/// Description submitted to the scheduler. Dependencies must already exist,
/// which makes the graph acyclic by construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskSpec {
    pub kind: TaskKind,
    pub priority: TaskPriority,
    pub dependencies: Vec<TaskId>,
}

impl TaskSpec {
    pub fn new(kind: TaskKind) -> Self {
        Self {
            kind,
            priority: TaskPriority::Normal,
            dependencies: Vec::new(),
        }
    }

    pub fn with_priority(mut self, priority: TaskPriority) -> Self {
        self.priority = priority;
        self
    }

    pub fn depends_on(mut self, dependency: TaskId) -> Self {
        self.dependencies.push(dependency);
        self
    }
}

/// Read-only task state returned by inspection methods.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskSnapshot {
    pub id: TaskId,
    pub kind: TaskKind,
    pub priority: TaskPriority,
    pub state: TaskState,
    pub dependencies: Vec<TaskId>,
}

/// Scheduler configuration. `max_prefetches` bounds concurrently running
/// prefetches; `lookahead` bounds additional outstanding prefetch work waiting
/// in the graph. Thus outstanding prefetches cannot exceed their sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub cpu_workers: usize,
    pub max_prefetches: usize,
    pub lookahead: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            cpu_workers: 10,
            max_prefetches: 2,
            lookahead: 1,
        }
    }
}

impl SchedulerConfig {
    pub fn validate(&self) -> bool {
        (1..=12).contains(&self.cpu_workers) && self.max_prefetches <= 2
    }

    const fn prefetch_window(self) -> usize {
        if self.max_prefetches == 0 {
            0
        } else {
            self.max_prefetches.saturating_add(self.lookahead)
        }
    }
}

/// Errors returned when a task cannot be admitted or transitioned.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum SchedulerError {
    #[error("invalid scheduler configuration")]
    InvalidConfig,
    #[error("dependency {0:?} does not exist")]
    UnknownDependency(TaskId),
    #[error("dependency {0:?} is listed more than once")]
    DuplicateDependency(TaskId),
    #[error("prefetch window is full (limit {limit})")]
    PrefetchWindowFull { limit: usize },
    #[error("task {0:?} does not exist")]
    UnknownTask(TaskId),
    #[error("cannot {operation} task {task_id:?} while it is {state:?}")]
    InvalidTransition {
        task_id: TaskId,
        state: TaskState,
        operation: &'static str,
    },
    #[error("task identifier space exhausted")]
    TaskIdExhausted,
}

#[derive(Debug)]
struct TaskRecord {
    id: TaskId,
    sequence: u64,
    kind: TaskKind,
    priority: TaskPriority,
    state: TaskState,
    dependencies: Vec<TaskId>,
}

/// Single-owner scheduler. It is intentionally `!Send` and `!Sync`: a
/// transfer executor must remain on the thread that owns its CUDA context.
pub struct Scheduler {
    config: SchedulerConfig,
    /// Only non-terminal task records remain in the active graph.
    tasks: BTreeMap<TaskId, TaskRecord>,
    /// Compact terminal snapshots preserve the public inspection contract.
    terminal: BTreeMap<TaskId, TaskSnapshot>,
    /// Reverse dependency edges make readiness/cancellation propagation local.
    dependents: BTreeMap<TaskId, Vec<TaskId>>,
    /// One priority/FIFO index per logical queue.
    ready: [BTreeSet<(Reverse<TaskPriority>, u64, TaskId)>; 3],
    /// Index and append-only generation log consumed independently by each
    /// executor/runtime payload owner.
    cancelled: BTreeSet<TaskId>,
    cancelled_events: Vec<(u64, TaskId)>,
    cancelled_generation: u64,
    next_task_id: u64,
    next_sequence: u64,
    running_prefetches: usize,
    _owner_thread: PhantomData<Rc<()>>,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Result<Self, SchedulerError> {
        if !config.validate() {
            return Err(SchedulerError::InvalidConfig);
        }
        Ok(Self {
            config,
            tasks: BTreeMap::new(),
            terminal: BTreeMap::new(),
            dependents: BTreeMap::new(),
            ready: std::array::from_fn(|_| BTreeSet::new()),
            cancelled: BTreeSet::new(),
            cancelled_events: Vec::new(),
            cancelled_generation: 0,
            next_task_id: 1,
            next_sequence: 0,
            running_prefetches: 0,
            _owner_thread: PhantomData,
        })
    }

    pub fn config(&self) -> SchedulerConfig {
        self.config
    }

    /// Submit a task. Dependencies must refer to tasks already submitted.
    /// Terminal task records are compacted into snapshots; their state remains
    /// available for dependency validation and public task inspection.
    pub fn submit(&mut self, spec: TaskSpec) -> Result<TaskId, SchedulerError> {
        for (index, dependency) in spec.dependencies.iter().enumerate() {
            if spec.dependencies[..index].contains(dependency) {
                return Err(SchedulerError::DuplicateDependency(*dependency));
            }
            if self.task_state(*dependency).is_none() {
                return Err(SchedulerError::UnknownDependency(*dependency));
            }
        }

        if spec.kind == TaskKind::Prefetch {
            let outstanding = self
                .tasks
                .values()
                .filter(|task| task.kind == TaskKind::Prefetch)
                .count();
            let limit = self.config.prefetch_window();
            if outstanding >= limit {
                return Err(SchedulerError::PrefetchWindowFull { limit });
            }
        }

        let id = TaskId(self.next_task_id);
        let next_task_id = self
            .next_task_id
            .checked_add(1)
            .ok_or(SchedulerError::TaskIdExhausted)?;
        let sequence = self.next_sequence;
        let next_sequence = self
            .next_sequence
            .checked_add(1)
            .ok_or(SchedulerError::TaskIdExhausted)?;

        let dependency_states: Vec<_> = spec
            .dependencies
            .iter()
            .filter_map(|dependency| self.task_state(*dependency))
            .collect();
        let state = if dependency_states
            .iter()
            .any(|state| matches!(state, TaskState::Failed | TaskState::Cancelled))
        {
            TaskState::Cancelled
        } else if dependency_states
            .iter()
            .all(|state| *state == TaskState::Completed)
        {
            TaskState::Ready
        } else {
            TaskState::Blocked
        };

        self.tasks.insert(
            id,
            TaskRecord {
                id,
                sequence,
                kind: spec.kind,
                priority: spec.priority,
                state,
                dependencies: spec.dependencies,
            },
        );
        self.next_task_id = next_task_id;
        self.next_sequence = next_sequence;

        match state {
            TaskState::Ready => self.insert_ready(id),
            TaskState::Blocked => {
                let dependencies = self.tasks[&id].dependencies.clone();
                for dependency in dependencies {
                    if self.tasks.contains_key(&dependency) {
                        self.dependents.entry(dependency).or_default().push(id);
                    }
                }
            }
            TaskState::Cancelled => self.archive_terminal(id),
            TaskState::Running | TaskState::Completed | TaskState::Failed => {
                unreachable!("new tasks cannot start in this state")
            }
        }
        Ok(id)
    }

    /// Start the highest-priority ready task from one queue. Equal-priority
    /// tasks retain their ready-queue arrival order (submission order, or the
    /// time of a [`Self::requeue_ready_last`]). Returns None when no task is
    /// ready or when the concurrent prefetch limit has been reached.
    pub fn start_next(&mut self, kind: TaskKind) -> Option<TaskId> {
        self.start_next_where(kind, |_| true)
    }

    /// The ready tasks of one queue in selection order (priority-descending,
    /// FIFO within a priority): exactly the order [`Self::start_next`] would
    /// consume them, including entries a filtered [`Self::start_next_where`]
    /// would defer. Observation only — no state changes.
    pub fn ready_tasks(&self, kind: TaskKind) -> Vec<TaskId> {
        self.ready[queue_index(kind)]
            .iter()
            .map(|(_, _, task_id)| *task_id)
            .collect()
    }

    /// Move a `Ready` task to the tail of its own priority band within its
    /// queue: it stays behind every higher-priority ready task and behind all
    /// equal-priority ones, so the next equal-priority selection prefers work
    /// that has been waiting longer. Returns `Ok(true)` when the task was
    /// requeued, `Ok(false)` when it is not `Ready` (nothing moves; blocked,
    /// running and terminal tasks are untouched), and `UnknownTask` only for
    /// an id the graph never held.
    ///
    /// This is the fairness lever for orchestration layers that pre-admit a
    /// chained plan (issue #33): after a step completes, its successor is
    /// requeued so equal-priority sessions alternate. The queue contract —
    /// priority-descending, FIFO within a priority by ready-queue arrival —
    /// is unchanged: the requeued task simply re-arrives.
    pub fn requeue_ready_last(&mut self, id: TaskId) -> Result<bool, SchedulerError> {
        let Some(task) = self.tasks.get_mut(&id) else {
            if self.terminal.contains_key(&id) {
                return Ok(false);
            }
            return Err(SchedulerError::UnknownTask(id));
        };
        if task.state != TaskState::Ready {
            return Ok(false);
        }
        self.remove_ready(id);
        let task = self.tasks.get_mut(&id).expect("active task exists");
        let sequence = self.next_sequence;
        let next_sequence = self
            .next_sequence
            .checked_add(1)
            .ok_or(SchedulerError::TaskIdExhausted)?;
        task.sequence = sequence;
        self.next_sequence = next_sequence;
        self.insert_ready(id);
        Ok(true)
    }

    /// Like [`Scheduler::start_next`], but only considers tasks accepted by
    /// `accepts`. Rejected candidates keep their queue position and FIFO
    /// sequence, so selection stays deterministic for every caller filter.
    /// Used by the diffusion orchestrator to restrict selection to the tasks
    /// of the sessions owned by the executor currently being driven.
    pub fn start_next_where(
        &mut self,
        kind: TaskKind,
        mut accepts: impl FnMut(TaskId) -> bool,
    ) -> Option<TaskId> {
        if kind == TaskKind::Prefetch && self.running_prefetches >= self.config.max_prefetches {
            return None;
        }
        let queue = queue_index(kind);
        let mut deferred = Vec::new();
        let mut selected = None;
        while let Some(entry) = self.ready[queue].pop_first() {
            let chosen = accepts(entry.2);
            deferred.push(entry);
            if chosen {
                selected = Some(entry.2);
                break;
            }
        }
        let Some(selected) = selected else {
            self.ready[queue].extend(deferred);
            return None;
        };
        // The selected task leaves the ready queue; every other candidate is
        // restored untouched.
        deferred.pop();
        self.ready[queue].extend(deferred);
        let task = self.tasks.get_mut(&selected)?;
        debug_assert_eq!(task.state, TaskState::Ready);
        task.state = TaskState::Running;
        if kind == TaskKind::Prefetch {
            self.running_prefetches += 1;
        }
        Some(selected)
    }

    /// Confirm completion after the executor/backend has actually finished.
    /// Dependents become ready only after every dependency is completed.
    pub fn complete(&mut self, id: TaskId) -> Result<(), SchedulerError> {
        let task = self.task_mut(id, "complete")?;
        if task.state != TaskState::Running {
            return Err(SchedulerError::InvalidTransition {
                task_id: id,
                state: task.state,
                operation: "complete",
            });
        }
        let was_prefetch = task.kind == TaskKind::Prefetch;
        task.state = TaskState::Completed;
        if was_prefetch {
            self.running_prefetches -= 1;
        }
        self.archive_terminal(id);
        self.propagate_terminal(id);
        Ok(())
    }

    /// Mark a running task failed. Dependents that can no longer run are
    /// cancelled recursively; unrelated tasks remain schedulable.
    pub fn fail(&mut self, id: TaskId) -> Result<(), SchedulerError> {
        let task = self.task_mut(id, "fail")?;
        if task.state != TaskState::Running {
            return Err(SchedulerError::InvalidTransition {
                task_id: id,
                state: task.state,
                operation: "fail",
            });
        }
        let was_prefetch = task.kind == TaskKind::Prefetch;
        task.state = TaskState::Failed;
        if was_prefetch {
            self.running_prefetches -= 1;
        }
        self.archive_terminal(id);
        self.propagate_terminal(id);
        Ok(())
    }

    /// Cancel a task that has not started. Running work must be stopped by its
    /// executor and then reported as failed/cancelled by a future executor API.
    pub fn cancel(&mut self, id: TaskId) -> Result<(), SchedulerError> {
        let task = self.task_mut(id, "cancel")?;
        if !matches!(task.state, TaskState::Blocked | TaskState::Ready) {
            return Err(SchedulerError::InvalidTransition {
                task_id: id,
                state: task.state,
                operation: "cancel",
            });
        }
        if task.state == TaskState::Ready {
            self.remove_ready(id);
        }
        self.tasks.get_mut(&id).expect("active task exists").state = TaskState::Cancelled;
        self.archive_terminal(id);
        self.propagate_terminal(id);
        Ok(())
    }

    /// Mark a running task cancelled after its executor has cooperatively
    /// stopped the underlying operation. This is distinct from cancelling
    /// queued work: callers must not use it while backend work is still active.
    pub fn cancel_running(&mut self, id: TaskId) -> Result<(), SchedulerError> {
        let task = self.task_mut(id, "cancel_running")?;
        if task.state != TaskState::Running {
            return Err(SchedulerError::InvalidTransition {
                task_id: id,
                state: task.state,
                operation: "cancel_running",
            });
        }
        let was_prefetch = task.kind == TaskKind::Prefetch;
        self.tasks.get_mut(&id).expect("active task exists").state = TaskState::Cancelled;
        if was_prefetch {
            self.running_prefetches -= 1;
        }
        self.archive_terminal(id);
        self.propagate_terminal(id);
        Ok(())
    }

    /// Return every cancelled task ID in deterministic submission order.
    pub fn cancelled_task_ids(&self) -> Vec<TaskId> {
        self.cancelled.iter().copied().collect()
    }

    /// Return only cancellation events newer than the caller's cursor.
    /// Each QueueRunner/ScheduledRuntime keeps its own cursor, so pruning work
    /// is proportional to newly cancelled tasks rather than total history.
    pub fn cancelled_task_ids_since(&self, generation: u64) -> (u64, Vec<TaskId>) {
        let start = self
            .cancelled_events
            .partition_point(|(event_generation, _)| *event_generation <= generation);
        let ids = self.cancelled_events[start..]
            .iter()
            .map(|(_, id)| *id)
            .collect();
        (self.cancelled_generation, ids)
    }

    pub fn task(&self, id: TaskId) -> Result<TaskSnapshot, SchedulerError> {
        if let Some(task) = self.tasks.get(&id) {
            return Ok(TaskSnapshot {
                id: task.id,
                kind: task.kind,
                priority: task.priority,
                state: task.state,
                dependencies: task.dependencies.clone(),
            });
        }
        self.terminal
            .get(&id)
            .cloned()
            .ok_or(SchedulerError::UnknownTask(id))
    }

    pub fn ready_count(&self, kind: TaskKind) -> usize {
        self.ready[queue_index(kind)].len()
    }

    pub fn running_prefetches(&self) -> usize {
        self.running_prefetches
    }

    /// Forget terminal task records entirely (snapshots, reverse edges, and
    /// cancellation-event entries). Active (non-terminal) tasks are never
    /// touched. This is the bounded-retention lever for orchestration hosts:
    /// once a closed session's metadata is no longer inspectable by contract,
    /// its terminal task records must not stay in the graph.
    pub fn forget_terminal_tasks(&mut self, ids: &[TaskId]) -> usize {
        let mut removed = Vec::new();
        for id in ids {
            if self.tasks.contains_key(id) {
                continue;
            }
            if self.terminal.remove(id).is_some() {
                self.dependents.remove(id);
                self.cancelled.remove(id);
                removed.push(*id);
            }
        }
        let count = removed.len();
        if !removed.is_empty() {
            let removed_ids: std::collections::BTreeSet<TaskId> = removed.into_iter().collect();
            self.cancelled_events
                .retain(|(_, id)| !removed_ids.contains(id));
        }
        count
    }

    fn task_mut(
        &mut self,
        id: TaskId,
        operation: &'static str,
    ) -> Result<&mut TaskRecord, SchedulerError> {
        if let Some(task) = self.tasks.get_mut(&id) {
            return Ok(task);
        }
        if let Some(task) = self.terminal.get(&id) {
            return Err(SchedulerError::InvalidTransition {
                task_id: id,
                state: task.state,
                operation,
            });
        }
        Err(SchedulerError::UnknownTask(id))
    }

    fn task_state(&self, id: TaskId) -> Option<TaskState> {
        self.tasks
            .get(&id)
            .map(|task| task.state)
            .or_else(|| self.terminal.get(&id).map(|task| task.state))
    }

    fn insert_ready(&mut self, id: TaskId) {
        let task = self.tasks.get(&id).expect("ready task is active");
        self.ready[queue_index(task.kind)].insert((Reverse(task.priority), task.sequence, id));
    }

    fn remove_ready(&mut self, id: TaskId) {
        if let Some(task) = self.tasks.get(&id) {
            self.ready[queue_index(task.kind)].remove(&(Reverse(task.priority), task.sequence, id));
        }
    }

    fn archive_terminal(&mut self, id: TaskId) {
        let snapshot = self.tasks.get(&id).and_then(|task| {
            task.state.is_terminal().then(|| TaskSnapshot {
                id: task.id,
                kind: task.kind,
                priority: task.priority,
                state: task.state,
                dependencies: task.dependencies.clone(),
            })
        });
        if let Some(snapshot) = snapshot {
            self.tasks.remove(&id);
            if snapshot.state == TaskState::Cancelled {
                self.cancelled.insert(id);
                self.cancelled_generation += 1;
                self.cancelled_events.push((self.cancelled_generation, id));
            }
            self.terminal.insert(id, snapshot);
        }
    }

    /// Re-evaluate only direct dependents of newly terminal work. Each edge is
    /// consumed once; descendants are visited only when their parent becomes
    /// terminal, rather than rescanning the entire graph on every transition.
    fn propagate_terminal(&mut self, source: TaskId) {
        let mut frontier = vec![source];
        while let Some(completed_id) = frontier.pop() {
            let children = self.dependents.remove(&completed_id).unwrap_or_default();
            for child_id in children {
                let Some((state, dependencies)) = self
                    .tasks
                    .get(&child_id)
                    .map(|task| (task.state, task.dependencies.clone()))
                else {
                    continue;
                };
                if state != TaskState::Blocked {
                    continue;
                }

                let mut failed_dependency = false;
                let mut all_completed = true;
                for dependency in dependencies {
                    match self.task_state(dependency) {
                        Some(TaskState::Failed | TaskState::Cancelled) => {
                            failed_dependency = true;
                            break;
                        }
                        Some(TaskState::Completed) => {}
                        Some(_) => all_completed = false,
                        None => {
                            failed_dependency = true;
                            break;
                        }
                    }
                }

                if failed_dependency {
                    self.tasks
                        .get_mut(&child_id)
                        .expect("blocked child remains active")
                        .state = TaskState::Cancelled;
                    self.archive_terminal(child_id);
                    frontier.push(child_id);
                } else if all_completed {
                    self.tasks
                        .get_mut(&child_id)
                        .expect("blocked child remains active")
                        .state = TaskState::Ready;
                    self.insert_ready(child_id);
                }
            }
        }
    }
}

fn queue_index(kind: TaskKind) -> usize {
    match kind {
        TaskKind::Compute => 0,
        TaskKind::Transfer => 1,
        TaskKind::Prefetch => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scheduler() -> Scheduler {
        Scheduler::new(SchedulerConfig::default()).unwrap()
    }

    #[test]
    fn submission_cancels_tasks_with_already_failed_or_cancelled_dependencies() {
        let mut scheduler = scheduler();
        let failed = scheduler.submit(TaskSpec::new(TaskKind::Transfer)).unwrap();
        scheduler.start_next(TaskKind::Transfer).unwrap();
        scheduler.fail(failed).unwrap();
        let after_failure = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).depends_on(failed))
            .unwrap();
        assert_eq!(
            scheduler.task(after_failure).unwrap().state,
            TaskState::Cancelled
        );
        let cancelled = scheduler.submit(TaskSpec::new(TaskKind::Transfer)).unwrap();
        scheduler.cancel(cancelled).unwrap();
        let after_cancellation = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).depends_on(cancelled))
            .unwrap();
        assert_eq!(
            scheduler.task(after_cancellation).unwrap().state,
            TaskState::Cancelled
        );
        let descendant = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).depends_on(after_failure))
            .unwrap();
        assert_eq!(
            scheduler.task(descendant).unwrap().state,
            TaskState::Cancelled
        );
    }

    #[test]
    fn cancellation_cursor_returns_only_new_events() {
        let mut scheduler = scheduler();
        let first = scheduler.submit(TaskSpec::new(TaskKind::Transfer)).unwrap();
        scheduler.cancel(first).unwrap();
        let (cursor, ids) = scheduler.cancelled_task_ids_since(0);
        assert_eq!(ids, vec![first]);

        let second = scheduler.submit(TaskSpec::new(TaskKind::Transfer)).unwrap();
        scheduler.cancel(second).unwrap();
        let (next_cursor, ids) = scheduler.cancelled_task_ids_since(cursor);
        assert_eq!(ids, vec![second]);
        assert!(next_cursor > cursor);
    }

    #[test]
    fn terminal_records_are_compacted_and_remain_inspectable_as_dependencies() {
        let mut scheduler = scheduler();
        let completed = scheduler.submit(TaskSpec::new(TaskKind::Transfer)).unwrap();
        scheduler.start_next(TaskKind::Transfer).unwrap();
        scheduler.complete(completed).unwrap();

        assert!(!scheduler.tasks.contains_key(&completed));
        assert_eq!(
            scheduler.task(completed).unwrap().state,
            TaskState::Completed
        );
        let dependent = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).depends_on(completed))
            .unwrap();
        assert_eq!(scheduler.task(dependent).unwrap().state, TaskState::Ready);
        assert_eq!(scheduler.ready_count(TaskKind::Compute), 1);
    }

    #[test]
    fn cancellation_index_tracks_direct_and_transitive_cancellations() {
        let mut scheduler = scheduler();
        let root = scheduler.submit(TaskSpec::new(TaskKind::Transfer)).unwrap();
        let child = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).depends_on(root))
            .unwrap();
        scheduler.cancel(root).unwrap();

        assert_eq!(scheduler.cancelled_task_ids(), vec![root, child]);
        assert_eq!(scheduler.task(child).unwrap().state, TaskState::Cancelled);
        assert!(!scheduler.tasks.contains_key(&child));
    }

    #[test]
    fn dispatches_by_priority_then_fifo_within_each_queue() {
        let mut scheduler = scheduler();
        let normal = scheduler.submit(TaskSpec::new(TaskKind::Compute)).unwrap();
        let high_first = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).with_priority(TaskPriority::High))
            .unwrap();
        let high_second = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).with_priority(TaskPriority::High))
            .unwrap();

        assert_eq!(scheduler.start_next(TaskKind::Compute), Some(high_first));
        scheduler.complete(high_first).unwrap();
        assert_eq!(scheduler.start_next(TaskKind::Compute), Some(high_second));
        scheduler.complete(high_second).unwrap();
        assert_eq!(scheduler.start_next(TaskKind::Compute), Some(normal));
    }

    #[test]
    fn queues_are_independent() {
        let mut scheduler = scheduler();
        let compute = scheduler.submit(TaskSpec::new(TaskKind::Compute)).unwrap();
        let transfer = scheduler.submit(TaskSpec::new(TaskKind::Transfer)).unwrap();

        assert_eq!(scheduler.start_next(TaskKind::Transfer), Some(transfer));
        assert_eq!(scheduler.start_next(TaskKind::Compute), Some(compute));
    }

    #[test]
    fn dependent_task_becomes_ready_only_after_completion() {
        let mut scheduler = scheduler();
        let transfer = scheduler.submit(TaskSpec::new(TaskKind::Transfer)).unwrap();
        let compute = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).depends_on(transfer))
            .unwrap();

        assert_eq!(scheduler.task(compute).unwrap().state, TaskState::Blocked);
        assert_eq!(scheduler.start_next(TaskKind::Compute), None);
        scheduler.start_next(TaskKind::Transfer).unwrap();
        scheduler.complete(transfer).unwrap();
        assert_eq!(scheduler.task(compute).unwrap().state, TaskState::Ready);
        assert_eq!(scheduler.start_next(TaskKind::Compute), Some(compute));
    }

    #[test]
    fn failed_dependency_cancels_descendants_but_not_unrelated_work() {
        let mut scheduler = scheduler();
        let transfer = scheduler.submit(TaskSpec::new(TaskKind::Transfer)).unwrap();
        let compute = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).depends_on(transfer))
            .unwrap();
        let unrelated = scheduler.submit(TaskSpec::new(TaskKind::Compute)).unwrap();

        scheduler.start_next(TaskKind::Transfer).unwrap();
        scheduler.fail(transfer).unwrap();

        assert_eq!(scheduler.task(compute).unwrap().state, TaskState::Cancelled);
        assert_eq!(scheduler.task(unrelated).unwrap().state, TaskState::Ready);
    }

    #[test]
    fn prefetch_concurrency_and_lookahead_are_bounded() {
        let mut scheduler = scheduler();
        let first = scheduler.submit(TaskSpec::new(TaskKind::Prefetch)).unwrap();
        let second = scheduler.submit(TaskSpec::new(TaskKind::Prefetch)).unwrap();
        let third = scheduler.submit(TaskSpec::new(TaskKind::Prefetch)).unwrap();
        assert_eq!(
            scheduler.submit(TaskSpec::new(TaskKind::Prefetch)),
            Err(SchedulerError::PrefetchWindowFull { limit: 3 })
        );

        assert_eq!(scheduler.start_next(TaskKind::Prefetch), Some(first));
        assert_eq!(scheduler.start_next(TaskKind::Prefetch), Some(second));
        assert_eq!(scheduler.start_next(TaskKind::Prefetch), None);
        assert_eq!(scheduler.running_prefetches(), 2);
        scheduler.complete(first).unwrap();
        assert_eq!(scheduler.start_next(TaskKind::Prefetch), Some(third));
    }

    #[test]
    fn cancelling_prefetch_releases_lookahead_capacity() {
        let mut scheduler = scheduler();
        let first = scheduler.submit(TaskSpec::new(TaskKind::Prefetch)).unwrap();
        scheduler.submit(TaskSpec::new(TaskKind::Prefetch)).unwrap();
        scheduler.submit(TaskSpec::new(TaskKind::Prefetch)).unwrap();
        scheduler.cancel(first).unwrap();
        assert!(scheduler.submit(TaskSpec::new(TaskKind::Prefetch)).is_ok());
    }

    #[test]
    fn duplicate_and_unknown_dependencies_are_rejected() {
        let mut scheduler = scheduler();
        let dependency = scheduler.submit(TaskSpec::new(TaskKind::Transfer)).unwrap();
        assert_eq!(
            scheduler.submit(
                TaskSpec::new(TaskKind::Compute)
                    .depends_on(dependency)
                    .depends_on(dependency)
            ),
            Err(SchedulerError::DuplicateDependency(dependency))
        );
        assert_eq!(
            scheduler.submit(TaskSpec::new(TaskKind::Compute).depends_on(TaskId(999))),
            Err(SchedulerError::UnknownDependency(TaskId(999)))
        );
    }

    #[test]
    fn running_tasks_cannot_be_cancelled_or_completed_twice() {
        let mut scheduler = scheduler();
        let task = scheduler.submit(TaskSpec::new(TaskKind::Compute)).unwrap();
        scheduler.start_next(TaskKind::Compute).unwrap();
        assert!(matches!(
            scheduler.cancel(task),
            Err(SchedulerError::InvalidTransition { .. })
        ));
        scheduler.complete(task).unwrap();
        assert!(matches!(
            scheduler.complete(task),
            Err(SchedulerError::InvalidTransition { .. })
        ));
    }

    #[test]
    fn zero_prefetch_concurrency_disables_prefetch_admission() {
        let config = SchedulerConfig {
            max_prefetches: 0,
            lookahead: 3,
            ..SchedulerConfig::default()
        };
        let mut scheduler = Scheduler::new(config).unwrap();
        assert_eq!(
            scheduler.submit(TaskSpec::new(TaskKind::Prefetch)),
            Err(SchedulerError::PrefetchWindowFull { limit: 0 })
        );
    }

    #[test]
    fn cancelling_running_prefetch_releases_concurrency_slot() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let id = scheduler.submit(TaskSpec::new(TaskKind::Prefetch)).unwrap();
        assert_eq!(scheduler.start_next(TaskKind::Prefetch), Some(id));
        assert_eq!(scheduler.running_prefetches(), 1);
        scheduler.cancel_running(id).unwrap();
        assert_eq!(scheduler.running_prefetches(), 0);
        assert_eq!(scheduler.task(id).unwrap().state, TaskState::Cancelled);
    }

    #[test]
    fn invalid_configuration_is_rejected() {
        let config = SchedulerConfig {
            cpu_workers: 0,
            ..SchedulerConfig::default()
        };
        assert_eq!(
            Scheduler::new(config).err(),
            Some(SchedulerError::InvalidConfig)
        );
    }

    // ---- issue #33 fairness primitives -------------------------------------

    #[test]
    fn ready_tasks_expose_selection_order() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let low = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).with_priority(TaskPriority::Low))
            .unwrap();
        let high = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).with_priority(TaskPriority::High))
            .unwrap();
        let normal_first = scheduler.submit(TaskSpec::new(TaskKind::Compute)).unwrap();
        let normal_second = scheduler.submit(TaskSpec::new(TaskKind::Compute)).unwrap();
        assert_eq!(
            scheduler.ready_tasks(TaskKind::Compute),
            vec![high, normal_first, normal_second, low]
        );
        // Observation only: nothing was started.
        assert_eq!(scheduler.ready_count(TaskKind::Compute), 4);
    }

    #[test]
    fn requeue_ready_last_rotates_equal_priority_tasks() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let first = scheduler.submit(TaskSpec::new(TaskKind::Compute)).unwrap();
        let second = scheduler.submit(TaskSpec::new(TaskKind::Compute)).unwrap();

        assert!(scheduler.requeue_ready_last(first).unwrap());
        assert_eq!(
            scheduler.ready_tasks(TaskKind::Compute),
            vec![second, first],
            "the requeued task moves behind every equal-priority ready task"
        );
        // Determinism: a second requeue is a stable rotation step.
        assert!(scheduler.requeue_ready_last(second).unwrap());
        assert_eq!(
            scheduler.ready_tasks(TaskKind::Compute),
            vec![first, second]
        );
    }

    #[test]
    fn requeue_ready_last_respects_priority_bands() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let high = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).with_priority(TaskPriority::High))
            .unwrap();
        let normal_a = scheduler.submit(TaskSpec::new(TaskKind::Compute)).unwrap();
        let normal_b = scheduler.submit(TaskSpec::new(TaskKind::Compute)).unwrap();

        // Requeueing a High task keeps it ahead of every Normal task, and
        // requeueing a Normal task never lifts it into the High band.
        assert!(scheduler.requeue_ready_last(high).unwrap());
        assert_eq!(
            scheduler.ready_tasks(TaskKind::Compute),
            vec![high, normal_a, normal_b]
        );
        assert!(scheduler.requeue_ready_last(normal_a).unwrap());
        assert_eq!(
            scheduler.ready_tasks(TaskKind::Compute),
            vec![high, normal_b, normal_a]
        );
    }

    #[test]
    fn requeue_ready_last_is_inert_for_non_ready_and_unknown_tasks() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let dependency = scheduler.submit(TaskSpec::new(TaskKind::Transfer)).unwrap();
        let blocked = scheduler
            .submit(TaskSpec::new(TaskKind::Compute).depends_on(dependency))
            .unwrap();
        let running = scheduler.submit(TaskSpec::new(TaskKind::Compute)).unwrap();
        scheduler.start_next(TaskKind::Compute).unwrap();

        // Blocked and Running tasks are untouched, no error.
        assert!(!scheduler.requeue_ready_last(blocked).unwrap());
        assert!(!scheduler.requeue_ready_last(running).unwrap());
        assert_eq!(scheduler.task(blocked).unwrap().state, TaskState::Blocked);
        assert_eq!(scheduler.task(running).unwrap().state, TaskState::Running);

        // A compacted terminal id is inert; a never-minted id is UnknownTask.
        scheduler.start_next(TaskKind::Transfer).unwrap();
        scheduler.complete(dependency).unwrap();
        assert!(!scheduler.requeue_ready_last(dependency).unwrap());
        assert_eq!(
            scheduler.requeue_ready_last(TaskId(999)),
            Err(SchedulerError::UnknownTask(TaskId(999)))
        );
    }
}

/// Synchronous, owner-thread task execution adapters.
pub mod executor;
pub use executor::{ExecutionOutcome, QueueRunner, QueueRunnerMetrics, TaskExecutor};

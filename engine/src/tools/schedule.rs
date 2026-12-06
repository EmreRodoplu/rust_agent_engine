use chrono::{DateTime, Duration as ChronoDuration, NaiveDate, NaiveDateTime, Utc};
use redis::aio::ConnectionManager;
use redis::AsyncCommands;
use tokio::sync::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use tokio::time::sleep;
use uuid::Uuid;
use std::future::Future;
use std::pin::Pin;

pub type TaskFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;

const TASK_NOT_EXECUTED_PREFIX: &str = "\u{1}task-not-executed\u{1}";

/// Error value for an executor that could NOT run the task at all because its host is
/// going away (e.g. the embedding interpreter is shutting down). Unlike every other
/// `Err`, the task is not recorded as FAILED: it goes back to the queue (same due time,
/// `attempts` unchanged) for the next daemon, and this daemon stops claiming tasks.
pub fn task_not_executed(reason: &str) -> String {
    format!("{}{}", TASK_NOT_EXECUTED_PREFIX, reason)
}

fn not_executed_reason(error: &str) -> Option<&str> {
    error.strip_prefix(TASK_NOT_EXECUTED_PREFIX)
}

/// Default visibility timeout of a claimed task. Running tasks are heartbeated, so only
/// tasks abandoned by a dead process ever reach it.
const DEFAULT_PROCESSING_TIMEOUT_SECS: i64 = 300;
const DEFAULT_MAX_CONCURRENT_TASKS: usize = 16;
/// Upper bound for a single `get_due_tasks` poll.
const MAX_CLAIMS_PER_POLL: usize = 100;
/// An abandoned (zombie) task is re-queued at most this many times before it is moved to the failed list.
const MAX_TASK_ATTEMPTS: u32 = 3;
const MAX_FAILED_TASKS: usize = 1000;
/// ~10 years. Anything beyond is almost certainly an LLM/caller mistake.
const MAX_DELAY_SECS: i64 = 10 * 365 * 24 * 3600;
/// Tolerance for "now"-ish timestamps (LLM latency, clock skew).
const PAST_GRACE_SECS: i64 = 60;

const REDIS_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const REDIS_RESPONSE_TIMEOUT: Duration = Duration::from_secs(5);
const REDIS_SETUP_TIMEOUT: Duration = Duration::from_secs(10);
const REDIS_RECONNECT_RETRIES: usize = 2;
const ACK_RETRIES: usize = 3;

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub enum TaskStatus {
    Pending,
    InProgress,
    Completed,
    Failed(String),
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(tag = "type")]
pub enum TaskAction {
    AutonomousGoal { prompt: String },
    ExecuteTool { tool_name: String, args: Value },
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ScheduledTask {
    pub id: String,
    pub action: TaskAction,
    pub execute_at: DateTime<Utc>,
    pub status: TaskStatus,
    pub created_at: DateTime<Utc>,
    /// Namespace (agent name) of the TaskManager that queued the task. Absent in legacy payloads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// How many times the task was re-queued after being abandoned by a dead worker.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub attempts: u32,
}

impl ScheduledTask {
    fn calculate_time(execute_at_iso: Option<String>, delay_in_seconds: Option<i64>) -> Result<DateTime<Utc>, String> {
        Self::calculate_time_at(Utc::now(), execute_at_iso.as_deref(), delay_in_seconds)
    }

    fn calculate_time_at(now: DateTime<Utc>, execute_at_iso: Option<&str>, delay_in_seconds: Option<i64>) -> Result<DateTime<Utc>, String> {
        // LLMs often fill unused string parameters with "".
        let execute_at_iso = execute_at_iso.map(str::trim).filter(|s| !s.is_empty());

        match (delay_in_seconds, execute_at_iso) {
            (Some(_), Some(_)) => {
                Err("Provide either 'delay_in_seconds' or 'execute_at', not both.".to_string())
            }
            (Some(secs), None) => {
                if secs < 0 {
                    return Err(format!("'delay_in_seconds' must not be negative (got {}).", secs));
                }
                if secs > MAX_DELAY_SECS {
                    return Err(format!("'delay_in_seconds' is too large (got {}, max {}).", secs, MAX_DELAY_SECS));
                }
                ChronoDuration::try_seconds(secs)
                    .and_then(|delta| now.checked_add_signed(delta))
                    .ok_or_else(|| format!("'delay_in_seconds' is out of range (got {}).", secs))
            }
            (None, Some(iso)) => {
                let execute_at = Self::parse_execute_at(iso)?;
                if execute_at < now - ChronoDuration::seconds(PAST_GRACE_SECS) {
                    return Err(format!(
                        "'execute_at' ({}) is in the past. Current UTC time is {}.",
                        execute_at.to_rfc3339(), now.to_rfc3339()
                    ));
                }
                if execute_at > now + ChronoDuration::seconds(MAX_DELAY_SECS) {
                    return Err(format!("'execute_at' ({}) is too far in the future.", execute_at.to_rfc3339()));
                }
                Ok(execute_at)
            }
            (None, None) => Err("Either 'execute_at' or 'delay_in_seconds' must be provided.".to_string()),
        }
    }

    /// Accepts RFC 3339 / ISO 8601 with an offset, and timezone-less timestamps which are interpreted as UTC.
    fn parse_execute_at(iso: &str) -> Result<DateTime<Utc>, String> {
        if let Ok(dt) = DateTime::parse_from_rfc3339(iso) {
            return Ok(dt.with_timezone(&Utc));
        }
        if let Ok(dt) = DateTime::<Utc>::from_str(iso) {
            return Ok(dt);
        }

        const NAIVE_FORMATS: [&str; 4] = [
            "%Y-%m-%dT%H:%M:%S%.f",
            "%Y-%m-%d %H:%M:%S%.f",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%d %H:%M",
        ];
        for fmt in NAIVE_FORMATS {
            if let Ok(naive) = NaiveDateTime::parse_from_str(iso, fmt) {
                return Ok(naive.and_utc());
            }
        }
        if let Ok(date) = NaiveDate::parse_from_str(iso, "%Y-%m-%d") {
            if let Some(naive) = date.and_hms_opt(0, 0, 0) {
                return Ok(naive.and_utc());
            }
        }

        Err(format!(
            "Invalid date format '{}'. Expected ISO 8601, e.g. '2026-09-20T10:00:00Z' or '2026-09-20T13:00:00+03:00' (timestamps without an offset are interpreted as UTC).",
            iso
        ))
    }

    pub fn new_autonomous(prompt: String, execute_at_iso: Option<String>, delay_in_seconds: Option<i64>) -> Result<Self, String> {
        let execute_at = Self::calculate_time(execute_at_iso, delay_in_seconds)?;
        Ok(Self {
            id: Uuid::new_v4().to_string(),
            action: TaskAction::AutonomousGoal { prompt },
            execute_at,
            status: TaskStatus::Pending,
            created_at: Utc::now(),
            owner: None,
            attempts: 0,
        })
    }

    pub fn new_tool_execution(tool_name: String, args: Value, execute_at_iso: Option<String>, delay_in_seconds: Option<i64>) -> Result<Self, String> {
        let execute_at = Self::calculate_time(execute_at_iso, delay_in_seconds)?;
        Ok(Self {
            id: Uuid::new_v4().to_string(),
            action: TaskAction::ExecuteTool { tool_name, args },
            execute_at,
            status: TaskStatus::Pending,
            created_at: Utc::now(),
            owner: None,
            attempts: 0,
        })
    }
}

pub fn get_schedule_tool_schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "schedule_task",
            "description": "Schedules a task for the future. You MUST use 'delay_in_seconds' for relative times (like 'in 2 hours', 'tomorrow', 'next week') and ONLY use 'execute_at' if the user gives a specific calendar date. Never provide both.",
            "parameters": {
                "type": "object",
                "properties": {
                    "delay_in_seconds": {
                        "type": "integer",
                        "description": "PREFERRED. Delay in seconds from now (non-negative). Example: 'in 2 hours' -> 7200, 'tomorrow' -> 86400."
                    },
                    "execute_at": {
                        "type": "string",
                        "description": "OPTIONAL. The exact future date/time in ISO 8601, e.g. '2026-09-20T10:00:00Z' or with an offset like '+03:00'. Timestamps without an offset are interpreted as UTC. Only use if a specific calendar date is provided."
                    },
                    "action_type": {
                        "type": "string",
                        "enum": ["autonomous_goal", "execute_tool"],
                        "description": "Select 'autonomous_goal' for a prompt/command, or 'execute_tool' to run a tool."
                    },
                    "prompt": {
                        "type": "string",
                        "description": "If action_type is 'autonomous_goal', the command to execute."
                    },
                    "tool_name": {
                        "type": "string"
                    },
                    "tool_args": {
                        "type": "object"
                    }
                },
                "required": ["action_type"]
            }
        }
    })
}

/// The shared Redis connection. `ConnectionManager` reconnects on its own after a
/// connection LOSS (reset, EOF, refused), but never after a response TIMEOUT: on a
/// half-open connection (silently dropped by a proxy / firewall / failover) every
/// command would time out forever although a new connection works fine. A timeout
/// therefore marks the link stale and the next command rebuilds the manager.
#[derive(Clone)]
struct RedisLink {
    client: redis::Client,
    current: Arc<Mutex<ConnectionManager>>,
    stale: Arc<AtomicBool>,
    rebuild: Arc<tokio::sync::Mutex<()>>,
}

impl RedisLink {
    async fn open(client: &redis::Client) -> Result<ConnectionManager, String> {
        let setup = async {
            let mut conn = ConnectionManager::new_with_backoff_and_timeouts(
                client.clone(),
                2,
                100,
                REDIS_RECONNECT_RETRIES,
                REDIS_RESPONSE_TIMEOUT,
                REDIS_CONNECT_TIMEOUT,
            ).await?;
            let _: String = redis::cmd("PING").query_async(&mut conn).await?;
            Ok::<ConnectionManager, redis::RedisError>(conn)
        };

        match tokio::time::timeout(REDIS_SETUP_TIMEOUT, setup).await {
            Ok(Ok(conn)) => Ok(conn),
            Ok(Err(e)) => Err(format!("Failed to connect to Redis: {}", e)),
            Err(_) => Err(format!("Failed to connect to Redis: timed out after {}s", REDIS_SETUP_TIMEOUT.as_secs())),
        }
    }

    async fn connect(client: redis::Client) -> Result<Self, String> {
        let conn = Self::open(&client).await?;
        Ok(Self {
            client,
            current: Arc::new(Mutex::new(conn)),
            stale: Arc::new(AtomicBool::new(false)),
            rebuild: Arc::new(tokio::sync::Mutex::new(())),
        })
    }

    /// A handle for the next command; rebuilds the connection first if the last one timed out.
    async fn get(&self) -> Result<ConnectionManager, String> {
        if self.stale.load(Ordering::SeqCst) {
            let _rebuilding = self.rebuild.lock().await;
            if self.stale.load(Ordering::SeqCst) {
                let fresh = Self::open(&self.client).await
                    .map_err(|e| format!("{} (re-connecting after a timed out command)", e))?;
                *lock_or_recover(&self.current) = fresh;
                self.stale.store(false, Ordering::SeqCst);
                tracing::info!("[TaskManager] Redis connection re-established after a timed out command.");
            }
        }
        Ok(lock_or_recover(&self.current).clone())
    }

    fn note(&self, e: &redis::RedisError) {
        if e.is_timeout() && !self.stale.swap(true, Ordering::SeqCst) {
            tracing::warn!("[TaskManager] A Redis command timed out; the connection will be re-established for the next command.");
        }
    }

    fn fail(&self, what: &str, e: redis::RedisError) -> String {
        self.note(&e);
        format!("{}: {}", what, e)
    }
}

struct InFlightTask {
    /// Processing-set member (Redis); empty for the in-memory backend.
    member: String,
    since: Instant,
}

// One instance per TaskManager (clone); boxing the Redis variant would buy nothing.
#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
enum TaskBackend {
    InMemory(Arc<RwLock<HashMap<String, ScheduledTask>>>),
    Redis {
        // Reconnects after a connection loss AND after a timed out command.
        conn: RedisLink,
        queue_key: String,
        processing_key: String,
        failed_key: String,
    },
}

#[derive(Clone)]
pub struct TaskManager {
    backend: TaskBackend,
    namespace: Option<String>,
    /// Tasks claimed by THIS process and not finished yet (task id -> processing-set member).
    /// They are heartbeated and never treated as zombies by this process.
    in_flight: Arc<Mutex<HashMap<String, InFlightTask>>>,
    /// Processing-set members whose removal failed (Redis hiccup); retried on the next poll.
    pending_acks: Arc<Mutex<HashSet<String>>>,
    processing_timeout_secs: i64,
    max_concurrent_tasks: usize,
}

/// Returned by [`TaskManager::start_daemon`]. Dropping it leaves the daemon running.
pub struct DaemonHandle {
    stop: Arc<AtomicBool>,
    manager: TaskManager,
    join: tokio::task::JoinHandle<()>,
}

impl DaemonHandle {
    /// Stops claiming new tasks. Tasks that are already running are not interrupted, and
    /// they keep being heartbeated until they finish.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    /// `true` while the daemon claims tasks (i.e. until `stop()` / `shutdown()`).
    pub fn is_running(&self) -> bool {
        !self.stop.load(Ordering::SeqCst) && !self.join.is_finished()
    }

    /// Stops claiming new tasks and waits up to `grace` for the running ones.
    /// Returns the number of tasks that were still running when the grace period ended.
    /// Those tasks keep running (and keep their heartbeat) as long as the process lives.
    pub async fn shutdown(mut self, grace: Duration) -> usize {
        self.stop();
        let deadline = Instant::now() + grace;
        // The loop ends once nothing is claimed any more AND nothing is running.
        let _ = tokio::time::timeout(grace, &mut self.join).await;
        while self.manager.in_flight_count() > 0 && Instant::now() < deadline {
            sleep(Duration::from_millis(100)).await;
        }
        let remaining = self.manager.in_flight_count();
        if remaining > 0 {
            tracing::warn!("[Daemon] Shutdown grace period elapsed with {} task(s) still running.", remaining);
        }
        remaining
    }
}

fn lock_or_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn normalize_namespace(namespace: Option<&str>) -> Option<String> {
    namespace.map(str::trim).filter(|ns| !ns.is_empty()).map(str::to_string)
}

/// (queue, processing, failed) keys. Without a namespace the legacy global keys are used.
fn redis_keys(namespace: Option<&str>) -> (String, String, String) {
    match namespace {
        Some(ns) => (
            format!("agent:{}:task_queue", ns),
            format!("agent:{}:task_processing", ns),
            format!("agent:{}:failed_tasks", ns),
        ),
        None => (
            "agent:task_queue".to_string(),
            "agent:task_processing".to_string(),
            "agent:failed_tasks".to_string(),
        ),
    }
}

impl TaskManager {
    fn with_backend(backend: TaskBackend, namespace: Option<String>) -> Self {
        Self {
            backend,
            namespace,
            in_flight: Arc::new(Mutex::new(HashMap::new())),
            pending_acks: Arc::new(Mutex::new(HashSet::new())),
            processing_timeout_secs: DEFAULT_PROCESSING_TIMEOUT_SECS,
            max_concurrent_tasks: DEFAULT_MAX_CONCURRENT_TASKS,
        }
    }

    /// In-memory backend (Local/Dev Mode). Tasks live only inside this process and are lost on exit.
    pub fn in_memory(namespace: Option<&str>) -> Self {
        tracing::info!("[TaskManager] Using In-Memory backend (Local/Dev Mode). Tasks are NOT persisted and are only visible to this process.");
        Self::with_backend(
            TaskBackend::InMemory(Arc::new(RwLock::new(HashMap::new()))),
            normalize_namespace(namespace),
        )
    }

    /// Connects to Redis and verifies the connection with a PING (finite timeouts).
    /// Returns an error when Redis is unreachable; there is no silent fallback.
    ///
    /// `namespace` (usually the agent name) isolates the queue: keys become `agent:{namespace}:task_queue` etc.
    /// `None` keeps the legacy global keys (`agent:task_queue`, ...).
    /// Must be called from within a Tokio runtime.
    pub async fn connect(redis_url: &str, namespace: Option<&str>) -> Result<Self, String> {
        let namespace = normalize_namespace(namespace);
        let client = redis::Client::open(redis_url)
            .map_err(|e| format!("Invalid Redis URL: {}", e))?;

        let conn = RedisLink::connect(client).await?;

        let (queue_key, processing_key, failed_key) = redis_keys(namespace.as_deref());
        tracing::info!("[TaskManager] Connected to Redis backend (queue: {}).", queue_key);

        // Versions up to 0.2.7 had ONE global queue. Its tasks are not migrated and no
        // namespaced daemon ever looks at them: say so instead of letting them rot silently.
        if namespace.is_some() {
            let (legacy_queue, _, _) = redis_keys(None);
            if let Ok(mut con) = conn.get().await {
                let waiting: redis::RedisResult<i64> = con.zcard(&legacy_queue).await;
                if let Ok(waiting) = waiting {
                    if waiting > 0 {
                        tracing::warn!(
                            "[TaskManager] {} task(s) are still waiting in the legacy global queue '{}' (written by version <= 0.2.7 or by a TaskManager without a namespace). This queue ('{}') never runs them: run them once with a TaskManager without a namespace, or delete the key.",
                            waiting, legacy_queue, queue_key
                        );
                    }
                }
            }
        }
        Ok(Self::with_backend(
            TaskBackend::Redis { conn, queue_key, processing_key, failed_key },
            namespace,
        ))
    }

    /// Like [`TaskManager::connect`], but falls back to the in-memory backend when Redis is unreachable.
    /// The fallback is logged loudly; only use it when the scheduler and the daemon share one process.
    pub async fn connect_or_in_memory(redis_url: &str, namespace: Option<&str>) -> Self {
        match Self::connect(redis_url, namespace).await {
            Ok(manager) => manager,
            Err(e) => {
                tracing::error!("[TaskManager] {}. FALLING BACK to the In-Memory backend: scheduled tasks will NOT be persisted or shared with other processes!", e);
                Self::in_memory(namespace)
            }
        }
    }

    /// Seconds after which a claimed task without a heartbeat is considered abandoned (default 300).
    pub fn with_processing_timeout(mut self, secs: u64) -> Self {
        self.processing_timeout_secs = secs.clamp(1, i64::MAX as u64) as i64;
        self
    }

    /// Maximum number of tasks the daemon runs at the same time (default 16).
    pub fn with_max_concurrent_tasks(mut self, max: usize) -> Self {
        self.max_concurrent_tasks = max.max(1);
        self
    }

    pub fn namespace(&self) -> Option<&str> {
        self.namespace.as_deref()
    }

    pub fn is_redis(&self) -> bool {
        matches!(self.backend, TaskBackend::Redis { .. })
    }

    /// Number of tasks claimed by this process that are still running.
    pub fn in_flight_count(&self) -> usize {
        lock_or_recover(&self.in_flight).len()
    }

    fn heartbeat_interval(&self) -> Duration {
        Duration::from_secs((self.processing_timeout_secs / 3).clamp(1, 60) as u64)
    }

    /// (task id, running for) of the task this process has been running the longest.
    fn oldest_in_flight(&self) -> Option<(String, Duration)> {
        lock_or_recover(&self.in_flight)
            .iter()
            .max_by_key(|(_, task)| task.since.elapsed())
            .map(|(id, task)| (id.clone(), task.since.elapsed()))
    }

    fn release_in_flight(&self, task_id: &str) {
        lock_or_recover(&self.in_flight).remove(task_id);
    }

    pub async fn add_task(&self, mut task: ScheduledTask) -> Result<(), String> {
        if task.owner.is_none() {
            task.owner = self.namespace.clone();
        }

        match &self.backend {
            TaskBackend::InMemory(map) => {
                let mut lock = map.write().await;
                lock.insert(task.id.clone(), task.clone());
                tracing::info!("[TaskManager] [InMemory] Task queued: {} (Time: {})", task.id, task.execute_at);
                Ok(())
            }
            TaskBackend::Redis { conn, queue_key, .. } => {
                let mut con = conn.get().await?;
                let score = task.execute_at.timestamp();
                let task_json = serde_json::to_string(&task)
                    .map_err(|e| format!("Serialization error: {}", e))?;

                let _: () = con.zadd(queue_key, task_json, score).await
                    .map_err(|e| conn.fail("Redis ZADD error", e))?;

                tracing::info!("[TaskManager] [Redis] Task queued: {} (Time: {})", task.id, task.execute_at);
                Ok(())
            }
        }
    }

    /// Removes a claimed task from the processing set (Redis). `task_json` is the second element
    /// returned by `get_due_tasks`. A failed removal is remembered and retried on the next poll.
    pub async fn ack_task(&self, task_json: &str) -> Result<(), String> {
        if task_json.is_empty() {
            return Ok(());
        }

        if let TaskBackend::Redis { conn, processing_key, .. } = &self.backend {
            // Guarded by `pending_acks` until the removal succeeded, so a concurrent poll never re-queues it.
            lock_or_recover(&self.pending_acks).insert(task_json.to_string());
            lock_or_recover(&self.in_flight).retain(|_, task| task.member != task_json);

            let mut last_err = String::new();
            for attempt in 0..ACK_RETRIES {
                if attempt > 0 {
                    sleep(Duration::from_millis(500)).await;
                }
                // Fetched per attempt: a timed out attempt is followed by a fresh connection.
                let mut con = match conn.get().await {
                    Ok(con) => con,
                    Err(e) => {
                        last_err = e;
                        continue;
                    }
                };
                match con.zrem::<_, _, i64>(processing_key, task_json).await {
                    Ok(_) => {
                        lock_or_recover(&self.pending_acks).remove(task_json);
                        return Ok(());
                    }
                    Err(e) => last_err = conn.fail("ZREM", e),
                }
            }
            // It stays in `pending_acks`: never re-queued by this process, removal retried on the next poll.
            return Err(format!("Redis ZREM (ack) error: {}", last_err));
        }

        lock_or_recover(&self.in_flight).retain(|_, task| task.member != task_json);
        Ok(())
    }

    /// Refreshes the processing score of every task this process is still running,
    /// so that other daemons on the same queue do not treat them as zombies.
    pub async fn heartbeat(&self) -> Result<(), String> {
        if let TaskBackend::Redis { conn, processing_key, .. } = &self.backend {
            let members: Vec<String> = lock_or_recover(&self.in_flight)
                .values()
                .filter(|task| !task.member.is_empty())
                .map(|task| task.member.clone())
                .collect();
            if members.is_empty() {
                return Ok(());
            }

            let now_ts = Utc::now().timestamp();
            let mut pipe = redis::pipe();
            for member in &members {
                // XX: never resurrect a member that was acked in the meantime.
                pipe.cmd("ZADD").arg(processing_key).arg("XX").arg(now_ts).arg(member).ignore();
            }
            let mut con = conn.get().await?;
            let _: () = pipe.query_async(&mut con).await
                .map_err(|e| conn.fail("Redis heartbeat error", e))?;
        }
        Ok(())
    }

    async fn flush_pending_acks(&self, con: &mut ConnectionManager, processing_key: &str) {
        let pending: Vec<String> = lock_or_recover(&self.pending_acks).iter().cloned().collect();
        for member in pending {
            if con.zrem::<_, _, i64>(processing_key, &member).await.is_ok() {
                lock_or_recover(&self.pending_acks).remove(&member);
            }
        }
    }

    /// Re-queues tasks abandoned by a dead worker. Tasks still running in this process are skipped.
    async fn requeue_zombies(
        &self,
        con: &mut ConnectionManager,
        link: &RedisLink,
        queue_key: &str,
        processing_key: &str,
        now_ts: i64,
    ) -> Result<(), String> {
        let timeout_ts = now_ts - self.processing_timeout_secs;
        let zombie_tasks: Vec<String> = con.zrangebyscore(processing_key, 0, timeout_ts).await
            .map_err(|e| link.fail("Redis ZRANGEBYSCORE error", e))?;

        // ZREM + ZADD in one script: a crash in between must not lose the task.
        let requeue_script = redis::Script::new(r#"
            if redis.call('ZREM', KEYS[2], ARGV[1]) > 0 then
                redis.call('ZADD', KEYS[1], ARGV[3], ARGV[2])
                return 1
            end
            return 0
        "#);

        for zt in zombie_tasks {
            if lock_or_recover(&self.pending_acks).contains(&zt) {
                continue;
            }
            let still_running = lock_or_recover(&self.in_flight).values().any(|task| task.member == zt);
            if still_running {
                // Late heartbeat (e.g. no daemon loop): the task is alive, just refresh its score.
                let _: redis::RedisResult<()> = redis::cmd("ZADD")
                    .arg(processing_key).arg("XX").arg(now_ts).arg(&zt)
                    .query_async(con).await;
                continue;
            }

            let mut task = match serde_json::from_str::<ScheduledTask>(&zt) {
                Ok(task) => task,
                Err(e) => {
                    tracing::warn!("[TaskManager] Dropping unreadable entry from the processing set: {}", e);
                    let _: redis::RedisResult<i64> = con.zrem(processing_key, &zt).await;
                    continue;
                }
            };

            task.attempts += 1;
            if task.attempts >= MAX_TASK_ATTEMPTS {
                let reason = format!("Abandoned {} times by its worker (crash or timeout); giving up.", task.attempts);
                match self.record_failure(&task, &zt, &reason, true).await {
                    Ok(true) => tracing::warn!("[TaskManager] Task {} failed: {}", task.id, reason),
                    Ok(false) => {}
                    Err(e) => tracing::error!("[TaskManager] Could not move zombie task {} to the failed list: {}", task.id, e),
                }
                continue;
            }

            let new_json = match serde_json::to_string(&task) {
                Ok(j) => j,
                Err(_) => continue,
            };
            let requeued: redis::RedisResult<i64> = requeue_script
                .key(queue_key)
                .key(processing_key)
                .arg(&zt)
                .arg(&new_json)
                .arg(now_ts)
                .invoke_async(con).await;
            match requeued {
                Ok(n) if n > 0 => tracing::warn!(
                    "[TaskManager] Zombie task detected! Re-queueing {} for retry (attempt {}/{}).",
                    task.id, task.attempts + 1, MAX_TASK_ATTEMPTS
                ),
                Ok(_) => {}
                Err(e) => tracing::error!("[TaskManager] Failed to re-queue zombie task {}: {}", task.id, e),
            }
        }
        Ok(())
    }

    /// Claims every due task (up to an internal per-poll cap). See [`TaskManager::claim_due_tasks`].
    pub async fn get_due_tasks(&self) -> Result<Vec<(ScheduledTask, String)>, String> {
        self.claim_due_tasks(MAX_CLAIMS_PER_POLL).await
    }

    /// Claims at most `limit` due tasks. Every returned task is tracked as in-flight until it is finished
    /// with `complete_task` / `fail_task` (or the legacy `ack_task` + `update_status` pair).
    /// Backend/connection errors are returned instead of being reported as "no due tasks".
    pub async fn claim_due_tasks(&self, limit: usize) -> Result<Vec<(ScheduledTask, String)>, String> {
        let now = Utc::now();
        let now_ts = now.timestamp();
        let mut due_tasks = Vec::new();

        match &self.backend {
            TaskBackend::InMemory(map) => {
                let mut lock = map.write().await;
                let mut ready: Vec<&mut ScheduledTask> = lock
                    .values_mut()
                    .filter(|t| t.status == TaskStatus::Pending && t.execute_at <= now)
                    .collect();
                ready.sort_by_key(|t| t.execute_at);

                for task in ready.into_iter().take(limit) {
                    task.status = TaskStatus::InProgress;
                    due_tasks.push((task.clone(), String::new()));
                }
            }
            TaskBackend::Redis { conn, queue_key, processing_key, .. } => {
                let mut con = conn.get().await?;
                self.flush_pending_acks(&mut con, processing_key).await;
                self.requeue_zombies(&mut con, conn, queue_key, processing_key, now_ts).await?;

                let script = redis::Script::new(r#"
                    local task = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, 1)[1]
                    if task then
                        redis.call('ZREM', KEYS[1], task)
                        redis.call('ZADD', KEYS[2], ARGV[2], task)
                        return task
                    end
                    return nil
                "#);

                while due_tasks.len() < limit {
                    let script_result: redis::RedisResult<Option<String>> = script
                        .key(queue_key)
                        .key(processing_key)
                        .arg(now_ts)
                        .arg(now_ts)
                        .invoke_async(&mut con).await;

                    match script_result {
                        Ok(Some(task_json)) => {
                            if let Ok(task) = serde_json::from_str::<ScheduledTask>(&task_json) {
                                due_tasks.push((task, task_json));
                            } else {
                                tracing::warn!("[TaskManager] Dropping unreadable task payload from the queue.");
                                let _ = self.ack_task(&task_json).await;
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            let err = conn.fail("Redis claim error", e);
                            if due_tasks.is_empty() {
                                return Err(err);
                            }
                            // Already claimed tasks must still be executed.
                            tracing::warn!("[TaskManager] {}", err);
                            break;
                        }
                    }
                }
            }
        }

        {
            let mut in_flight = lock_or_recover(&self.in_flight);
            for (task, task_json) in &due_tasks {
                in_flight.insert(
                    task.id.clone(),
                    InFlightTask { member: task_json.clone(), since: Instant::now() },
                );
            }
        }

        due_tasks.sort_by_key(|(t, _)| t.execute_at);
        Ok(due_tasks)
    }

    /// Appends the task to the failed list and removes `member` from the processing set in one atomic step.
    /// With `only_if_claimed` nothing is recorded unless `member` was still in the processing set.
    async fn record_failure(&self, task: &ScheduledTask, member: &str, error: &str, only_if_claimed: bool) -> Result<bool, String> {
        let mut failed_task = task.clone();
        failed_task.status = TaskStatus::Failed(error.to_string());

        match &self.backend {
            TaskBackend::InMemory(map) => {
                let mut lock = map.write().await;
                lock.insert(failed_task.id.clone(), failed_task);

                // Keep the failed history bounded.
                let mut failed: Vec<(DateTime<Utc>, String)> = lock
                    .values()
                    .filter(|t| matches!(t.status, TaskStatus::Failed(_)))
                    .map(|t| (t.created_at, t.id.clone()))
                    .collect();
                if failed.len() > MAX_FAILED_TASKS {
                    failed.sort();
                    let excess = failed.len() - MAX_FAILED_TASKS;
                    for (_, id) in failed.into_iter().take(excess) {
                        lock.remove(&id);
                    }
                }
                Ok(true)
            }
            TaskBackend::Redis { conn, processing_key, failed_key, .. } => {
                let failed_json = serde_json::to_string(&failed_task)
                    .map_err(|e| format!("Serialization error: {}", e))?;
                let script = redis::Script::new(r#"
                    local removed = redis.call('ZREM', KEYS[1], ARGV[1])
                    if ARGV[4] == '1' and removed == 0 then
                        return 0
                    end
                    redis.call('RPUSH', KEYS[2], ARGV[2])
                    redis.call('LTRIM', KEYS[2], -tonumber(ARGV[3]), -1)
                    return 1
                "#);

                let mut con = conn.get().await?;
                let recorded: i64 = script
                    .key(processing_key)
                    .key(failed_key)
                    .arg(member)
                    .arg(failed_json)
                    .arg(MAX_FAILED_TASKS)
                    .arg(if only_if_claimed { "1" } else { "0" })
                    .invoke_async(&mut con).await
                    .map_err(|e| conn.fail("Redis failed-list error", e))?;
                Ok(recorded > 0)
            }
        }
    }

    /// Marks a claimed task as COMPLETED: it is removed from the backend and no longer tracked as in-flight.
    pub async fn complete_task(&self, task: &ScheduledTask, task_json: &str) -> Result<(), String> {
        let result = match &self.backend {
            TaskBackend::InMemory(map) => {
                map.write().await.remove(&task.id);
                Ok(())
            }
            TaskBackend::Redis { .. } => self.ack_task(task_json).await,
        };
        self.release_in_flight(&task.id);
        tracing::info!("[TaskManager] Task {} completed.", task.id);
        result
    }

    /// Marks a claimed task as FAILED: it is stored with `TaskStatus::Failed(error)` in the failed list
    /// (`agent:failed_tasks` / `agent:{namespace}:failed_tasks`, capped) and is not retried.
    pub async fn fail_task(&self, task: &ScheduledTask, task_json: &str, error: &str) -> Result<(), String> {
        tracing::warn!("[TaskManager] Task {} failed: {}", task.id, error);

        let result = match self.record_failure(task, task_json, error, false).await {
            Ok(_) => Ok(()),
            Err(e) => {
                // The failure could not be persisted; at least make sure the task is not executed again.
                let _ = self.ack_task(task_json).await;
                Err(e)
            }
        };
        self.release_in_flight(&task.id);
        result
    }

    /// Gives a claimed task back WITHOUT having run it: it returns to the queue with its
    /// original due time and unchanged `attempts`, for this or any other daemon.
    pub async fn release_task(&self, task: &ScheduledTask, task_json: &str) -> Result<(), String> {
        let result = match &self.backend {
            TaskBackend::InMemory(map) => {
                if let Some(stored) = map.write().await.get_mut(&task.id) {
                    stored.status = TaskStatus::Pending;
                }
                Ok(())
            }
            TaskBackend::Redis { conn, queue_key, processing_key, .. } => {
                // ZREM + ZADD in one script: a crash in between must not lose the task.
                let script = redis::Script::new(r#"
                    if redis.call('ZREM', KEYS[2], ARGV[1]) > 0 then
                        redis.call('ZADD', KEYS[1], ARGV[2], ARGV[1])
                        return 1
                    end
                    return 0
                "#);
                match conn.get().await {
                    Ok(mut con) => script
                        .key(queue_key)
                        .key(processing_key)
                        .arg(task_json)
                        .arg(task.execute_at.timestamp())
                        .invoke_async::<_, i64>(&mut con).await
                        .map(|_| ())
                        // Not released: it stays in the processing set and is recovered as a zombie.
                        .map_err(|e| conn.fail("Redis release error", e)),
                    Err(e) => Err(e),
                }
            }
        };
        self.release_in_flight(&task.id);
        tracing::warn!("[TaskManager] Task {} was NOT executed and went back to the queue.", task.id);
        result
    }

    /// Most recent failed tasks (oldest first), at most `limit`.
    pub async fn get_failed_tasks(&self, limit: usize) -> Result<Vec<ScheduledTask>, String> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        match &self.backend {
            TaskBackend::InMemory(map) => {
                let lock = map.read().await;
                let mut failed: Vec<ScheduledTask> = lock
                    .values()
                    .filter(|t| matches!(t.status, TaskStatus::Failed(_)))
                    .cloned()
                    .collect();
                failed.sort_by_key(|t| t.created_at);
                let skip = failed.len().saturating_sub(limit);
                Ok(failed.into_iter().skip(skip).collect())
            }
            TaskBackend::Redis { conn, failed_key, .. } => {
                let mut con = conn.get().await?;
                let start = -(limit.min(MAX_FAILED_TASKS) as isize);
                let entries: Vec<String> = con.lrange(failed_key, start, -1).await
                    .map_err(|e| conn.fail("Redis LRANGE error", e))?;
                Ok(entries
                    .iter()
                    .filter_map(|entry| serde_json::from_str::<ScheduledTask>(entry).ok())
                    .collect())
            }
        }
    }

    /// Legacy status API (pair it with `ack_task`). Prefer `complete_task` / `fail_task`.
    pub async fn update_status(&self, task: &ScheduledTask, new_status: TaskStatus) {
        match &new_status {
            TaskStatus::Completed => {
                self.release_in_flight(&task.id);
                if let TaskBackend::InMemory(map) = &self.backend {
                    map.write().await.remove(&task.id);
                }
                tracing::info!("[TaskManager] Task {} completed.", task.id);
            }
            TaskStatus::Failed(err) => {
                self.release_in_flight(&task.id);
                tracing::warn!("[TaskManager] Task {} failed: {}", task.id, err);
                if let Err(e) = self.record_failure(task, "", err, false).await {
                    tracing::error!("[TaskManager] Could not record failure of task {}: {}", task.id, e);
                }
            }
            _ => {
                if let TaskBackend::InMemory(map) = &self.backend {
                    let mut lock = map.write().await;
                    if let Some(t) = lock.get_mut(&task.id) {
                        t.status = new_status.clone();
                    }
                }
            }
        }
    }

    pub fn start_daemon<F>(self, executor: F) -> DaemonHandle
    where
    F: Fn(ScheduledTask) -> TaskFuture + Send + Sync + Clone + 'static
    {
        let manager = self.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = stop.clone();

        let join = tokio::spawn(async move {
            tracing::info!("[Daemon] Background task manager started.");
            let heartbeat_every = manager.heartbeat_interval();
            let mut last_heartbeat = Instant::now();
            let mut failed_polls: u64 = 0;
            let mut last_poll_error_log: Option<Instant> = None;

            let mut draining = false;
            let mut last_capacity_log: Option<Instant> = None;

            loop {
                sleep(if draining { Duration::from_millis(100) } else { Duration::from_secs(1) }).await;
                if !draining && stop_flag.load(Ordering::SeqCst) {
                    tracing::info!("[Daemon] Stop requested. No new tasks will be claimed.");
                    draining = true;
                }
                if draining && manager.in_flight_count() == 0 {
                    break;
                }

                // Keep long-running tasks alive in the processing set so nobody re-queues them.
                // This goes on after a stop request: a task that outlives `stop()` / the
                // shutdown grace must not be run a second time by another consumer.
                if last_heartbeat.elapsed() >= heartbeat_every {
                    last_heartbeat = Instant::now();
                    if let Err(e) = manager.heartbeat().await {
                        tracing::warn!("[Daemon] {}", e);
                    }
                }
                if draining {
                    continue;
                }

                let capacity = manager.max_concurrent_tasks.saturating_sub(manager.in_flight_count());
                if capacity == 0 {
                    // Not silent: callbacks that never return would otherwise stop the
                    // scheduler without a single log line.
                    let should_log = last_capacity_log
                        .map(|logged_at| logged_at.elapsed() >= Duration::from_secs(60))
                        .unwrap_or(true);
                    if should_log {
                        last_capacity_log = Some(Instant::now());
                        let oldest = manager
                            .oldest_in_flight()
                            .map(|(id, running)| format!(" The oldest one ({}) has been running for {} s.", id, running.as_secs()))
                            .unwrap_or_default();
                        tracing::warn!(
                            "[Daemon] All {} task slots are busy: no new task is started until one of the running tasks returns.{} A task callback that never returns blocks its slot forever (max_concurrent_tasks raises the limit).",
                            manager.max_concurrent_tasks, oldest
                        );
                    }
                    continue;
                }
                last_capacity_log = None;

                let due_tasks = match manager.claim_due_tasks(capacity).await {
                    Ok(tasks) => {
                        if failed_polls > 0 {
                            tracing::info!("[Daemon] Task backend is reachable again.");
                            failed_polls = 0;
                            last_poll_error_log = None;
                        }
                        tasks
                    }
                    Err(e) => {
                        // Log the first failure and then once a minute, not every second
                        // (wall clock, not poll count: a failing poll can take several seconds).
                        let should_log = match last_poll_error_log {
                            Some(logged_at) => logged_at.elapsed() >= Duration::from_secs(60),
                            None => true,
                        };
                        if should_log {
                            last_poll_error_log = Some(Instant::now());
                            tracing::error!("[Daemon] Cannot poll the task backend, scheduled tasks are NOT running: {}", e);
                        }
                        failed_polls += 1;
                        continue;
                    }
                };

                for (task, task_json) in due_tasks {
                    tracing::info!("[Daemon] Task triggered: {}", task.id);

                    let manager_clone = manager.clone();
                    let stop_claiming = stop_flag.clone();
                    let executor_result_future = executor(task.clone());

                    tokio::spawn(async move {
                        // Run in its own task so a panic becomes a failure instead of a task stuck in-flight.
                        let result = match tokio::spawn(executor_result_future).await {
                            Ok(result) => result,
                            Err(join_err) => Err(format!("Task executor panicked: {}", join_err)),
                        };

                        let finished = match result {
                            Ok(_) => manager_clone.complete_task(&task, &task_json).await,
                            Err(e) => match not_executed_reason(&e) {
                                Some(reason) => {
                                    // The executor's host is going away: this daemon cannot
                                    // run anything any more, so it must not claim the task again.
                                    tracing::warn!("[Daemon] Task {} could not be executed ({}); the daemon stops claiming tasks.", task.id, reason);
                                    stop_claiming.store(true, Ordering::SeqCst);
                                    manager_clone.release_task(&task, &task_json).await
                                }
                                None => manager_clone.fail_task(&task, &task_json, &e).await,
                            },
                        };
                        if let Err(e) = finished {
                            tracing::error!("[Daemon] Could not finalize task {}: {}", task.id, e);
                        }
                    });
                }
            }
        });

        DaemonHandle { stop, manager: self, join }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use std::sync::atomic::AtomicUsize;

    fn fixed_now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 9, 19, 12, 0, 0).unwrap()
    }

    fn calc(execute_at: Option<&str>, delay: Option<i64>) -> Result<DateTime<Utc>, String> {
        ScheduledTask::calculate_time_at(fixed_now(), execute_at, delay)
    }

    #[test]
    fn delay_is_added_to_now() {
        assert_eq!(calc(None, Some(7200)).unwrap(), fixed_now() + ChronoDuration::seconds(7200));
        assert_eq!(calc(None, Some(0)).unwrap(), fixed_now());
        // Empty execute_at is what LLMs send for "unused".
        assert_eq!(calc(Some("  "), Some(10)).unwrap(), fixed_now() + ChronoDuration::seconds(10));
    }

    #[test]
    fn huge_or_negative_delay_is_an_error_not_a_panic() {
        for secs in [10_000_000_000_000_i64, 9_000_000_000_000_000_000, i64::MAX, MAX_DELAY_SECS + 1] {
            assert!(calc(None, Some(secs)).is_err(), "delay {} must be rejected", secs);
        }
        assert!(calc(None, Some(-5)).unwrap_err().contains("negative"));
        assert!(calc(None, Some(i64::MIN)).is_err());
        assert!(calc(None, Some(MAX_DELAY_SECS)).is_ok());
        // The public constructors go through the same path.
        assert!(ScheduledTask::new_autonomous("p".into(), None, Some(i64::MAX)).is_err());
        assert!(ScheduledTask::new_tool_execution("t".into(), json!({}), None, Some(-1)).is_err());
    }

    #[test]
    fn missing_or_conflicting_time_arguments_are_rejected() {
        assert!(calc(None, None).is_err());
        assert!(calc(Some(""), None).is_err());
        assert!(calc(Some("2026-09-20T10:00:00Z"), Some(10)).unwrap_err().contains("not both"));
    }

    #[test]
    fn timestamps_with_offset_are_converted_to_utc() {
        let expected = Utc.with_ymd_and_hms(2026, 9, 20, 10, 0, 0).unwrap();
        assert_eq!(calc(Some("2026-09-20T10:00:00Z"), None).unwrap(), expected);
        assert_eq!(calc(Some("2026-09-20T13:00:00+03:00"), None).unwrap(), expected);
    }

    #[test]
    fn timezone_less_timestamps_are_interpreted_as_utc() {
        let expected = Utc.with_ymd_and_hms(2026, 9, 20, 10, 0, 0).unwrap();
        for iso in ["2026-09-20T10:00:00", "2026-09-20 10:00:00", "2026-09-20T10:00", "2026-09-20 10:00", "2026-09-20T10:00:00.000"] {
            assert_eq!(calc(Some(iso), None).unwrap(), expected, "format: {}", iso);
        }
        assert_eq!(
            calc(Some("2026-09-20"), None).unwrap(),
            Utc.with_ymd_and_hms(2026, 9, 20, 0, 0, 0).unwrap()
        );
    }

    #[test]
    fn past_far_future_and_garbage_dates_are_rejected() {
        assert!(calc(Some("2020-01-01T00:00:00Z"), None).unwrap_err().contains("in the past"));
        assert!(calc(Some("2999-01-01T00:00:00Z"), None).unwrap_err().contains("too far"));
        // A few seconds of latency must not turn "now" into an error.
        assert!(calc(Some("2026-09-19T11:59:30Z"), None).is_ok());
        let err = calc(Some("next tuesday"), None).unwrap_err();
        assert!(err.contains("Expected ISO 8601"), "unhelpful error: {}", err);
    }

    #[test]
    fn legacy_task_json_without_owner_still_deserializes() {
        let legacy = r#"{"id":"abc","action":{"type":"AutonomousGoal","prompt":"p"},"execute_at":"2026-09-20T10:00:00Z","status":"Pending","created_at":"2026-09-19T10:00:00Z"}"#;
        let task: ScheduledTask = serde_json::from_str(legacy).unwrap();
        assert_eq!(task.owner, None);
        assert_eq!(task.attempts, 0);

        // Tasks without owner/attempts keep the legacy wire format.
        let json = serde_json::to_string(&task).unwrap();
        assert!(!json.contains("owner") && !json.contains("attempts"));

        let mut owned = task.clone();
        owned.owner = Some("Devops_Assistant".to_string());
        owned.attempts = 2;
        let back: ScheduledTask = serde_json::from_str(&serde_json::to_string(&owned).unwrap()).unwrap();
        assert_eq!(back.owner.as_deref(), Some("Devops_Assistant"));
        assert_eq!(back.attempts, 2);
    }

    #[test]
    fn redis_keys_are_namespaced_per_agent() {
        assert_eq!(
            redis_keys(None),
            ("agent:task_queue".to_string(), "agent:task_processing".to_string(), "agent:failed_tasks".to_string())
        );
        let (queue, processing, failed) = redis_keys(Some("Devops_Assistant"));
        assert_eq!(queue, "agent:Devops_Assistant:task_queue");
        assert_eq!(processing, "agent:Devops_Assistant:task_processing");
        assert_eq!(failed, "agent:Devops_Assistant:failed_tasks");
        // Blank namespaces fall back to the legacy keys.
        assert_eq!(normalize_namespace(Some("  ")), None);
        assert_eq!(normalize_namespace(Some(" a ")), Some("a".to_string()));
    }

    #[tokio::test]
    async fn in_memory_lifecycle_add_due_complete() {
        let manager = TaskManager::in_memory(Some("System_Assistant"));
        assert!(!manager.is_redis());

        let due = ScheduledTask::new_autonomous("now".into(), None, Some(0)).unwrap();
        let later = ScheduledTask::new_autonomous("later".into(), None, Some(3600)).unwrap();
        manager.add_task(due.clone()).await.unwrap();
        manager.add_task(later.clone()).await.unwrap();

        let claimed = manager.get_due_tasks().await.unwrap();
        assert_eq!(claimed.len(), 1);
        assert_eq!(claimed[0].0.id, due.id);
        assert_eq!(claimed[0].0.status, TaskStatus::InProgress);
        assert_eq!(claimed[0].0.owner.as_deref(), Some("System_Assistant"));
        assert_eq!(manager.in_flight_count(), 1);

        // A running task is never handed out twice.
        assert!(manager.get_due_tasks().await.unwrap().is_empty());

        manager.complete_task(&claimed[0].0, &claimed[0].1).await.unwrap();
        assert_eq!(manager.in_flight_count(), 0);
        assert!(manager.get_due_tasks().await.unwrap().is_empty());
        assert!(manager.get_failed_tasks(10).await.unwrap().is_empty());

        if let TaskBackend::InMemory(map) = &manager.backend {
            let lock = map.read().await;
            assert!(!lock.contains_key(&due.id), "completed tasks must not pile up in memory");
            assert!(lock.contains_key(&later.id));
        }
    }

    #[tokio::test]
    async fn in_memory_lifecycle_add_due_fail() {
        let manager = TaskManager::in_memory(None);
        let task = ScheduledTask::new_tool_execution("send_mail".into(), json!({"to": "x"}), None, Some(0)).unwrap();
        manager.add_task(task.clone()).await.unwrap();

        let claimed = manager.get_due_tasks().await.unwrap();
        assert_eq!(claimed.len(), 1);
        manager.fail_task(&claimed[0].0, &claimed[0].1, "smtp down").await.unwrap();

        assert_eq!(manager.in_flight_count(), 0);
        let failed = manager.get_failed_tasks(10).await.unwrap();
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].id, task.id);
        assert_eq!(failed[0].status, TaskStatus::Failed("smtp down".to_string()));
        // Failed tasks are not retried.
        assert!(manager.get_due_tasks().await.unwrap().is_empty());

        // The legacy API reaches the same failed list.
        let legacy = ScheduledTask::new_autonomous("p".into(), None, Some(0)).unwrap();
        manager.add_task(legacy.clone()).await.unwrap();
        let claimed = manager.get_due_tasks().await.unwrap();
        manager.ack_task(&claimed[0].1).await.unwrap();
        manager.update_status(&claimed[0].0, TaskStatus::Failed("boom".into())).await;
        assert_eq!(manager.get_failed_tasks(10).await.unwrap().len(), 2);
        assert_eq!(manager.get_failed_tasks(1).await.unwrap().len(), 1);
        assert_eq!(manager.in_flight_count(), 0);
    }

    #[tokio::test]
    async fn claim_limit_is_respected_and_oldest_first() {
        let manager = TaskManager::in_memory(None);
        let mut ids = Vec::new();
        for i in 0..5 {
            let mut task = ScheduledTask::new_autonomous(format!("t{}", i), None, Some(0)).unwrap();
            task.execute_at = fixed_now() - ChronoDuration::days(365) + ChronoDuration::seconds(i);
            ids.push(task.id.clone());
            manager.add_task(task).await.unwrap();
        }

        let first = manager.claim_due_tasks(2).await.unwrap();
        assert_eq!(first.iter().map(|(t, _)| t.id.clone()).collect::<Vec<_>>(), ids[0..2].to_vec());
        let rest = manager.claim_due_tasks(10).await.unwrap();
        assert_eq!(rest.iter().map(|(t, _)| t.id.clone()).collect::<Vec<_>>(), ids[2..5].to_vec());
        assert_eq!(manager.in_flight_count(), 5);
    }

    #[tokio::test]
    async fn connect_reports_unreachable_redis_instead_of_pretending() {
        // Port 1 on loopback: nothing listens there, the connection is refused immediately.
        let started = Instant::now();
        let result = TaskManager::connect("redis://127.0.0.1:1", Some("agent")).await;
        assert!(result.is_err(), "an unreachable Redis must not be reported as connected");
        assert!(started.elapsed() < REDIS_SETUP_TIMEOUT + Duration::from_secs(2));
        assert!(TaskManager::connect("not a url", None).await.is_err());

        // The explicit fallback keeps working, in memory.
        let manager = TaskManager::connect_or_in_memory("redis://127.0.0.1:1", Some("agent")).await;
        assert!(!manager.is_redis());
        assert_eq!(manager.namespace(), Some("agent"));
        let task = ScheduledTask::new_autonomous("p".into(), None, Some(0)).unwrap();
        manager.add_task(task).await.unwrap();
        assert_eq!(manager.get_due_tasks().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn daemon_marks_failures_and_panics_as_failed() {
        let manager = TaskManager::in_memory(None).with_max_concurrent_tasks(4);
        let ok_task = ScheduledTask::new_autonomous("ok".into(), None, Some(0)).unwrap();
        let err_task = ScheduledTask::new_autonomous("err".into(), None, Some(0)).unwrap();
        let panic_task = ScheduledTask::new_autonomous("panic".into(), None, Some(0)).unwrap();
        for task in [&ok_task, &err_task, &panic_task] {
            manager.add_task(task.clone()).await.unwrap();
        }

        let runs = Arc::new(AtomicUsize::new(0));
        let runs_clone = runs.clone();
        let handle = manager.clone().start_daemon(move |task: ScheduledTask| -> TaskFuture {
            let runs = runs_clone.clone();
            Box::pin(async move {
                runs.fetch_add(1, Ordering::SeqCst);
                match task.action {
                    TaskAction::AutonomousGoal { prompt } if prompt == "err" => Err("executor error".to_string()),
                    TaskAction::AutonomousGoal { prompt } if prompt == "panic" => panic!("executor panic"),
                    _ => Ok(()),
                }
            })
        });

        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if runs.load(Ordering::SeqCst) == 3 && manager.in_flight_count() == 0 {
                break;
            }
            sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(handle.shutdown(Duration::from_secs(2)).await, 0);

        assert_eq!(runs.load(Ordering::SeqCst), 3, "every task runs exactly once");
        let failed = manager.get_failed_tasks(10).await.unwrap();
        let mut failed_ids: Vec<String> = failed.iter().map(|t| t.id.clone()).collect();
        failed_ids.sort();
        let mut expected = vec![err_task.id.clone(), panic_task.id.clone()];
        expected.sort();
        assert_eq!(failed_ids, expected);
        assert!(failed.iter().any(|t| matches!(&t.status, TaskStatus::Failed(e) if e.contains("panicked"))));
    }

    /// Needs a throwaway Redis: `REDIS_TEST_URL=redis://127.0.0.1:6390 cargo test -- --ignored`.
    /// NEVER point it at a Redis that holds real data (the test deletes its own namespaced keys only).
    #[tokio::test]
    #[ignore]
    async fn redis_running_task_is_not_requeued_but_abandoned_one_is() {
        let url = match std::env::var("REDIS_TEST_URL") {
            Ok(url) => url,
            Err(_) => return,
        };
        let ns = format!("test_{}", Uuid::new_v4());
        let (queue_key, processing_key, failed_key) = redis_keys(Some(&ns));
        let worker = TaskManager::connect(&url, Some(&ns)).await.unwrap().with_processing_timeout(1);
        let other_daemon = TaskManager::connect(&url, Some(&ns)).await.unwrap().with_processing_timeout(1);

        let task = ScheduledTask::new_autonomous("long".into(), None, Some(0)).unwrap();
        worker.add_task(task.clone()).await.unwrap();
        let claimed = worker.get_due_tasks().await.unwrap();
        assert_eq!(claimed.len(), 1);
        assert_eq!(claimed[0].0.owner.as_deref(), Some(ns.as_str()));

        // Older than the timeout, but still running in `worker`: its own poll must not re-queue it...
        sleep(Duration::from_millis(2100)).await;
        assert!(worker.get_due_tasks().await.unwrap().is_empty());
        // ...and with a heartbeat a second daemon leaves it alone as well.
        sleep(Duration::from_millis(2100)).await;
        worker.heartbeat().await.unwrap();
        assert!(other_daemon.get_due_tasks().await.unwrap().is_empty());

        // Without heartbeats (worker died) the other daemon takes over, with the attempt counter bumped.
        sleep(Duration::from_millis(2100)).await;
        let retried = other_daemon.get_due_tasks().await.unwrap();
        assert_eq!(retried.len(), 1);
        assert_eq!(retried[0].0.id, task.id);
        assert_eq!(retried[0].0.attempts, 1);

        other_daemon.fail_task(&retried[0].0, &retried[0].1, "boom").await.unwrap();
        let failed = other_daemon.get_failed_tasks(10).await.unwrap();
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].status, TaskStatus::Failed("boom".to_string()));

        if let TaskBackend::Redis { conn, .. } = &other_daemon.backend {
            let mut con = conn.get().await.unwrap();
            let in_processing: i64 = con.zcard(&processing_key).await.unwrap();
            assert_eq!(in_processing, 0);
            let _: () = con.del(&[&queue_key, &processing_key, &failed_key]).await.unwrap();
        }
    }

    /// Same requirements as above (`REDIS_TEST_URL`). Only the manager's own connection is killed.
    #[tokio::test]
    #[ignore]
    async fn redis_connection_is_re_established_after_it_was_dropped() {
        let url = match std::env::var("REDIS_TEST_URL") {
            Ok(url) => url,
            Err(_) => return,
        };
        let ns = format!("test_{}", Uuid::new_v4());
        let (queue_key, processing_key, failed_key) = redis_keys(Some(&ns));
        let manager = TaskManager::connect(&url, Some(&ns)).await.unwrap();

        let client_id: i64 = match &manager.backend {
            TaskBackend::Redis { conn, .. } => {
                redis::cmd("CLIENT").arg("ID").query_async(&mut conn.get().await.unwrap()).await.unwrap()
            }
            TaskBackend::InMemory(_) => unreachable!(),
        };
        let admin = redis::Client::open(url.as_str()).unwrap();
        let mut admin_con = admin.get_multiplexed_async_connection().await.unwrap();
        let killed: i64 = redis::cmd("CLIENT").arg("KILL").arg("ID").arg(client_id)
            .query_async(&mut admin_con).await.unwrap();
        assert_eq!(killed, 1);

        // The first command may still hit the dead socket; after that the manager must have reconnected.
        let mut queued = false;
        for _ in 0..10 {
            let task = ScheduledTask::new_autonomous("p".into(), None, Some(0)).unwrap();
            if manager.add_task(task).await.is_ok() {
                queued = true;
                break;
            }
            sleep(Duration::from_millis(300)).await;
        }
        assert!(queued, "the connection was never re-established");
        assert_eq!(manager.get_due_tasks().await.unwrap().len(), 1);

        let _: () = admin_con.del(&[&queue_key, &processing_key, &failed_key]).await.unwrap();
    }
    #[tokio::test]
    async fn task_that_could_not_be_executed_goes_back_to_the_queue() {
        let manager = TaskManager::in_memory(None);
        let task = ScheduledTask::new_autonomous("p".into(), None, Some(0)).unwrap();
        manager.add_task(task.clone()).await.unwrap();

        let attempts = Arc::new(AtomicUsize::new(0));
        let seen = attempts.clone();
        let handle = manager.clone().start_daemon(move |_task: ScheduledTask| -> TaskFuture {
            let seen = seen.clone();
            Box::pin(async move {
                seen.fetch_add(1, Ordering::SeqCst);
                Err(task_not_executed("host is shutting down"))
            })
        });

        // The daemon stops claiming on its own; the task is neither failed nor lost.
        let deadline = Instant::now() + Duration::from_secs(10);
        while handle.is_running() && Instant::now() < deadline {
            sleep(Duration::from_millis(100)).await;
        }
        assert!(!handle.is_running(), "the daemon must stop claiming tasks");
        sleep(Duration::from_millis(1500)).await;
        assert_eq!(attempts.load(Ordering::SeqCst), 1, "the task must not be claimed in a loop");
        assert_eq!(handle.shutdown(Duration::from_secs(2)).await, 0);

        assert!(manager.get_failed_tasks(10).await.unwrap().is_empty());
        let again = manager.get_due_tasks().await.unwrap();
        assert_eq!(again.len(), 1);
        assert_eq!(again[0].0.id, task.id);
        assert_eq!(again[0].0.attempts, 0);
    }

    #[tokio::test]
    async fn oldest_in_flight_task_is_reported() {
        let manager = TaskManager::in_memory(None);
        assert!(manager.oldest_in_flight().is_none());

        let first = ScheduledTask::new_autonomous("first".into(), None, Some(0)).unwrap();
        manager.add_task(first.clone()).await.unwrap();
        assert_eq!(manager.get_due_tasks().await.unwrap().len(), 1);
        sleep(Duration::from_millis(60)).await;
        let second = ScheduledTask::new_autonomous("second".into(), None, Some(0)).unwrap();
        manager.add_task(second).await.unwrap();
        assert_eq!(manager.get_due_tasks().await.unwrap().len(), 1);

        let (id, running) = manager.oldest_in_flight().unwrap();
        assert_eq!(id, first.id);
        assert!(running >= Duration::from_millis(50));
    }

    /// `REDIS_TEST_URL` (throwaway Redis). A task that outlives `shutdown(grace)` keeps its
    /// heartbeat, so a second consumer of the same queue does not run it again.
    #[tokio::test]
    #[ignore]
    async fn redis_task_that_outlives_the_shutdown_grace_is_not_run_twice() {
        let url = match std::env::var("REDIS_TEST_URL") {
            Ok(url) => url,
            Err(_) => return,
        };
        let ns = format!("test_{}", Uuid::new_v4());
        let (queue_key, processing_key, failed_key) = redis_keys(Some(&ns));
        let worker = TaskManager::connect(&url, Some(&ns)).await.unwrap().with_processing_timeout(3);
        let other = TaskManager::connect(&url, Some(&ns)).await.unwrap().with_processing_timeout(3);

        let executions = Arc::new(AtomicUsize::new(0));
        let executor = |executions: Arc<AtomicUsize>| {
            move |_task: ScheduledTask| -> TaskFuture {
                let executions = executions.clone();
                Box::pin(async move {
                    executions.fetch_add(1, Ordering::SeqCst);
                    sleep(Duration::from_secs(8)).await;
                    Ok(())
                })
            }
        };

        worker.add_task(ScheduledTask::new_autonomous("long".into(), None, Some(0)).unwrap()).await.unwrap();
        let worker_handle = worker.clone().start_daemon(executor(executions.clone()));
        let deadline = Instant::now() + Duration::from_secs(5);
        while executions.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
            sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(executions.load(Ordering::SeqCst), 1);

        // The grace period is far shorter than the task: it is abandoned by `shutdown`...
        assert_eq!(worker_handle.shutdown(Duration::from_millis(500)).await, 1);
        // ...but not by the heartbeat, so the other consumer never sees a zombie.
        let other_handle = other.clone().start_daemon(executor(executions.clone()));
        sleep(Duration::from_secs(9)).await;
        assert_eq!(executions.load(Ordering::SeqCst), 1, "the running task was executed a second time");
        assert_eq!(worker.in_flight_count(), 0);
        assert_eq!(other_handle.shutdown(Duration::from_secs(2)).await, 0);

        if let TaskBackend::Redis { conn, .. } = &other.backend {
            let mut con = conn.get().await.unwrap();
            let _: () = con.del(&[&queue_key, &processing_key, &failed_key]).await.unwrap();
        }
    }

    /// `REDIS_TEST_URL` (throwaway Redis). The connection goes through a local TCP proxy that
    /// can turn into a black hole: established connections stay open but nothing is forwarded
    /// any more (half-open connection), while NEW connections work.
    #[tokio::test]
    #[ignore]
    async fn redis_connection_is_rebuilt_after_a_timed_out_command() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let url = match std::env::var("REDIS_TEST_URL") {
            Ok(url) => url,
            Err(_) => return,
        };
        let upstream = url
            .trim_start_matches("redis://")
            .trim_end_matches('/')
            .to_string();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_port = listener.local_addr().unwrap().port();
        // Connections accepted while the generation is N are swallowed once it is > N.
        let generation = Arc::new(AtomicUsize::new(0));
        let accepted = Arc::new(AtomicUsize::new(0));
        {
            let generation = generation.clone();
            let accepted = accepted.clone();
            tokio::spawn(async move {
                loop {
                    let Ok((mut client, _)) = listener.accept().await else { break };
                    accepted.fetch_add(1, Ordering::SeqCst);
                    let born = generation.load(Ordering::SeqCst);
                    let generation = generation.clone();
                    let upstream = upstream.clone();
                    tokio::spawn(async move {
                        let Ok(mut server) = tokio::net::TcpStream::connect(&upstream).await else { return };
                        let (mut client_read, mut client_write) = client.split();
                        let (mut server_read, mut server_write) = server.split();
                        let mut to_server = [0u8; 4096];
                        let mut to_client = [0u8; 4096];
                        loop {
                            tokio::select! {
                                read = client_read.read(&mut to_server) => {
                                    let Ok(n) = read else { break };
                                    if n == 0 { break; }
                                    if generation.load(Ordering::SeqCst) > born { continue; } // black hole
                                    if server_write.write_all(&to_server[..n]).await.is_err() { break; }
                                }
                                read = server_read.read(&mut to_client) => {
                                    let Ok(n) = read else { break };
                                    if n == 0 { break; }
                                    if generation.load(Ordering::SeqCst) > born { continue; }
                                    if client_write.write_all(&to_client[..n]).await.is_err() { break; }
                                }
                            }
                        }
                    });
                }
            });
        }

        let ns = format!("test_{}", Uuid::new_v4());
        let (queue_key, processing_key, failed_key) = redis_keys(Some(&ns));
        let manager = TaskManager::connect(&format!("redis://127.0.0.1:{}/", proxy_port), Some(&ns)).await.unwrap();
        manager.add_task(ScheduledTask::new_autonomous("before".into(), None, Some(3600)).unwrap()).await.unwrap();
        let connections_before = accepted.load(Ordering::SeqCst);

        generation.fetch_add(1, Ordering::SeqCst);
        let err = manager
            .add_task(ScheduledTask::new_autonomous("lost".into(), None, Some(3600)).unwrap())
            .await
            .unwrap_err();
        assert!(err.contains("timed out"), "{}", err);

        // The very next command uses a NEW connection and works.
        manager.add_task(ScheduledTask::new_autonomous("after".into(), None, Some(3600)).unwrap()).await.unwrap();
        assert!(accepted.load(Ordering::SeqCst) > connections_before, "no new connection was opened");

        let admin = redis::Client::open(url.as_str()).unwrap();
        let mut admin_con = admin.get_multiplexed_async_connection().await.unwrap();
        let _: () = admin_con.del(&[&queue_key, &processing_key, &failed_key]).await.unwrap();
    }
}

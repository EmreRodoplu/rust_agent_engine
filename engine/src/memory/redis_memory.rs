use std::collections::HashSet;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use redis::aio::MultiplexedConnection;
use redis::{FromRedisValue, RedisError, RedisResult};
use tokio::sync::Mutex;

use super::{prune_messages_by_tokens, AgentMemory, Message};

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const DEFAULT_RESPONSE_TIMEOUT: Duration = Duration::from_secs(10);
// A connection that answered this recently is not probed again before a write.
const FRESH_CONNECTION_WINDOW: Duration = Duration::from_secs(1);

// Replaces the first ARGV[1] items of the list with ARGV[3..] and keeps every item
// that was appended after the caller took its snapshot. Returns 0 (and changes
// nothing) if the list got shorter in the meantime (cleared / rewritten).
const REPLACE_PREFIX_SCRIPT: &str = r#"
local key = KEYS[1]
local expected = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local current = redis.call('LLEN', key)
if current < expected then
    return 0
end
local tail = {}
if current > expected then
    tail = redis.call('LRANGE', key, expected, -1)
end
redis.call('DEL', key)
for i = 3, #ARGV, 500 do
    redis.call('RPUSH', key, unpack(ARGV, i, math.min(i + 499, #ARGV)))
end
for i = 1, #tail, 500 do
    redis.call('RPUSH', key, unpack(tail, i, math.min(i + 499, #tail)))
end
if ttl > 0 then
    redis.call('EXPIRE', key, ttl)
end
return 1
"#;

struct ConnSlot {
    generation: u64,
    conn: Option<MultiplexedConnection>,
}

pub struct RedisHistory {
    client: redis::Client,
    // A MultiplexedConnection never reconnects on its own (redis 0.25), so the cached
    // connection is dropped on connection-level errors and re-established lazily.
    conn: Mutex<ConnSlot>,
    // Milliseconds (since `created`) of the last command the server answered.
    created: Instant,
    last_ok_ms: AtomicU64,
    prefix: String,
    ttl_seconds: Option<usize>,
    connect_timeout: Duration,
    response_timeout: Duration,
}

// `EXPIRE key 0` deletes the key immediately, so a TTL of 0 means "no expiry".
fn normalize_ttl(ttl_seconds: Option<usize>) -> Option<usize> {
    ttl_seconds.filter(|ttl| *ttl > 0)
}

// The cached connection is unusable after these errors (dropped, refused, timed out...).
fn should_reconnect(e: &RedisError) -> bool {
    e.is_io_error() || e.is_unrecoverable_error()
}

// A single undeserializable record must not make the whole session unreadable.
fn parse_history_items(key: &str, items: Vec<Vec<u8>>) -> Vec<Message> {
    let mut messages = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        match serde_json::from_slice::<Message>(item) {
            Ok(msg) => messages.push(msg),
            Err(e) => {
                tracing::warn!("Skipping undeserializable record #{} in Redis key '{}': {}", index, key, e);
            }
        }
    }
    messages
}

impl RedisHistory {
    pub fn new(redis_url: &str, ttl_seconds: Option<usize>) -> anyhow::Result<Self> {
        let client = redis::Client::open(redis_url)
            .map_err(|e| anyhow::anyhow!("Redis connection failed: {}", e))?;

        Ok(Self {
            client,
            conn: Mutex::new(ConnSlot { generation: 0, conn: None }),
            created: Instant::now(),
            last_ok_ms: AtomicU64::new(0),
            prefix: "agent_session:".to_string(),
            ttl_seconds: normalize_ttl(ttl_seconds),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            response_timeout: DEFAULT_RESPONSE_TIMEOUT,
        })
    }

    /// Overrides the default connect (5s) / response (10s) timeouts.
    pub fn with_timeouts(mut self, connect_timeout: Duration, response_timeout: Duration) -> Self {
        self.connect_timeout = connect_timeout;
        self.response_timeout = response_timeout;
        self
    }

    async fn get_conn(&self) -> RedisResult<(u64, MultiplexedConnection)> {
        {
            let slot = self.conn.lock().await;
            if let Some(conn) = &slot.conn {
                return Ok((slot.generation, conn.clone()));
            }
        }

        // Connect without holding the lock, so callers do not queue up behind each
        // other's connect timeout while Redis is unreachable.
        let conn = self.client
            .get_multiplexed_async_connection_with_timeouts(self.response_timeout, self.connect_timeout)
            .await?;

        let mut slot = self.conn.lock().await;
        if let Some(existing) = &slot.conn {
            // Somebody else reconnected in the meantime: share that connection.
            return Ok((slot.generation, existing.clone()));
        }
        slot.generation += 1;
        slot.conn = Some(conn.clone());
        Ok((slot.generation, conn))
    }

    // Only drops the connection the failed command actually used, not a newer one.
    async fn invalidate_conn(&self, generation: u64) {
        let mut slot = self.conn.lock().await;
        if slot.generation == generation {
            slot.conn = None;
        }
    }

    // Runs `op` on the shared connection. On a connection-level error the cached
    // connection is dropped; idempotent operations are retried once on a fresh one
    // (not after a timeout, so an unresponsive server cannot double the wait).
    async fn exec<T, F, Fut>(&self, idempotent: bool, op: F) -> RedisResult<T>
    where
        F: Fn(MultiplexedConnection) -> Fut,
        Fut: Future<Output = RedisResult<T>>,
    {
        let mut retried = false;
        loop {
            let (generation, con) = self.get_conn().await?;
            match op(con).await {
                Ok(value) => {
                    self.last_ok_ms.store(self.created.elapsed().as_millis() as u64 + 1, Ordering::Relaxed);
                    return Ok(value);
                }
                Err(e) => {
                    if should_reconnect(&e) {
                        self.invalidate_conn(generation).await;
                        if idempotent && !retried && !e.is_timeout() {
                            retried = true;
                            continue;
                        }
                    }
                    return Err(e);
                }
            }
        }
    }

    // Non-idempotent writes (RPUSH, the prune script) are never retried, so a connection
    // that died while it was idle would make them fail: typically the FIRST write after
    // a long LLM turn, i.e. the answer the user has already seen would be lost. A PING
    // (idempotent: reconnects + retries) in front of such a write moves the failure to a
    // command that is safe to repeat. Skipped while the connection is known to be alive.
    async fn ensure_live_connection(&self) {
        let last_ok = self.last_ok_ms.load(Ordering::Relaxed);
        let now = self.created.elapsed().as_millis() as u64 + 1;
        if last_ok != 0 && now.saturating_sub(last_ok) < FRESH_CONNECTION_WINDOW.as_millis() as u64 {
            return;
        }
        // A failure here is reported by the write itself.
        let _: RedisResult<String> = self.query(&redis::cmd("PING"), true).await;
    }

    async fn query<T: FromRedisValue>(&self, cmd: &redis::Cmd, idempotent: bool) -> RedisResult<T> {
        self.exec(idempotent, |mut con| async move { cmd.query_async(&mut con).await }).await
    }

    async fn query_pipe<T: FromRedisValue>(&self, pipe: &redis::Pipeline, idempotent: bool) -> RedisResult<T> {
        self.exec(idempotent, |mut con| async move { pipe.query_async(&mut con).await }).await
    }

    fn get_key(&self, session_id: &str) -> String {
        format!("{}{}", self.prefix, session_id)
    }

    fn session_id_from_key<'a>(&self, key: &'a str) -> &'a str {
        key.strip_prefix(self.prefix.as_str()).unwrap_or(key)
    }

    async fn read_raw(&self, key: &str) -> anyhow::Result<Vec<Vec<u8>>> {
        let mut cmd = redis::cmd("LRANGE");
        cmd.arg(key).arg(0).arg(-1);
        self.query(&cmd, true).await
            .map_err(|e| anyhow::anyhow!("Failed to read from Redis: {}", e))
    }

    // Returns 0 if the list became shorter than `snapshot_len` and nothing was written.
    async fn replace_prefix(&self, key: &str, snapshot_len: usize, json_msgs: Vec<String>) -> RedisResult<i64> {
        let mut cmd = redis::cmd("EVAL");
        cmd.arg(REPLACE_PREFIX_SCRIPT)
            .arg(1)
            .arg(key)
            .arg(snapshot_len)
            .arg(self.ttl_seconds.unwrap_or(0))
            .arg(json_msgs);

        // Not idempotent (a blind retry could duplicate the appended tail).
        self.ensure_live_connection().await;
        self.query(&cmd, false).await
    }
}

#[async_trait]
impl AgentMemory for RedisHistory {
    async fn add_message(&self, session_id: &str, msg: Message) -> anyhow::Result<()> {
        let key = self.get_key(session_id);
        let json_msg = serde_json::to_string(&msg)?;

        let mut pipe = redis::pipe();
        pipe.atomic().cmd("RPUSH").arg(&key).arg(json_msg);

        if let Some(ttl) = self.ttl_seconds {
            pipe.cmd("EXPIRE").arg(&key).arg(ttl as i64);
        }

        // RPUSH is not idempotent: never retried automatically. The probe in front of
        // it makes sure it is not sent over a connection that is already dead.
        self.ensure_live_connection().await;
        let _: () = self.query_pipe(&pipe, false).await
            .map_err(|e| anyhow::anyhow!("Failed to write to Redis: {}", e))?;

        Ok(())
    }

    async fn get_history(&self, session_id: &str) -> anyhow::Result<Vec<Message>> {
        let key = self.get_key(session_id);
        let items = self.read_raw(&key).await?;

        Ok(parse_history_items(&key, items))
    }

    async fn set_history(&self, session_id: &str, messages: Vec<Message>) -> anyhow::Result<()> {
        let key = self.get_key(session_id);
        // DEL + RPUSH + EXPIRE run in a single MULTI/EXEC block.
        let mut pipe = redis::pipe();
        pipe.atomic().cmd("DEL").arg(&key);

        if !messages.is_empty() {
            let json_msgs: Result<Vec<String>, _> = messages.iter().map(serde_json::to_string).collect();
            pipe.cmd("RPUSH").arg(&key).arg(json_msgs?);

            if let Some(ttl) = self.ttl_seconds {
                pipe.cmd("EXPIRE").arg(&key).arg(ttl as i64);
            }
        }

        let _: () = self.query_pipe(&pipe, true).await
            .map_err(|e| anyhow::anyhow!("Failed to set new history in Redis via Pipeline: {}", e))?;

        Ok(())
    }

    async fn clear(&self, session_id: &str) -> anyhow::Result<()> {
        let key = self.get_key(session_id);

        let mut cmd = redis::cmd("DEL");
        cmd.arg(&key);
        let _: () = self.query(&cmd, true).await
            .map_err(|e| anyhow::anyhow!("Failed to delete Redis key: {}", e))?;

        Ok(())
    }

    async fn get_active_sessions(&self) -> anyhow::Result<Vec<String>> {
        let pattern = format!("{}*", self.prefix);
        let mut session_ids = Vec::new();
        let mut seen = HashSet::new();
        let mut cursor: u64 = 0;

        loop {
            let mut cmd = redis::cmd("SCAN");
            cmd.arg(cursor).arg("MATCH").arg(&pattern).arg("COUNT").arg(1000);

            let (next_cursor, keys): (u64, Vec<String>) = self.query(&cmd, true).await
                .map_err(|e| anyhow::anyhow!("Failed to retrieve active sessions from Redis using SCAN: {}", e))?;

            for key in keys {
                // SCAN may return the same key more than once.
                let session_id = self.session_id_from_key(&key).to_string();
                if seen.insert(key) {
                    session_ids.push(session_id);
                }
            }

            if next_cursor == 0 {
                break;
            }
            cursor = next_cursor;
        }

        Ok(session_ids)
    }

    // Same pruning as the default implementation, but the write-back keeps messages
    // that were appended to the session while the token counting was running.
    async fn prune_by_tokens(&self, session_id: &str, max_tokens: usize) -> anyhow::Result<()> {
        let key = self.get_key(session_id);
        let items = self.read_raw(&key).await?;
        if items.is_empty() {
            return Ok(());
        }

        let snapshot_len = items.len();
        let (pruned, changed) = prune_messages_by_tokens(parse_history_items(&key, items), max_tokens);
        if !changed {
            return Ok(());
        }

        let json_msgs: Result<Vec<String>, _> = pruned.iter().map(serde_json::to_string).collect();

        match self.replace_prefix(&key, snapshot_len, json_msgs?).await {
            Ok(0) => {
                tracing::warn!("Session '{}' was modified while it was being pruned; pruning skipped.", session_id);
                Ok(())
            }
            Ok(_) => Ok(()),
            Err(e) if should_reconnect(&e) => {
                Err(anyhow::anyhow!("Failed to write pruned history to Redis: {}", e))
            }
            Err(e) => {
                // The server refused the script (e.g. scripting disabled): plain rewrite.
                tracing::warn!("Atomic prune script failed ({}); falling back to a plain history rewrite.", e);
                self.set_history(session_id, pruned).await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn ttl_zero_means_no_expiry() {
        assert_eq!(normalize_ttl(None), None);
        assert_eq!(normalize_ttl(Some(0)), None);
        assert_eq!(normalize_ttl(Some(3600)), Some(3600));

        let history = RedisHistory::new("redis://127.0.0.1:1/", Some(0)).unwrap();
        assert_eq!(history.ttl_seconds, None);
    }

    #[test]
    fn session_id_strips_the_prefix_exactly_once() {
        let history = RedisHistory::new("redis://127.0.0.1:1/", None).unwrap();
        assert_eq!(history.session_id_from_key("agent_session:abc"), "abc");
        assert_eq!(history.session_id_from_key("agent_session:agent_session:x"), "agent_session:x");
        assert_eq!(history.session_id_from_key(&history.get_key("agent_session:")), "agent_session:");
    }

    #[test]
    fn undeserializable_records_are_skipped() {
        let items = vec![
            br#"{"role":"user","content":"hi"}"#.to_vec(),
            br#"{"role":"developer","content":"x"}"#.to_vec(),
            b"not json at all".to_vec(),
            vec![0xff, 0xfe],
            br#"{"role":"assistant","content":"hello"}"#.to_vec(),
        ];
        let messages = parse_history_items("agent_session:corrupt", items);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content.as_deref(), Some("hi"));
        assert_eq!(messages[1].content.as_deref(), Some("hello"));
    }

    #[test]
    fn connection_level_errors_drop_the_cached_connection() {
        use std::io::{Error, ErrorKind};
        for kind in [ErrorKind::BrokenPipe, ErrorKind::ConnectionReset, ErrorKind::ConnectionRefused, ErrorKind::UnexpectedEof, ErrorKind::TimedOut] {
            assert!(should_reconnect(&RedisError::from(Error::from(kind))), "{:?}", kind);
        }
        let wrong_type = RedisError::from((redis::ErrorKind::TypeError, "WRONGTYPE"));
        assert!(!should_reconnect(&wrong_type));
    }

    // A server that accepts the TCP connection but never answers used to block forever.
    #[tokio::test]
    async fn unresponsive_server_fails_within_the_timeout() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let mut sockets = Vec::new();
            loop {
                if let Ok((socket, _)) = listener.accept().await {
                    sockets.push(socket); // keep it open, never reply
                }
            }
        });

        let history = RedisHistory::new(&format!("redis://127.0.0.1:{}/", port), None)
            .unwrap()
            .with_timeouts(Duration::from_millis(300), Duration::from_millis(300));

        let started = Instant::now();
        assert!(history.get_history("s1").await.is_err());
        assert!(history.add_message("s1", Message::user("hi")).await.is_err());
        assert!(started.elapsed() < Duration::from_secs(5), "took {:?}", started.elapsed());
    }

    #[tokio::test]
    async fn refused_connection_is_an_error_and_is_not_cached() {
        let port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let history = RedisHistory::new(&format!("redis://127.0.0.1:{}/", port), None).unwrap();

        assert!(history.get_active_sessions().await.is_err());
        assert!(history.conn.lock().await.conn.is_none());
    }

    // ---- Integration tests: need a THROWAWAY Redis, never point them at real data ----
    // REDIS_TEST_URL=redis://127.0.0.1:6390/ cargo test -p rust_agent_engine_core redis_memory -- --ignored

    fn test_history(ttl_seconds: Option<usize>) -> Option<RedisHistory> {
        let url = std::env::var("REDIS_TEST_URL").ok()?;
        Some(RedisHistory::new(&url, ttl_seconds).unwrap())
    }

    #[tokio::test]
    #[ignore = "requires REDIS_TEST_URL"]
    async fn redis_roundtrip_ttl_zero_and_corrupt_record() {
        let Some(history) = test_history(Some(0)) else { return };
        let session = format!("test_roundtrip_{}", uuid::Uuid::new_v4());
        let key = history.get_key(&session);

        history.add_message(&session, Message::system("sys")).await.unwrap();
        history.add_message(&session, Message::user("hi")).await.unwrap();
        // TTL 0 must not delete the session.
        assert_eq!(history.get_history(&session).await.unwrap().len(), 2);

        let mut cmd = redis::cmd("RPUSH");
        cmd.arg(&key).arg(r#"{"role":"developer","content":"x"}"#);
        let _: i64 = history.query(&cmd, false).await.unwrap();
        assert_eq!(history.get_history(&session).await.unwrap().len(), 2);

        history.set_history(&session, vec![Message::user("only")]).await.unwrap();
        let messages = history.get_history(&session).await.unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content.as_deref(), Some("only"));

        assert!(history.get_active_sessions().await.unwrap().contains(&session));
        history.set_history(&session, Vec::new()).await.unwrap();
        assert!(!history.get_active_sessions().await.unwrap().contains(&session));
        history.clear(&session).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires REDIS_TEST_URL"]
    async fn redis_ttl_is_applied_to_every_write_path() {
        let Some(history) = test_history(Some(120)) else { return };
        let session = format!("test_ttl_{}", uuid::Uuid::new_v4());
        let key = history.get_key(&session);
        let mut ttl_cmd = redis::cmd("TTL");
        ttl_cmd.arg(&key);

        history.add_message(&session, Message::user("hi")).await.unwrap();
        let ttl: i64 = history.query(&ttl_cmd, true).await.unwrap();
        assert!(ttl > 0 && ttl <= 120, "ttl = {}", ttl);

        history.set_history(&session, vec![Message::user("a"), Message::assistant("b")]).await.unwrap();
        let ttl: i64 = history.query(&ttl_cmd, true).await.unwrap();
        assert!(ttl > 0 && ttl <= 120, "ttl = {}", ttl);

        assert_eq!(history.replace_prefix(&key, 2, vec![serde_json::to_string(&Message::user("c")).unwrap()]).await.unwrap(), 1);
        let ttl: i64 = history.query(&ttl_cmd, true).await.unwrap();
        assert!(ttl > 0 && ttl <= 120, "ttl = {}", ttl);
        history.clear(&session).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires REDIS_TEST_URL"]
    async fn redis_prune_keeps_messages_appended_after_the_snapshot() {
        let Some(history) = test_history(None) else { return };
        let session = format!("test_prune_{}", uuid::Uuid::new_v4());
        let key = history.get_key(&session);

        for i in 0..5 {
            history.add_message(&session, Message::user(&format!("m{}", i))).await.unwrap();
        }
        // Snapshot saw 3 messages and pruned them down to one; m3/m4 arrived later.
        let pruned = vec![serde_json::to_string(&Message::user("pruned")).unwrap()];
        assert_eq!(history.replace_prefix(&key, 3, pruned.clone()).await.unwrap(), 1);
        let contents: Vec<String> = history.get_history(&session).await.unwrap()
            .into_iter().filter_map(|m| m.content).collect();
        assert_eq!(contents, vec!["pruned", "m3", "m4"]);

        // The list got shorter than the snapshot (cleared/rewritten): nothing is written.
        assert_eq!(history.replace_prefix(&key, 10, pruned).await.unwrap(), 0);
        assert_eq!(history.get_history(&session).await.unwrap().len(), 3);

        // End to end through prune_by_tokens.
        let big = "lorem ipsum dolor sit amet ".repeat(300);
        history.set_history(&session, vec![
            Message::system("sys"),
            Message::user("q1"),
            Message::assistant(&big),
            Message::user("q2"),
            Message::assistant("a2"),
        ]).await.unwrap();
        history.prune_by_tokens(&session, 200).await.unwrap();
        let contents: Vec<String> = history.get_history(&session).await.unwrap()
            .into_iter().filter_map(|m| m.content).collect();
        assert_eq!(contents, vec!["sys", "q2", "a2"]);
        history.clear(&session).await.unwrap();
    }

    // Spawns its own redis-server on the given port, e.g.
    // REDIS_TEST_SPAWN_PORT=6391 cargo test -p rust_agent_engine_core recovers_after_a_redis_restart -- --ignored
    #[tokio::test]
    #[ignore = "requires REDIS_TEST_SPAWN_PORT and a redis-server binary"]
    async fn recovers_after_a_redis_restart() {
        let Ok(port) = std::env::var("REDIS_TEST_SPAWN_PORT") else { return };

        async fn start(port: &str) -> std::process::Child {
            let mut child = std::process::Command::new("redis-server")
                .args(["--port", port, "--save", "", "--appendonly", "no"])
                .current_dir(std::env::temp_dir())
                .stdout(std::process::Stdio::null())
                .spawn()
                .expect("redis-server must be installed");
            for _ in 0..100 {
                if tokio::net::TcpStream::connect(format!("127.0.0.1:{}", port)).await.is_ok() {
                    return child;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            let _ = child.kill();
            let _ = child.wait();
            panic!("redis-server did not start on port {}", port);
        }

        let mut server = start(&port).await;
        let history = RedisHistory::new(&format!("redis://127.0.0.1:{}/", port), None).unwrap();
        history.add_message("s1", Message::user("hi")).await.unwrap();
        assert_eq!(history.get_history("s1").await.unwrap().len(), 1);

        server.kill().unwrap();
        server.wait().unwrap();
        let started = Instant::now();
        assert!(history.get_history("s1").await.is_err());
        assert!(started.elapsed() < Duration::from_secs(15));

        let mut server = start(&port).await;
        // First call after the restart already works (reconnect + single retry).
        let result = history.get_history("s1").await;
        let write = history.add_message("s1", Message::user("again")).await;
        let len = history.get_history("s1").await.map(|h| h.len());
        server.kill().unwrap();
        server.wait().unwrap();

        result.unwrap();
        write.unwrap();
        assert_eq!(len.unwrap(), 1);

        // The connection dies while it is IDLE (a long LLM turn) and the first operation
        // afterwards is the non-idempotent write of the answer: it must not be lost.
        let mut server = start(&port).await;
        assert!(history.get_history("s2").await.unwrap().is_empty());
        history.add_message("s2", Message::user("soru")).await.unwrap();
        server.kill().unwrap();
        server.wait().unwrap();
        let mut server = start(&port).await;
        tokio::time::sleep(FRESH_CONNECTION_WINDOW + Duration::from_millis(200)).await;
        let first_write = history.add_message("s2", Message::assistant("cevap")).await;
        let len = history.get_history("s2").await.map(|h| h.len());
        server.kill().unwrap();
        server.wait().unwrap();

        first_write.expect("first write after an idle connection loss");
        // the restart wiped the (non-persistent) server, so only the new message is there
        assert_eq!(len.unwrap(), 1);
    }
}

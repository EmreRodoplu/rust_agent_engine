use async_trait::async_trait;
use serde_json::Value;
use std::time::Duration;

use crate::error::Result;

pub mod rag_tool;
pub mod result;
pub mod schedule;

pub use result::ToolResult;

#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> String;

    fn description(&self) -> String;

    fn schema(&self) -> Value;

    async fn execute(&self, args: Value) -> Result<ToolResult>;

    
    fn timeout(&self) -> Duration {
        Duration::from_secs(30)
    }

    
    fn is_concurrency_safe(&self) -> bool {
        true
    }
}
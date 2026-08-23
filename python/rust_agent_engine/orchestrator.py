import json
import logging
from typing import Dict, Callable, Optional, Set

from ._rust_agent_engine import TaskManager, Agent

__all__ = ["AgentOrchestrator"]

logger = logging.getLogger("rust_agent_engine.orchestrator")


class AgentOrchestrator:
    def __init__(
        self,
        agent: Agent,
        redis_url: Optional[str] = "redis://localhost:6379",
        inject_scheduler: bool = True,
    ) -> None:
        """Sets up background task routing and optionally injects the scheduler tool."""
        self.agent = agent
        self.task_manager = TaskManager(redis_url)
        self.tool_registry: Dict[str, Callable] = {}
        self._injected_tools: Set[str] = set()
        if inject_scheduler:
            self._inject_scheduler_tool()

    def register_background_tool(self, name: str, func: Callable) -> None:
        """Registers tools that can be triggered by scheduled background jobs."""
        self.tool_registry[name] = func

    def _inject_scheduler_tool(self) -> None:
        """Inject schedule_task once; never register the same tool twice."""
        tool_name = "schedule_task"
        if tool_name in self._injected_tools:
            return

        def schedule_task(
            action_type: str,
            delay_in_seconds: Optional[int] = None,
            execute_at: Optional[str] = None,
            prompt: str = "",
            tool_name: str = "",
            tool_args: Optional[dict] = None,
        ) -> str:
            """
            Schedules tasks requested by the user to be executed in the future.
            MANDATORY RULE: If the user asks you to do something in the future, do not just reply
            "I will do it". YOU MUST CALL THIS TOOL.

            Args:
                action_type: 'autonomous_goal' or 'execute_tool'.
                delay_in_seconds: Preferred for relative times. Delay in seconds from now.
                execute_at: Optional exact UTC ISO 8601 datetime.
                prompt: If action_type is 'autonomous_goal', the task detail.
                tool_name: If action_type is 'execute_tool', the function name.
                tool_args: JSON arguments for the tool.
            """
            if tool_args is None:
                tool_args = {}

            try:
                if action_type == "autonomous_goal":
                    self.task_manager.add_autonomous_task(
                        prompt, execute_at, delay_in_seconds
                    )
                    return "Autonomous task successfully scheduled in the background."

                if action_type == "execute_tool":
                    args_str = json.dumps(tool_args)
                    self.task_manager.add_tool_task(
                        tool_name, args_str, execute_at, delay_in_seconds
                    )
                    return f"Tool execution ({tool_name}) successfully scheduled in the background."

                return "Error: Invalid action_type. Use 'autonomous_goal' or 'execute_tool'."
            except Exception as e:
                logger.exception("Failed to schedule task")
                return f"Failed to schedule task: {e}"

        schedule_task.__name__ = tool_name

        try:
            self.agent.register_tool(schedule_task)
            self._injected_tools.add(tool_name)
        except Exception as e:
            logger.error("Could not inject scheduler tool: %s", e)
            raise

    def start_background_engine(self) -> None:
        """Starts the Rust scheduler. Callback errors are logged and do not crash the daemon."""

        def _router_callback(
            task_id: str, action_type: str, payload: str, args_str: str
        ) -> None:
            try:
                if action_type == "autonomous_goal":
                    logger.info("[Autonomous Wake] task_id=%s", task_id)
                    try:
                        response = self.agent.run(
                            payload, session_id=f"auto_{task_id}"
                        )
                        logger.info(
                            "[Autonomous Report] task_id=%s response=%s",
                            task_id,
                            response,
                        )
                    except Exception as e:
                        logger.exception(
                            "[Autonomous Error] task_id=%s error=%s", task_id, e
                        )

                elif action_type == "execute_tool":
                    tool_name = payload.replace("functions.", "").replace("tools.", "")
                    logger.info(
                        "[Tool Triggered] tool=%s task_id=%s", tool_name, task_id
                    )
                    args = json.loads(args_str) if args_str else {}

                    func = self.tool_registry.get(tool_name)
                    if not func:
                        logger.error(
                            "[Missing Tool] tool=%s task_id=%s", tool_name, task_id
                        )
                        return

                    try:
                        func(**args)
                    except Exception as e:
                        logger.exception(
                            "[Tool Error] tool=%s task_id=%s error=%s",
                            tool_name,
                            task_id,
                            e,
                        )
                else:
                    logger.warning(
                        "Unknown action_type=%s task_id=%s", action_type, task_id
                    )
            except Exception as e:
                logger.exception(
                    "Unhandled callback failure task_id=%s error=%s", task_id, e
                )

        self.task_manager.start_daemon(_router_callback)
        logger.info("AgentOrchestrator: background Rust engine activated")
        print("AgentOrchestrator: Background Rust engine activated!")
import asyncio
import datetime
import logging
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Tuple
import typer
import uvicorn
import yaml
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from rich import print
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt
from rich.table import Table

from .logging_config import setup_logging
from .orchestrator import AgentOrchestrator
from .parser import create_agent_from_yaml, load_yaml_config, validate_config_deep,get_or_create_rag_engine
from .registry import _TOOL_REGISTRY, list_tools, load_custom_tools

console = Console()
logger = logging.getLogger("rust_agent_engine.cli")

_API_EXECUTOR = ThreadPoolExecutor(max_workers=int(os.getenv("RUST_AGENT_API_WORKERS", "8")))


def load_agent_runtime(
    agent_name: str,
    config: str,
    tools_file: Optional[str] = None,
    inject_scheduler: bool = True,
) -> Tuple[object, AgentOrchestrator, str]:
    """
    Common bootstrap used by chat / serve / daemon.
    Returns (agent, orchestrator, session_id).
    """
    if tools_file:
        load_custom_tools(tools_file)

    agent = create_agent_from_yaml(config, agent_name)
    orchestrator = AgentOrchestrator(agent, inject_scheduler=inject_scheduler)

    for tool_name, tool_func in _TOOL_REGISTRY.items():
        orchestrator.register_background_tool(tool_name, tool_func)

    session_id = "cli_session_001"
    config_path = Path(config)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f) or {}
        for agent_data in yaml_data.get("agents", []):
            if agent_data.get("name") == agent_name:
                session_id = agent_data.get("session_id", session_id)
                break

    return agent, orchestrator, session_id


app = typer.Typer(
    name="rust-agent",
    help="Rust-based autonomous AI agent engine CLI interface.",
    add_completion=False,
)

# ---------------------------------------------------------
# SUBCOMMAND GROUPS (Sub-apps)
# ---------------------------------------------------------
rag_app = typer.Typer(help="RAG (vector database and document) management operations.")
memory_app = typer.Typer(help="Manage agents' chat history and token limits.")
tools_app = typer.Typer(help="Show the status of tools registered in the system.")

app.add_typer(rag_app, name="rag")
app.add_typer(memory_app, name="memory")
app.add_typer(tools_app, name="tools")


# ---------------------------------------------------------
# ROOT-LEVEL COMMANDS
# ---------------------------------------------------------

@app.command(name="init")
def init_project():
    """Creates YAML and tool templates for a new project."""
    print("[bold blue]⚙️ Creating project templates...[/bold blue]")
    
    config_path = Path("agent_config.yml")
    tools_path = Path("custom_tools.py")
    
    if config_path.exists() or tools_path.exists():
        print("[bold red]Warning:[/bold red] 'agent_config.yml' or 'custom_tools.py' already exists in this directory. Overwrite was cancelled.")
        raise typer.Exit(code=1)

    yaml_content = """version: "1.0"

resources:
  llm_configs:
    - id: "config"
      model: ""
      base_url: ""
      api_key: "****"  # Replace with your actual API key

  memories:
    - id: "redis"
      type: "redis_memory"
      redis_url: "redis://localhost:6379"
      ttl: 3600  

tools:
  - id: "example_tool_rag"
    type: "rag"
    collection: ""
    limit: 3
    model: ""
    base_url: ""
    redis_vectorstore_url: "redis://localhost:6379" 
  
  - id: "example_tool_custom"
    type: "custom"
    name: "hello_world" # This should match the function name in custom_tools.py You can add more tools here as needed.

agents:
  - name: "System_Assistant"
    system_prompt: "
        You are a Rust-based autonomous AI agent. 
        You can use the tools defined in the configuration to assist users. 
        Always respond in a helpful and concise manner."
    llm_id: "config"
    memory_id: "redis"
    session_id: "system_assistants_session"
    tools:
        - "example_tool_rag"
        - "example_tool_custom"
"""

    tools_content = """from rust_agent_engine.registry import tool

@tool(name="hello_world")
def hello_world(name: str) -> str:
    \"\"\"Greets the user by name.\"\"\"
    return f"Hello {name}, welcome to the Rust-based AI engine!"
"""

    config_path.write_text(yaml_content, encoding="utf-8")
    tools_path.write_text(tools_content, encoding="utf-8")

    print("[green]✓ 'agent_config.yml' and 'custom_tools.py' were created successfully.[/green]")
    print("[bold yellow]💡 Tip:[/bold yellow] To test it, run the following command in the terminal:")
    print("   👉 [bold cyan]rust-agent chat --agent System_Assistant --tools-file custom_tools.py[/bold cyan]")


@app.command(name="validate")
def validate_config(
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="YAML file to validate"),
    tools_file: Optional[str] = typer.Option("custom_tools.py", "--tools-file", "-t", help="Custom tools file")
):
    """Deep-validates the YAML file and tools for CI/CD without running the agent."""
    print(f"[bold yellow]🔍 Validating: {config}[/bold yellow]")

    try:
        tools_loaded = False
        if tools_file and Path(tools_file).exists():
            count = load_custom_tools(tools_file)
            tools_loaded = True
            print(f"[green]✓ Tool file ({tools_file}) loaded ({count} tool(s)).[/green]")
            if count:
                print(f"[dim]   Tools: {', '.join(list_tools())}[/dim]")
        elif tools_file:
            print(f"[bold yellow]Warning:[/bold yellow] tools file '{tools_file}' not found; skipping tool registry checks.")

        data = load_yaml_config(config)
        errors = validate_config_deep(data, tools_loaded=tools_loaded)
        if errors:
            print("[bold red]❌ Validation failed:[/bold red]")
            for err in errors:
                print(f"  - {err}")
            raise typer.Exit(code=1)

        print("[bold green]✓ All configurations are valid (Pass).[/bold green]")

    except typer.Exit:
        raise
    except Exception as e:
        print(f"[bold red]❌ Validation error:[/bold red] {str(e)}")
        raise typer.Exit(code=1)


@app.command(name="chat")
def chat_mode(
    agent_name: str = typer.Option(..., "--agent", "-a", help="Name of the agent to chat with"),
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="Configuration file"),
    tools_file: Optional[str] = typer.Option("custom_tools.py", "--tools-file", "-t", help="Custom tools file"),
):
    """Starts an interactive terminal chat with the specified agent."""
    if not Path(config).exists():
        console.print(f"[bold red]Error:[/bold red] '{config}' was not found. Please run 'rust-agent init'.")
        raise typer.Exit(code=1)

    try:
        console.print("[bold yellow]⏳ Configuring the agent (Rust Core)...[/bold yellow]")
        ajan, _motor, session_id = load_agent_runtime(agent_name, config, tools_file)
    except ValueError as ve:
        console.print(f"[bold red]Error:[/bold red] {ve}")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(
            f"[bold red]Critical parser error:[/bold red] The agent could not be started.\nDetails: {e}"
        )
        raise typer.Exit(code=1)

    console.clear()
    console.print(f"[bold green]🤖 You started chatting with [{agent_name}].[/bold green]")
    console.print(f"[dim]Active Session ID: {session_id}[/dim]")
    console.print("[dim]Type 'exit' or 'quit' to end the conversation.[/dim]\n")

    while True:
        try:
            user_input = Prompt.ask("\n[bold cyan]👨‍💻 You[/bold cyan]")
            if user_input.lower() in ["exit", "quit", "q"]:
                console.print("[bold green]👋 Goodbye![/bold green]")
                break
            if not user_input.strip():
                continue

            console.print("[dim]The agent is thinking...[/dim]")
            current_time_utc = datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            prompt = f"[SYSTEM_NOTE: Current UTC Time is {current_time_utc}]\n\n{user_input}"
            response = ajan.run(user_input=prompt, session_id=session_id)
            console.print(f"[bold magenta]🤖 [{agent_name}]:[/bold magenta] {response}")
        except KeyboardInterrupt:
            console.print("\n[bold green]👋 Chat ended (Ctrl+C).[/bold green]")
            break
        except Exception as e:
            console.print(f"[bold red]⚠️ Engine error (Rust Core):[/bold red] {e}")


@app.command(name="daemon")
def start_daemon(
    agent_name: str = typer.Option(..., "--agent", "-a", help="Agent to run in the background"),
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="Configuration file"),
    tools_file: Optional[str] = typer.Option("custom_tools.py", "--tools-file", "-t", help="Custom tools file"),
):
    """Runs the agent in the background for scheduled (cron) tasks."""
    print(f"[bold blue]🚀 Starting '{agent_name}' in daemon mode...[/bold blue]")

    stop_event = threading.Event()

    def _handle_signal(signum, _frame):
        logger.info("Received signal %s, shutting down daemon...", signum)
        print("\n[bold yellow]🛑 Shutdown signal received...[/bold yellow]")
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        _ajan, motor, _session_id = load_agent_runtime(agent_name, config, tools_file)
        motor.start_background_engine()

        print("[bold green]✓ Agent loaded into memory. Waiting for background tasks.[/bold green]")
        print("[dim]Send SIGINT/SIGTERM (Ctrl+C) for graceful stop.[/dim]")

        while not stop_event.is_set():
            time.sleep(0.5)

        print("[bold yellow]🛑 Daemon stopped gracefully.[/bold yellow]")
    except Exception as e:
        print(f"[bold red]Error:[/bold red] Daemon could not be started. {e}")
        raise typer.Exit(code=1)


@app.command(name="serve")
def serve_api(
    agent_name: str = typer.Option(..., "--agent", "-a", help="Name of the agent to expose"),
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="Configuration file"),
    tools_file: str = typer.Option("custom_tools.py", "--tools-file", "-t", help="Custom tools file"),
    port: int = typer.Option(8000, "--port", "-p", help="FastAPI server port"),
    host: str = typer.Option("0.0.0.0", "--host", help="Server host address"),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        help="Required API key for /api/chat. Falls back to RUST_AGENT_API_KEY env var.",
    ),
    request_timeout: float = typer.Option(
        120.0,
        "--timeout",
        help="Max seconds allowed for a single agent.run call",
    ),
):
    """Exposes the agent as a REST API via FastAPI (non-blocking agent calls)."""
    resolved_api_key = api_key or os.getenv("RUST_AGENT_API_KEY")

    try:
        print(f"[bold yellow]⏳ Preparing '{agent_name}' for FastAPI...[/bold yellow]")
        ajan, _motor, _default_session = load_agent_runtime(agent_name, config, tools_file)
    except Exception as e:
        print(f"[bold red]Critical error:[/bold red] The agent could not be started. Details: {e}")
        raise typer.Exit(code=1)

    api_app = FastAPI(
        title=f"{agent_name} API",
        description="REST API generated by Rust-Agent Engine.",
        version="1.0.0",
    )

    class ChatRequest(BaseModel):
        query: str = Field(..., min_length=1)
        session_id: str = Field(..., min_length=1)

    class ChatResponse(BaseModel):
        response: str
        agent_name: str

    async def verify_api_key(authorization: Optional[str] = Header(default=None)):
        if not resolved_api_key:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
        token = authorization.removeprefix("Bearer ").strip()
        if token != resolved_api_key:
            raise HTTPException(status_code=403, detail="Invalid API key")

    def _run_agent_blocking(query: str, session_id: str) -> str:
        now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        prompt = f"[SYSTEM_NOTE: Current UTC Time is {now_utc}]\n\n{query}"
        return ajan.run(user_input=prompt, session_id=session_id)

    @api_app.post("/api/chat", response_model=ChatResponse)
    async def chat_endpoint(
        request: ChatRequest,
        _: None = Depends(verify_api_key),
    ):
        loop = asyncio.get_running_loop()
        try:
            cevap = await asyncio.wait_for(
                loop.run_in_executor(
                    _API_EXECUTOR,
                    _run_agent_blocking,
                    request.query,
                    request.session_id,
                ),
                timeout=request_timeout,
            )
            return ChatResponse(response=cevap, agent_name=agent_name)
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail=f"Agent run timed out after {request_timeout} seconds",
            )
        except Exception as e:
            logger.exception("Agent run failed")
            raise HTTPException(status_code=500, detail="Agent execution failed") from e

    @api_app.get("/api/health")
    async def health_check():
        """Liveness: process is up."""
        return {
            "status": "ok",
            "engine": "rust_agent_engine",
            "agent": agent_name,
            "auth_enabled": bool(resolved_api_key),
        }

    @api_app.get("/api/ready")
    async def readiness_check():
        """
        Readiness: agent is loaded and (best-effort) memory is reachable.
        Returns 503 when not ready so orchestrators can gate traffic.
        """
        checks = {
            "agent_loaded": ajan is not None,
            "auth_configured": bool(resolved_api_key),
        }
        try:
            sessions = ajan.get_active_sessions()
            checks["memory_reachable"] = True
            checks["active_sessions"] = len(sessions) if sessions is not None else 0
        except Exception as e:
            logger.warning("Readiness memory probe failed: %s", e)
            checks["memory_reachable"] = False

        ready = checks.get("agent_loaded") and checks.get("memory_reachable", False)
        body = {
            "status": "ready" if ready else "not_ready",
            "engine": "rust_agent_engine",
            "agent": agent_name,
            "checks": checks,
        }
        if not ready:
            raise HTTPException(status_code=503, detail=body)
        return body

    if not resolved_api_key:
        print(
            "[bold yellow]⚠️  API auth disabled (no --api-key / RUST_AGENT_API_KEY). "
            "Do not expose this publicly.[/bold yellow]"
        )
    else:
        print("[bold green]✓ API key auth enabled for /api/chat[/bold green]")

    print(f"[bold magenta]🌐 Starting FastAPI server at http://{host}:{port}...[/bold magenta]")
    print(f"👉 [dim]Swagger UI: http://{host}:{port}/docs[/dim]")
    uvicorn.run(api_app, host=host, port=port, log_level="warning")


# ---------------------------------------------------------
# RAG SUBCOMMANDS (rust-agent rag ...)
# ---------------------------------------------------------

@rag_app.command(name="ingest")
def rag_ingest(
    collection: str = typer.Option(..., "--collection", "-c", help="Target collection (for example: omega_db)"),
    directory: str = typer.Option(..., "--dir", "-d", help="Directory containing the documents to read"),
    doc_type: str = typer.Option(..., "--type", "-t", help="File type (md, txt)"),
    config: str = typer.Option("agent_config.yml", "--config", help="Configuration file")
):
    """Ingests the documents from the specified directory into the RAG engine (Rust Core)."""
    import yaml
    from pathlib import Path
    
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        print(f"[bold red]Error:[/bold red] No directory named '{directory}' was found!")
        raise typer.Exit(code=1)

    dosyalar = list(dir_path.glob(f"**/*.{doc_type}"))
    if not dosyalar:
        print(f"[bold yellow]Warning:[/bold yellow] No files with the '.{doc_type}' extension were found in '{directory}'.")
        raise typer.Exit(code=0)

    print(f"[bold cyan]🔍 Found {len(dosyalar)} '{doc_type}' files. Starting the process...[/bold cyan]")
    
    rag_model = None
    rag_base_url = None
    rag_api_key = None
    redis_vectorstore_url = None

    if Path(config).exists():
        with open(config, 'r', encoding='utf-8') as f:
            yaml_data = yaml.safe_load(f)
            for tool_data in yaml_data.get("tools", []):
                if tool_data.get("type") == "rag" and tool_data.get("collection") == collection:
                    rag_model = tool_data.get("model")
                    rag_base_url = tool_data.get("base_url")
                    rag_api_key = tool_data.get("api_key")
                    redis_vectorstore_url = tool_data.get("redis_vectorstore_url")
                    break

    try:
        rag_engine = get_or_create_rag_engine(model=rag_model,base_url=rag_base_url,api_key=rag_api_key,redis_vectorstore_url=redis_vectorstore_url,)
    except Exception as e:
        print(f"[bold red]Startup error (Rust Core):[/bold red] {e}")
        raise typer.Exit(code=1)
        
    successful_records = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    ) as progress:
        task = progress.add_task(description="Vectorizing documents...", total=len(dosyalar))
        for document_path in dosyalar:
            try:
                content = document_path.read_text(encoding="utf-8")
                rag_engine.load_document(collection=collection, text=content, source_name=document_path.name)
                successful_records += 1
            except Exception as e:
                progress.console.print(f"[red]⚠️ {document_path.name} could not be read: {str(e)}[/red]")
            progress.advance(task)

    print(f"[bold green]✅ Success![/bold green] A total of [bold]{successful_records}[/bold] files were added to the '{collection}' collection.")


@rag_app.command(name="status")
def rag_status(
    collection: str = typer.Option(..., "--collection", "-c", help="Collection whose status will be checked"),
    config: str = typer.Option("agent_config.yml", "--config", help="Configuration file")
):
    """Shows the current status and metrics of the vector collection in the system."""
    print(f"[bold yellow]📊 Checking collection status for '{collection}'...[/bold yellow]")
    import yaml
    from pathlib import Path
    
    rag_model = None
    rag_base_url = None
    rag_api_key = None
    redis_vectorstore_url = None
    
    if Path(config).exists():
        with open(config, 'r', encoding='utf-8') as f:
            yaml_data = yaml.safe_load(f)
            for t in yaml_data.get("tools", []):
                if t.get("type") == "rag" and t.get("collection") == collection:
                    rag_model = t.get("model")
                    rag_base_url = t.get("base_url")
                    rag_api_key = t.get("api_key")
                    redis_vectorstore_url = t.get("redis_vectorstore_url")
                    break

    try:
        rag_engine = get_or_create_rag_engine(model=rag_model,base_url=rag_base_url,api_key=rag_api_key,redis_vectorstore_url=redis_vectorstore_url)
        
        status = rag_engine.get_collection_status(collection)
        print(f"[bold green]✓ RAG engine is active.[/bold green]")
        print(f"👉 [bold cyan]{status}[/bold cyan]")
    except Exception as e:
        print(f"[bold red]Error:[/bold red] Could not retrieve RAG status. {e}")
        raise typer.Exit(code=1)


@rag_app.command(name="drop")
def rag_drop(
    collection: str = typer.Option(..., "--collection", "-c", help="Name of the collection to delete"),
    config: str = typer.Option("agent_config.yml", "--config", help="Configuration file")
):
    """Deletes the specified collection and resets the vector memory."""
    print(f"[bold red]🗑️ Deleting collection: {collection}...[/bold red]")
    import yaml
    from pathlib import Path
    
    rag_model = None
    rag_base_url = None
    rag_api_key = None
    redis_vectorstore_url = None
    
    if Path(config).exists():
        with open(config, 'r', encoding='utf-8') as f:
            yaml_data = yaml.safe_load(f)
            for t in yaml_data.get("tools", []):
                if t.get("type") == "rag" and t.get("collection") == collection:
                    rag_model = t.get("model")
                    rag_base_url = t.get("base_url")
                    rag_api_key = t.get("api_key")
                    redis_vectorstore_url = t.get("redis_vectorstore_url")
                    break

    try:
        rag_engine = get_or_create_rag_engine(model=rag_model,base_url=rag_base_url,api_key=rag_api_key,redis_vectorstore_url=redis_vectorstore_url)
        
        rag_engine.drop_collection(collection)
    except Exception as e:
        print(f"[bold red]Error:[/bold red] The collection could not be deleted. {e}")
        raise typer.Exit(code=1)


# ---------------------------------------------------------
# MEMORY SUBCOMMANDS (rust-agent memory ...)
# ---------------------------------------------------------

@memory_app.command(name="list")
def memory_list(
    agent_name: str = typer.Option(..., "--agent", "-a", help="Agent whose memory will be inspected"),
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="Configuration file"),
    tools_file: Optional[str] = typer.Option("custom_tools.py", "--tools-file", "-t", help="Custom tools file")
):
    """Shows the active sessions (session_id) for the specified agent."""
    if tools_file:
        load_custom_tools(tools_file)
    try:
        ajan = create_agent_from_yaml(config, agent_name)
        sessions = ajan.get_active_sessions() 
        
        if not sessions:
            print(f"[bold yellow]ℹ️ No active memory session found for '{agent_name}'.[/bold yellow]")
            return

        table = Table(title=f"🧠 {agent_name} - Active Memory Sessions")
        table.add_column("#", justify="center", style="cyan", no_wrap=True)
        table.add_column("Session ID", style="magenta")

        for index, session_id in enumerate(sessions, start=1):
            table.add_row(str(index), session_id)

        print(table)

    except Exception as e:
        print(f"[bold red]Error:[/bold red] Memory information could not be read. Details: {e}")
        raise typer.Exit(code=1)


@memory_app.command(name="prune")
def memory_prune(
    agent_name: str = typer.Option(..., "--agent", "-a", help="Agent whose memory will be pruned"),
    session: str = typer.Option(..., "--session", "-s", help="Session to prune (session_id)"),
    max_tokens: int = typer.Option(2048, "--max-tokens", "-m", help="Maximum token limit to leave"),
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="Configuration file"),
    tools_file: Optional[str] = typer.Option("custom_tools.py", "--tools-file", "-t", help="Custom tools file")
):
    """Prunes old messages from a specific session without disturbing the system prompt/context."""
    print(f"[bold yellow]⏳ Analyzing session '{session}'...[/bold yellow]")
    if tools_file:
        load_custom_tools(tools_file)
    try:
        ajan = create_agent_from_yaml(config, agent_name)
        old_token_count, new_token_count = ajan.prune_memory(session_id=session, max_tokens=max_tokens)
        removed_tokens = old_token_count - new_token_count
        
        print(f"[bold green]✅ Success![/bold green] Memory was pruned successfully.")
        print(f"📉 [bold cyan]Previous Tokens:[/bold cyan] {old_token_count}")
        print(f"📈 [bold cyan]New Tokens:[/bold cyan] {new_token_count}")
        print(f"🗑️ [bold magenta]Removed Tokens:[/bold magenta] {removed_tokens}")
        
    except ValueError as ve:
        print(f"[bold red]Error:[/bold red] {ve}")
        raise typer.Exit(code=1)
    except Exception as e:
        print(f"[bold red]Critical error (Rust Core):[/bold red] A problem occurred while pruning memory. Details: {e}")
        raise typer.Exit(code=1)


# ---------------------------------------------------------
# TOOLS SUBCOMMANDS (rust-agent tools ...)
# ---------------------------------------------------------

@tools_app.command(name="list")
def tools_list(
    tools_file: str = typer.Option("custom_tools.py", "--tools-file", "-t", help="Custom tools file")
):
    """Lists the custom functions and schemas registered in the system."""
    print(f"[bold yellow]🛠️ Loading tools from '{tools_file}'...[/bold yellow]")
    
    try:
        load_custom_tools(tools_file)
        
        names = list_tools()
        if not names:
            print("[bold red]Warning:[/bold red] The file was loaded, but no functions marked with @tool were found.")
            raise typer.Exit(code=0)

        table = Table(title="Registered Tools")
        table.add_column("Tool Name", style="cyan", no_wrap=True)
        table.add_column("Description (Docstring)", style="green")

        for tool_name in names:
            function = _TOOL_REGISTRY[tool_name]
            description = function.__doc__ or "No description provided."
            table.add_row(tool_name, description.strip())

        print(table)
        
    except Exception as e:
        print(f"[bold red]Error:[/bold red] A problem occurred while listing the tools: {str(e)}")
        raise typer.Exit(code=1)


def main():
    setup_logging()
    app()


if __name__ == "__main__":
    main()
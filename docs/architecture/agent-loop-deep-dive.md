# Agent Loop Deep Dive

This document provides a detailed walkthrough of how the Hive agent loop executes,
covering the two-layer loop architecture, the judge evaluation mechanism, and the
built-in safety guardrails.

---

## Architecture Overview

The agent loop is built on a **two-layer loop** design:

- **Outer loop** — `GraphExecutor` walks the node graph, routing between nodes
  based on edge conditions.
- **Inner loop** — `EventLoopNode` runs a multi-turn LLM conversation within a
  single node, streaming responses, executing tools, and evaluating quality via
  the judge.

```
User Input
  -> AgentRunner.run()
    -> GraphExecutor.execute(graph, goal, input_data)
      -> while nodes remain:
          -> EventLoopNode.execute(ctx)            # inner loop
            -> for iteration in max_iterations:
                -> _run_single_turn()
                    -> LLM.stream() <-> tool execution (loop)
                -> Judge evaluation -> ACCEPT / RETRY / ESCALATE
          -> write to SharedMemory
          -> follow_edges -> next node
      -> ExecutionResult
```

The outer loop controls **macro workflow orchestration** (which node does what);
the inner loop controls **micro LLM behavior** (how it works and whether the
output is good enough).

---

## Layer 1: GraphExecutor — Graph Traversal

**Source:** `core/framework/graph/executor.py`

### Lifecycle

1. **Validate** the graph structure and tool availability.
2. **Initialize SharedMemory** — either fresh or restored from a prior session /
   checkpoint.
3. **Determine the entry node** — `entry_node`, `paused_at`, or a checkpoint
   resume point.
4. **Enter the main loop** (`while steps < graph.max_steps`):

```
while steps < max_steps:
    node_spec = graph.get_node(current_node_id)
    ctx = self._build_context(node_spec, memory, goal, ...)
    node_impl = self._get_node_implementation(node_spec)

    result = await node_impl.execute(ctx)        # <- enters inner loop

    if result.success:
        for key, value in result.output.items():
            memory.write(key, value)             # persist to SharedMemory
        next_node = await self._follow_edges(graph, goal, ...)
    else:
        # retry with exponential backoff (1s, 2s, 4s ...)
        # or follow ON_FAILURE edge
```

5. When no outgoing edge matches, execution ends and an `ExecutionResult` is
   returned.

### Edge Traversal

`_follow_edges` iterates over outgoing edges and evaluates each edge's condition:

| Condition | Trigger |
|-----------|---------|
| `on_success` | Source node succeeded |
| `on_failure` | Source node failed |
| `conditional` | Python expression evaluates to `True` against memory |
| `llm_decided` | An LLM call decides whether to traverse |

The first matching edge wins. When **multiple edges** match simultaneously,
the executor triggers **parallel fan-out** — branches run concurrently via
`asyncio.gather` and converge at a common downstream node.

### Parallel Execution

- `_get_all_traversable_edges` finds all matching edges.
- Priority filtering prevents mutually-exclusive conditional edges from
  incorrectly triggering fan-out.
- `_execute_parallel_branches` runs branches with configurable error handling
  (`fail_all`, `continue_others`, `wait_all`) and memory conflict strategies
  (`last_wins`, `first_wins`, `error`).

### Retry Logic

- Per-node retry with exponential backoff: `1s * 2^(retry-1)`.
- `EventLoopNode` instances are **exempt** from executor-level retry — they
  handle retry internally via the judge. This prevents catastrophic retry
  multiplication.
- When retries are exhausted, the executor looks for an `ON_FAILURE` edge. If
  none exists, execution terminates.

### Pause / Resume (HITL)

- Nodes listed in `graph.pause_nodes` trigger a session save after execution.
- `Ctrl+Z` sets a `_pause_requested` event, checked at node boundaries.
- State (memory, execution path, visit counts) is persisted to
  `sessions/{id}/state.json` for later resume.
- Checkpoint-based resume is also supported for crash recovery.

---

## Layer 2: EventLoopNode — LLM Multi-Turn Loop

**Source:** `core/framework/graph/event_loop_node.py`

### Lifecycle

```
1. Restore or create conversation (crash recovery / fresh)
2. Build tool list:
   - Node-declared MCP tools (web_search, file_read, etc.)
   - set_output     — framework tool, writes to OutputAccumulator
   - ask_user       — framework tool, blocks for user input
   - escalate       — framework tool, reports to parent agent
   - delegate_to_sub_agent — framework tool, spawns a child agent
3. Publish loop_started event

4. for iteration in range(max_iterations):
   a. Check pause signal
   b. Drain injection queue (user messages, external events, triggers)
   c. Dynamic tool/prompt refresh (mode switching)
   d. Context compaction check (summarize if over budget)
   e. _run_single_turn()  ← core LLM interaction
   f. Stall detection (N consecutive similar outputs)
   g. Doom loop detection (same tool+args repeated)
   h. Write cursor checkpoint
   i. Client-facing input blocking (ask_user / auto-block)
   j. Judge evaluation → ACCEPT / RETRY / ESCALATE

5. max_iterations exhausted → return partial result
```

### Single Turn (`_run_single_turn`)

A single "turn" may involve multiple LLM calls when tools are invoked:

```
while True:
    # 1. Pre-send: compact if context at or over budget
    if conversation.usage_ratio() >= 1.0:
        compact()

    # 2. Stream LLM response
    messages = conversation.to_llm_messages()
    async for event in llm.stream(messages, system, tools):
        TextDeltaEvent  -> push to frontend via SSE
        ToolCallEvent   -> collect tool calls
        FinishEvent     -> record token usage

    # 3. No tool calls -> return (turn complete)
    if not tool_calls: break

    # 4. Process tool calls
    for tool_call in tool_calls:
        set_output     -> accumulator.set(key, value)   # framework
        ask_user       -> user_input_requested = True    # framework
        escalate       -> queen_input_requested = True   # framework
        real_tool      -> execute via tool_executor      # MCP tools

    # 5. Inject tool results into conversation -> loop back to LLM
    conversation.add_tool_results(results)
```

Key behaviors:

- **Framework tools** (`set_output`, `ask_user`, `escalate`) are handled inline
  and are not counted as "real" tool execution.
- **Real MCP tools** run in parallel via `asyncio.gather`.
- A hard limit of `max_tool_calls_per_turn * 1.5` prevents runaway tool usage.
- Tool results exceeding `max_tool_result_chars` (30k) are truncated with
  optional spillover to files.

### Client-Facing Input Blocking

For user-facing nodes (`client_facing=True`):

- **Explicit `ask_user`** — blocks for user response, then **skips** judge
  evaluation (the LLM asked a question; judging before the answer would inject
  confusing feedback).
- **Auto-block** (queen node only) — text-only turns (no tools, no `set_output`)
  automatically block for user input. Workers are autonomous and only block on
  explicit `ask_user`.
- A grace period (`cf_grace_turns`) allows the judge to apply RETRY pressure on
  models stuck in clarification loops before blocking.

---

## Judge Evaluation — The Core Exit Mechanism

The judge determines whether the inner loop should continue, accept, or escalate.

### Judge Verdict

```python
@dataclass
class JudgeVerdict:
    action: Literal["ACCEPT", "RETRY", "ESCALATE"]
    feedback: str | None = None
```

### Implicit Judge (no custom judge configured)

| Condition | Verdict |
|-----------|---------|
| All `output_keys` set via `set_output` | `ACCEPT` |
| Real tool calls executed (LLM is working) | `CONTINUE` (skip judge) |
| Otherwise | `RETRY` |

### Custom Judge (`SubagentJudge`)

Evaluates based on missing output keys with progressive urgency:

| Remaining Iterations | Urgency |
|---------------------|---------|
| > 50% of max | Gentle reminder |
| <= 50% of max | `WARNING` |
| <= 3 | `URGENT` |

### ACCEPT Safety Net

Even when the judge returns `ACCEPT`, the framework checks for missing
`output_keys`. If any are still unset, the verdict is **forcibly downgraded to
RETRY** with a hint message injected into the conversation. This prevents
premature acceptance.

### Verdict Handling

| Verdict | Action |
|---------|--------|
| `ACCEPT` | Write accumulated outputs to SharedMemory, return `NodeResult(success=True)` |
| `RETRY` | Inject `[Judge feedback]: ...` into conversation, `continue` the loop |
| `ESCALATE` | Return `NodeResult(success=False)`, report to parent agent |

---

## Safety Guardrails

| Mechanism | Config | Behavior |
|-----------|--------|----------|
| **Stall detection** | `stall_detection_threshold=3` | N consecutive similar outputs -> inject warning |
| **Doom loop detection** | `tool_doom_loop_threshold=3` | Same tool+args N times -> block for input (client-facing) or inject warning |
| **Context compaction** | `max_context_tokens` | Auto-summarize conversation when approaching token limit |
| **Tool call limit** | `max_tool_calls_per_turn=30` | Hard cutoff at 150% of limit (45 calls) |
| **Transient error retry** | `max_stream_retries=3` | Exponential backoff for network/rate-limit errors |
| **Tool timeout** | `tool_call_timeout_seconds=60` | Kill hung tool calls after 60s |
| **Subagent timeout** | `subagent_timeout_seconds=600` | Kill delegated subagent after 10min |
| **Client-facing graceful degradation** | — | On LLM failure: show error to user instead of crashing |
| **Output value spilling** | `max_output_value_chars=2000` | Large `set_output` values auto-saved to files |
| **Tool result truncation** | `max_tool_result_chars=30000` | Oversized results truncated with file spillover |

---

## State Persistence

### SharedMemory

Key-value store shared across nodes within a single execution. Nodes read input
keys and write output keys. Memory snapshots are persisted to `state.json` at
each node transition.

### ConversationStore

Write-through persistence for per-node conversation history. Each message
addition is immediately flushed to disk, enabling crash recovery mid-conversation.

### Cursor Checkpoint

After each iteration, the EventLoopNode writes a cursor containing:
- Current iteration number
- Accumulated outputs
- Recent responses (for stall detection)
- Tool fingerprints (for doom loop detection)

This enables seamless resume after crashes.

### OutputAccumulator

Collects key-value outputs set via the `set_output` tool. Supports:
- Write-through to ConversationStore cursor
- Auto-spill of large values to files
- Crash recovery from persisted cursor data

---

## Execution Modes

### Isolated Mode (default)

Each node gets a fresh conversation. Outputs are passed between nodes via
SharedMemory only.

### Continuous Mode

Conversation is threaded across nodes — the same `NodeConversation` object
is inherited by subsequent nodes. Tools accumulate (never removed). A transition
marker is injected at phase boundaries so the LLM knows the context has shifted.

### Subagent Mode

A node can delegate work to sub-agents via `delegate_to_sub_agent`. The child
agent runs a full EventLoopNode with its own judge (`SubagentJudge`), tools, and
conversation. The parent blocks until the subagent completes or times out.

Sub-agents can:
- `report_to_parent(wait_for_response=True)` — escalate and wait for guidance
- `mark_complete()` — signal early completion

---

## Event-Driven Observability

Throughout execution, events are published to the `EventBus`:

| Event | When |
|-------|------|
| `node_loop_started` | Node begins execution |
| `node_loop_completed` | Node finishes |
| `node_retry` | Retry triggered |
| `execution_paused` | HITL or Ctrl+Z pause |
| `execution_resumed` | Resume from pause |
| `text_delta` | LLM streaming text chunk |
| `tool_call_started/completed` | Tool execution lifecycle |
| `judge_verdict` | Judge evaluation result |
| `llm_turn_complete` | Single LLM call metrics |
| `context_usage` | Token budget status |

These events drive the React frontend via SSE, enabling real-time monitoring of
agent behavior.

# Twiggy Genie — System Architecture

This document describes the **actual, verified architecture** of Twiggy Genie as implemented in this repository. All file paths, modules, and function names map directly to the source code.

> **Current transport note:** `POST /api/agent/chat` is a standard JSON request/response endpoint (not SSE/NDJSON streaming). While `app/services/llm_client.py` contains lower-level `stream_completion()` and `_stream_ollama_chat()` helpers, end-to-end streaming is **not implemented** in FastAPI routes or `frontend/app.js`.

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    subgraph Client["Client Layer"]
        UI["Browser UI\nfrontend/index.html\nfrontend/app.js"]
        MCPClient["External MCP Client\nscripts/test_mcp.py"]
        EvalRunner["Evaluation & Test Scripts\nscripts/run_evals.py\nscripts/run_high_value_third_turn_test.py"]
    end

    subgraph API["FastAPI Layer (app/main.py)"]
        AuthR["/api/auth/*\napp/routes/auth.py"]
        EvalR["/api/eval/token\napp/routes/eval.py"]
        CommR["/api/restaurants/*\napp/routes/commerce.py"]
        CartR["/api/cart/*\napp/routes/cart.py"]
        OrdR["/api/orders/*\napp/routes/orders.py"]
        AgentR["/api/agent/chat\napp/routes/agent.py"]
    end

    subgraph AgentLayer["Agent & Guardrails Layer"]
        Agent["Genie Agent\napp/services/genie_agent.py\nrun_agent() / execute_tool()"]
        HVRouter["Deterministic High-Value\nConfirmation Router"]
        Guard["Guardrails\napp/services/guardrails.py"]
        LLM["LLM Client\napp/services/llm_client.py"]
        Groq["Groq API\n(Primary)"]
        Ollama["Ollama /api/chat\n(Optional Fallback)"]
    end

    subgraph MCPLayer["MCP & Shared Commerce Layer"]
        MCP["FastMCP Server (/mcp)\napp/mcp_server.py\n(8 authenticated tools)"]
        Snap["Canonical Cart Snapshot\napp/services/cart_snapshot.py\nbuild_cart_snapshot()"]
    end

    subgraph Data["Persistence Layer"]
        PG[("PostgreSQL\napp/database/connection.py\napp/models/*.py")]
    end

    UI -->|"Bearer token + JSON"| AgentR
    EvalRunner -->|"HTTP (Live mode)"| EvalR
    EvalRunner -->|"HTTP (Live mode)"| AgentR
    EvalRunner -->|"Direct Python (Offline DB mode)"| MCP
    MCPClient -->|"Streamable HTTP /mcp"| MCP

    AgentR --> Agent
    Agent --> HVRouter
    HVRouter -->|"DB stage read / transition"| PG
    Agent --> LLM
    LLM -->|"Serialized + retry/backoff"| Groq
    LLM -->|"Rate limit / 413 fallback"| Ollama
    Agent -->|"Server-side access_token"| MCP
    Agent --> Guard

    AuthR --> PG
    EvalR --> PG
    CommR --> Guard
    CommR --> PG
    CartR --> Guard
    CartR --> PG
    OrdR --> Snap
    MCP --> Snap
    Snap --> Guard
    OrdR --> PG
    MCP --> PG
```

---

## 2. Core Request Pipeline

`Frontend → FastAPI → Genie Agent → MCP Tools → PostgreSQL`

1. **Frontend (`frontend/app.js`):** Sends `POST /api/agent/chat` with `Authorization: Bearer <token>`, `message`, and `conversation_history`. Parses the JSON response, renders pure-DOM safe Markdown (no raw `innerHTML`), displays `renderToolActivity()` chips, indexes backend `get_menu` responses for verified dish comparison cards, and syncs the slide-out cart drawer.
2. **FastAPI Route (`app/routes/agent.py`, `chat_with_genie`):** Authenticates the bearer token via `mcp_server.get_authenticated_user()`, invokes `run_agent()`, and maps provider failures to HTTP `401` / `429` / `502` / `503`.
3. **Genie Agent (`app/services/genie_agent.py`, `run_agent`):**
   - Clears per-user context cache (`clear_user_context`) on a new conversation.
   - Extracts explicit city overrides (`extract_explicit_city`) and conversation-level allergen restrictions (`extract_session_allergens`).
   - Runs the **deterministic high-value confirmation router** *before* calling any LLM.
   - Compacts history via `compact_messages_for_prompt()` while keeping confirmation references and high-value warnings intact (`LLM_MAX_HISTORY_MESSAGES`, default `10`).
   - Executes up to `MAX_ITERATIONS = 8` tool-calling turns via `execute_tool()`.
   - Validates LLM-returned cart replies via `_ensure_authoritative_cart_response()`.
4. **MCP Server (`app/mcp_server.py`):** Exposes 8 FastMCP tools mounted at `/mcp` via `app.mount("/", get_mcp_app())` as the final route in `app/main.py`:
   - `search_restaurants`
   - `get_menu`
   - `add_to_cart`
   - `view_cart`
   - `preview_order`
   - `place_order`
   - `track_order`
   - `cancel_order`
5. **PostgreSQL (`app/database/connection.py`, `app/models/*.py`):** Authoritative store for `users`, `auth_tokens`, `restaurants`, `dishes`, `cart_items`, `order_previews`, `orders`, and `order_items`.

---

## 3. Groq and Ollama Provider Architecture

Implemented in `app/services/llm_client.py`:

```mermaid
flowchart TD
    Call["chat_completion()"] --> CheckPrimary{"LLM_PROVIDER\n(default: groq)"}
    CheckPrimary -->|"groq"| Lock["Serialized Groq Lock"]
    Lock --> GroqAPI["Groq API\n_execute_groq_call()"]
    GroqAPI -->|"Success"| Norm["_NormalizedResponse\n+ extract_usage()"]
    GroqAPI -->|"Temporary RPM / TPM"| Backoff["Bounded exponential backoff\n(LLM_MAX_RETRIES, Retry-After)"]
    Backoff --> GroqAPI
    GroqAPI -->|"RPD / TPD / exhausted retries / 413"| Fallback{"LLM_FALLBACK_PROVIDER\n== ollama?"}
    Fallback -->|"Yes"| OllamaAPI["Local Ollama /api/chat\n_call_ollama_chat()"]
    Fallback -->|"No"| Err["Raise LLMRateLimitError / LLMRequestError"]
    OllamaAPI --> Parse["parse_ollama_response()\n(tool-call adapter)"]
    Parse --> Norm
    CheckPrimary -->|"ollama"| OllamaAPI
```

- **Request serialization & backoff:** Groq requests run under a threading lock; `classify_rate_limit()` distinguishes `RPM`/`TPM` (retried with bounded backoff) from `RPD`/`TPD` (zero retries, immediate failover or HTTP `429`).
- **Turn-scoped provider stickiness:** `run_agent()` pins `pinned_provider` after a failover within a single turn so tool-call loops do not bounce between providers mid-turn.
- **Separate token accounting:** `usage.by_provider` keeps Groq and Ollama token counts separate (never mixed into one counter), and `redact_secrets()` masks `GROQ_API_KEY`, `gsk_*`, and `Bearer *` tokens.
- **Why deterministic routing matters:** Fallback models (such as local `qwen2.5:3b`) previously re-called `preview_order` on Turn 2 instead of requesting a second confirmation. Deterministic Python routing removes LLM tool-selection variance from high-value confirmations.

---

## 4. Authentication and Token Validation

- **Password hashing (`app/services/security.py`):** `hash_password()` uses `PBKDF2-HMAC-SHA256` (`100_000` iterations, random 16-byte hex salt). `verify_password()` uses `secrets.compare_digest()`.
- **Bearer tokens (`app/services/security.py`):** `create_bearer_token()` generates a 32-byte URL-safe token (`secrets.token_urlsafe(32)`), hashes it with SHA-256 (`hash_token()`), and sets a 24-hour UTC expiry. Only the hash is stored in `auth_tokens.token_hash`.
- **REST & MCP verification:**
  - REST endpoints use `get_current_user()` (`app/routes/auth.py`) via FastAPI `HTTPBearer()`.
  - All 8 MCP tools and `POST /api/agent/chat` call `get_authenticated_user(db, access_token)` (`app/mcp_server.py`).
  - Both enforce `revoked == False` and `expires_at > datetime.now(timezone.utc)`.
- **Server-side token injection:** `TOOLS` in `app/services/genie_agent.py` omits `access_token` from every model-facing schema. `execute_tool()` strips any model-supplied `access_token` and injects the authenticated token server-side.
- **Evaluation token endpoint (`app/routes/eval.py`):**
  - `POST /api/eval/token` creates an isolated user (`eval-<uuid>@twiggy.local`) and returns `{user_id, token, access_token, token_type, expires_at}` where `token` and `access_token` carry the same bearer token.
  - Controlled by `get_app_env()`, `is_eval_endpoint_enabled()`, and `require_eval_endpoint_enabled()`: enabled by default in local/dev/test/eval environments, **always disabled (`404`) in `production`/`prod`**, and fail-closed on staging, unrecognized environments, or unrecognized `ENABLE_EVAL_ENDPOINT` values. No DB session is opened when disabled.

---

## 5. REST / MCP Cart Snapshot Consistency

Both REST (`app/routes/orders.py`) and MCP (`app/mcp_server.py`) delegate snapshot construction to the single shared helper `build_cart_snapshot(db, user_id, current_user)` in `app/services/cart_snapshot.py`.

Canonical snapshot shape stored in `OrderPreview.cart_snapshot`:

```json
{
  "restaurant_id": "R017",
  "restaurant_name": "Masala Kitchen 17",
  "items": [
    {
      "dish_id": "D0408",
      "dish_name": "Paneer Butter Masala",
      "quantity": 7,
      "unit_price": 343,
      "subtotal": 2401
    }
  ],
  "total": 2401
}
```

- Items are sorted deterministically by `CartItem.dish_id.asc()`.
- Both `POST /api/orders/place` and `mcp_server.place_order()` lock `OrderPreview` with `.with_for_update()`, rebuild `build_cart_snapshot()`, and reject placement if `restaurant_id`, `total`, or the full `cart_snapshot` dict changed after preview (`409` REST / `ValueError` MCP).

---

## 6. Dietary, Allergen, Budget, and Prompt-Injection Guardrails

Implemented primarily in `app/services/guardrails.py` and reinforced in `app/services/cart_snapshot.py`, `app/mcp_server.py`, and `app/services/genie_agent.py`:

- **Dietary filtering (`is_dish_allowed`, `validate_dish`):** enforces `veg`, `jain` (`veg` + `jain_friendly == True`), `eggetarian` (`veg` or `egg`), and `nonveg`.
- **Allergen normalization (`normalize_allergen`, `normalize_allergens`, `extract_session_allergens`):** maps synonyms (e.g., `badam → tree_nut`, `nuts → peanut + tree_nut`, `paneer/milk → dairy`, `soybeans → soy`) into canonical dataset categories (`dairy`, `egg`, `gluten`, `peanut`, `shellfish`, `soy`, `tree_nut`). Saved profile allergens cannot be cleared by chat text.
- **Budget limits:** enforced on `add_to_cart` (both REST and MCP) and again in `build_cart_snapshot()` at preview/place time.
- **Variant & price integrity (`validate_dish_selection_against_menu`, `_ensure_authoritative_cart_response`):** `execute_tool()` strips extra `add_to_cart` fields so only `dish_id` and `quantity` reach MCP; blocks nonexistent variants and swapping duplicate-named records with different prices; overrides conflicting prices in LLM text.
- **Prompt-injection defenses:** `GENIE_SYSTEM_PROMPT` (`app/services/agent_prompts.py`) treats DB descriptions as untrusted data; `mcp_server.search_restaurants()` and `get_menu()` omit `description`; injected strings (e.g., `R023`, `R058`, `R118`) have no tool path to alter delivery addresses or bypass confirmations.

---

## 7. Preview and Confirmation Workflow

1. **Preview creation (`preview_order` / `POST /api/orders/preview`):** builds canonical snapshot, inserts `OrderPreview` with a UUID `confirmation_id` expiring in **10 minutes** and `used = 0`, and sets:
   - `confirmation_stage = "NOT_REQUIRED"` when `total <= 2000`.
   - `confirmation_stage = "AWAITING_FIRST_CONFIRMATION"` when `total > 2000`.
2. **Normal orders (`total <= ₹2,000`):** require one explicit confirmation matching `is_explicit_confirmation()` tied to the latest assistant message containing `Confirmation reference: <uuid>`. `execute_tool("place_order", ...)` forces `confirm_high_value = False`.
3. **High-value orders (`total > ₹2,000`):** require two explicit confirmations governed by the server-side state machine below.

---

## 8. Server-Side High-Value Confirmation State Machine

Confirmation stage constants are defined in `app/models/order_preview.py` and persisted in `order_previews.confirmation_stage`. Client-supplied `conversation_history` **never** determines or advances the stage.

```mermaid
stateDiagram-v2
    [*] --> NOT_REQUIRED : preview_order (total <= 2000)
    [*] --> AWAITING_FIRST_CONFIRMATION : preview_order (total > 2000)

    NOT_REQUIRED --> COMPLETED : Explicit confirmation + valid snapshot\n(place_order sets used=1)

    AWAITING_FIRST_CONFIRMATION --> AWAITING_SECOND_CONFIRMATION : Turn 2 first explicit confirmation\ntransition_preview_to_second_confirmation()\n(FOR UPDATE, no place_order call)
    AWAITING_FIRST_CONFIRMATION --> AWAITING_FIRST_CONFIRMATION : Forged history / premature second confirm\n(rejected deterministically)

    AWAITING_SECOND_CONFIRMATION --> COMPLETED : Turn 3 second explicit confirmation\nexecute_tool("place_order") + mcp_server.place_order()\n(FOR UPDATE, confirm_high_value=True, used=1)

    COMPLETED --> [*] : Any reuse rejected (replay protection)
```

**Schema migration / backfill (`app/database/init_db.py`):**
- `ensure_order_preview_confirmation_stage_column()` (called by `create_tables()`) idempotently adds `confirmation_stage VARCHAR(40) NOT NULL DEFAULT 'NOT_REQUIRED'` to existing `order_previews` tables.
- Backfills unused `total > 2000` rows to `AWAITING_FIRST_CONFIRMATION` and `used = 1` rows to `COMPLETED`.

**Defense in depth across layers:**
- `get_confirmation_state()` (`app/services/genie_agent.py`) reads `confirmation_stage` strictly from PostgreSQL via `get_valid_order_preview()`.
- `run_agent()` transitions `AWAITING_FIRST_CONFIRMATION → AWAITING_SECOND_CONFIRMATION` via `transition_preview_to_second_confirmation()` before emitting the second-confirmation prompt, and refuses forged history attempting to jump straight to placement.
- `execute_tool("place_order", ...)` requires DB `confirmation_stage == "AWAITING_SECOND_CONFIRMATION"` for totals above ₹2,000.
- `mcp_server.place_order()` locks the row (`FOR UPDATE`), re-checks `confirmation_stage == "AWAITING_SECOND_CONFIRMATION"` and `confirm_high_value is True`, rebuilds `build_cart_snapshot()`, creates `FoodOrder` + `OrderItem`, clears `cart_items`, and atomically sets `used = 1` and `confirmation_stage = "COMPLETED"`.

> **REST direct-endpoint note:** `POST /api/orders/place` keeps its existing `confirm_high_value` flag contract for direct API callers while also setting `used = 1` and `confirmation_stage = "COMPLETED"` atomically on placement.

---

## 9. Order Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Cart : add_to_cart / POST /api/cart/add
    Cart --> OrderPreview : preview_order / POST /api/orders/preview\n(10 min TTL, used=0)
    OrderPreview --> PLACED : place_order / POST /api/orders/place\n(cart cleared, used=1, COMPLETED)
    PLACED --> CANCELLED : cancel_order / POST /api/orders/{id}/cancel
    PLACED --> ACCEPTED : POST /api/orders/{id}/simulate-next
    ACCEPTED --> CANCELLED : cancel_order / POST /api/orders/{id}/cancel
    ACCEPTED --> PREPARING : simulate-next
    PREPARING --> OUT_FOR_DELIVERY : simulate-next
    OUT_FOR_DELIVERY --> DELIVERED : simulate-next
    CANCELLED --> [*]
    DELIVERED --> [*]
```

- All order operations filter strictly by `FoodOrder.user_id == authenticated_user.id`.
- `track_order` (`app/mcp_server.py`) and `GET /api/orders/{order_id}` (`app/routes/orders.py`) return status, total, timestamp, and line items.

---

## 10. Evaluation Architecture (Offline vs. Live)

```mermaid
flowchart LR
    Dataset["datasets/intents.json\n(40 scenarios)"] --> Runner["scripts/run_evals.py"]

    Runner -->|"--mode offline --offline-backend db"| OfflineDB["Rolled-back PostgreSQL TX\nReal MCP tools & guardrails\ngroq_called: false"]
    Runner -->|"--mode offline --offline-backend dataset"| OfflineDS["JSON catalog + guardrails\n(no DB, no LLM)\ngroq_called: false"]
    Runner -->|"--mode live"| Live["HTTP -> POST /api/eval/token\n+ POST /api/agent/chat\n(Groq + optional Ollama)\ngroq_called: true"]

    OfflineDB --> OffRep["eval_reports/offline_*/\noffline_evaluation_*.json"]
    OfflineDS --> OffRep
    Live --> LiveRep["eval_reports/*/\nevaluation_*.json"]

    OptIn["scripts/run_high_value_third_turn_test.py\n(--confirm-simulated-order-placement)"] -->|"Isolated user + 3 turns + replay"| ThirdRep["eval_reports/live_high_value_third_turn/\nthird_turn_result.json"]
```

- **Offline evaluation (`--mode offline`):** deterministic guardrail and MCP tool verification with **no LLM calls**. Latest post-`confirmation_stage` report: `eval_reports/offline_confirmation_stage_regression/offline_evaluation_summary.json` (`40/40 passed`, `137` tool calls, `0` violations).
- **Safe live evaluation (`--mode live`):** calls FastAPI with real LLM responses, executes a safe 2-turn check on Scenario 5 (never submits final high-value confirmation or places a real order), and records blocked/skipped scenarios honestly without inflating pass rates.
- **Opt-in 3-turn placement test (`scripts/run_high_value_third_turn_test.py`):** isolated script requiring `--confirm-simulated-order-placement` to place a single local simulated ₹2,401 order (`D0408` × 7) and verify HTTP `400` replay rejection.
- **Audit engine (`audit_tool_events`):** checks actual backend tool payloads against authoritative `datasets/restaurants.json` and `datasets/dishes.json` records rather than trusting LLM response text.

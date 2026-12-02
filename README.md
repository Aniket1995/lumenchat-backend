# LumenChat — Backend API

FastAPI + async SQLAlchemy 2.0 + PostgreSQL 16 + Redis 7 + Ollama (`gemma4:e2b`) backend powering **LumenChat**, a streaming conversational AI workspace with interactive charts, inline SVG diagrams, and follow-up choice chips.

---

## Architecture & Key Capabilities

Built with strict 4-layer separation (`app/api/` -> `app/services/` -> `app/repositories/` -> `app/models/`, alongside `app/llm/` and `app/events/`):

- **Authentication & Security:** Argon2id password hashing (`pwdlib`), HS256 Bearer JWTs, Redis-backed `jti` token revocation on logout, `is_active` enforcement, and per-user resource ownership isolation (`404 NOT_FOUND` on cross-tenant access).
- **Real-Time SSE & Sync Chat Engine:**
  - Typed 9-event SSE stream (`meta`, `thinking`, `tool_call`, `tool_result`, `rich_block`, `token`, `choices`, `done`, `error`) plus non-streaming sync parity.
  - Pure-ASGI `RequestIDMiddleware` inside `CORSMiddleware` so mid-stream client TCP disconnects immediately persist partial responses with `is_stopped = true`.
  - Bounded tool loop (`MAX_TOOL_ITERATIONS=3`) supporting `render_chart` (Recharts payload + fenced ```` ```chart ```` fallback), `render_diagram` (inline SVG), and `present_choices` (follow-up prompt chips).
- **Conversation Lifecycle & Export:** Chronological `sequence`-ordered messages supporting Edit & Branch (`edit_message_id` with retained attachment unlinking), Regenerate, thumbs `up`/`down` feedback, full-text search/date-range pagination, and path-safe Markdown / JSON transcript downloads.
- **Multimodal Image & PDF Attachments:** Magic-byte validated uploads (`PNG`, `JPEG`, `WEBP`, `PDF`, `<= 10 MB`), Pillow EXIF verification + on-demand vision resizing (`<= 1024px`), `pypdf` bounded text extraction + scanned-PDF flagging, path-traversal-guarded disk storage, and `nosniff` binary serving.
- **Caching & Rate Limiting:** Read-through Redis caching (`user_settings`, conversation lists, message pages) and atomic sliding-window sorted-set rate limiters (`X-RateLimit-*`, `429 RATE_LIMIT_EXCEEDED` + `Retry-After`), with automatic fail-open in-memory fallback when Redis is unavailable.
- **Deterministic Offline Mock Mode:** `LLM_PROVIDER=mock` (`MockLLMProvider`) enables deterministic, fast testing of text streaming, chart tools, fenced charts, inline SVG diagrams, choice chips, multimodal prompts, and slow/abort streams without a GPU or Ollama daemon.

> Deeper architecture decisions, security controls, trade-offs, and known limitations are documented in [ARCHITECTURE.md](./ARCHITECTURE.md).

---

## Architecture Diagrams

Browse the full visual gallery in **[docs/diagrams/README.md](./docs/diagrams/README.md)**:

| ID | Diagram | Rendered SVG | Mermaid |
| :--- | :--- | :--- | :--- |
| **B1** | Topology, Containers & 4-Layer FastAPI Separation | [B1 SVG](./docs/diagrams/B1-backend-topology.mmd.drawio.svg) | [`.mmd`](./docs/diagrams/B1-backend-topology.mmd) |
| **B2** | PostgreSQL 16 Database Schema & Alembic Indexes | [B2 SVG](./docs/diagrams/B2-database-schema-er.mmd.drawio.svg) | [`.mmd`](./docs/diagrams/B2-database-schema-er.mmd) |
| **B3** | Auth, Rate Limiting & Fail-Open Cache Sequence | [B3 SVG](./docs/diagrams/B3-auth-and-cache-sequence.drawio.svg) | [`.mmd`](./docs/diagrams/B3-auth-and-cache-sequence.mmd) |
| **B4** | Multimodal Attachments, Bounded Tool Loop & SSE Streaming | [B4 SVG](./docs/diagrams/B4-multimodal-streaming-sequence.mmd.drawio.svg) | [`.mmd`](./docs/diagrams/B4-multimodal-streaming-sequence.mmd) |
| **B5** | Edit & Resend, Regenerate, Delete Cleanup & Export | [B5 SVG](./docs/diagrams/B5-edit-regenerate-cleanup-activity.drawio.svg) | [`.mmd`](./docs/diagrams/B5-edit-regenerate-cleanup-activity.mmd) |

### System Topology (`B1`)
![Backend Topology](./docs/diagrams/B1-backend-topology.mmd.drawio.svg)

<details>
<summary>Expand Database Schema (B2), Auth/Cache (B3), Streaming (B4) & Lifecycle (B5) Diagrams</summary>

#### B2 — Database Schema (ER)
![B2 Database Schema](./docs/diagrams/B2-database-schema-er.mmd.drawio.svg)

#### B3 — Auth, Rate Limiting & Cache Sequence
![B3 Auth and Cache Sequence](./docs/diagrams/B3-auth-and-cache-sequence.drawio.svg)

#### B4 — Multimodal Attachments & SSE Streaming Sequence
![B4 Multimodal Streaming Sequence](./docs/diagrams/B4-multimodal-streaming-sequence.mmd.drawio.svg)

#### B5 — Edit, Regenerate, Delete Cleanup & Export
![B5 Edit Regenerate Cleanup Activity](./docs/diagrams/B5-edit-regenerate-cleanup-activity.drawio.svg)

</details>

---

## Tech Stack

- **Runtime:** Python 3.12, FastAPI, Uvicorn, `uv`
- **Database & Migrations:** PostgreSQL 16, SQLAlchemy 2.0 (`asyncpg`), Alembic
- **Cache & Rate Limit:** Redis 7 (`redis.asyncio`, fail-open in-memory fallback)
- **LLM Integration:** Local Ollama (`httpx` NDJSON `/api/chat`, `/api/tags`) + deterministic `MockLLMProvider`
- **Testing & Quality:** `pytest`, `pytest-asyncio`, `pytest-cov`, `httpx`, `ruff`

---

## LLM Setup (Ollama & Offline Mock Mode)

LumenChat supports **local Ollama** (`LLM_PROVIDER=ollama`, default) and a **deterministic offline mock provider** (`LLM_PROVIDER=mock`) requiring no GPU or external API keys.

### Using Local Ollama (`gemma4:e2b`)
1. **Install Ollama:** Download from [ollama.com](https://ollama.com) (or on Linux: `curl -fsSL https://ollama.com/install.sh | sh`).
2. **Pull the default model** (fits inside 6 GB VRAM with `OLLAMA_NUM_CTX=4096`, supports tool calls, thinking, and image vision):
   ```bash
   ollama pull gemma4:e2b
   ```
   *(To use another pulled Ollama model, set `OLLAMA_DEFAULT_MODEL=<model-tag>` or select it in the UI Settings dialog—all installed models from `GET /api/tags` appear automatically.)*
3. **Expose Ollama for Docker Containers (Linux hosts):**
   Docker containers reach the host via `host.docker.internal:11434`. On Linux, bind Ollama to `0.0.0.0:11434` instead of loopback-only `127.0.0.1`:
   ```bash
   # Manual foreground server
   OLLAMA_HOST=0.0.0.0:11434 ollama serve
   ```
   Or if running via `systemd`:
   ```bash
   sudo systemctl edit ollama
   # Add under [Service]:
   # Environment="OLLAMA_HOST=0.0.0.0:11434"
   sudo systemctl daemon-reload && sudo systemctl restart ollama
   ```
   *(If a local firewall such as `ufw` is active, ensure Docker bridge traffic can reach port `11434`, e.g., `sudo ufw allow in on docker0 to any port 11434 proto tcp`.)*
4. **Verify Ollama is reachable from the backend:**
   ```bash
   curl -fsS http://localhost:8000/health/ready
   # Expected with Ollama running: {"status":"ready","postgres":true,"redis":"ok","llm":"ok"}
   ```

### Running Without a GPU / Ollama (`LLM_PROVIDER=mock`)
To run and test the entire UI, SSE streaming, tool calling, charts, inline SVG diagrams, and multimodal uploads with zero LLM daemon or API keys:
```bash
LLM_PROVIDER=mock docker compose --profile app up --build -d
```

---

## Docker Compose & Local Setup

### Option A: Full-Stack Docker Compose (Backend + Frontend + Postgres + Redis)
Clone [lumenchat-frontend](https://github.com/Aniket1995/lumenchat-frontend) alongside `lumenchat-backend` (`../lumenchat-frontend`), then run:
```bash
# Start with local Ollama (ensure `ollama pull gemma4:e2b` and host Ollama running)
docker compose --profile app up --build -d

# Or start in offline mock mode (no Ollama/GPU required)
# LLM_PROVIDER=mock docker compose --profile app up --build -d

# Seed demo user & sample rich conversation (idempotent)
docker compose exec backend python -m app.db.seed
```
- **Web App (Nginx):** `http://localhost:3000`
- **Backend OpenAPI Docs:** `http://localhost:8000/docs`
- **Readiness Probe:** `curl -fsS http://localhost:3000/health/ready`

*(If running backend + Postgres + Redis only without the frontend repo, use `docker compose --profile backend up --build -d`.)*

### Option B: Local Development Mode (Standalone)

### 1. Install Dependencies
```bash
uv sync --dev
```

### 2. Configure Environment
```bash
cp .env.example .env
```
Update `.env` values as needed (for local production-like runs, change `JWT_SECRET_KEY`).

### 3. Run Database Migrations & Seed Demo Data
Ensure PostgreSQL and Redis are running (matching `DATABASE_URL` and `REDIS_URL`), then run:
```bash
uv run alembic upgrade head
uv run python -m app.db.seed
```
The idempotent seed script creates a demo account with a rich sample conversation (`Platform Architecture & Rich Content Demo`) containing interactive chart, inline SVG diagram, and choice blocks:
- **Email:** `demo@example.com`
- **Password:** `DemoPass123!`

### 4. Start the API Server
```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Open interactive OpenAPI docs at `http://localhost:8000/docs`.

---

## Environment Variables (`.env.example`)

| Variable | Default | Description |
|---|---|---|
| `APP_ENV`, `APP_NAME`, `LOG_LEVEL` | `development`, `"ChatGPT Clone API"`, `INFO` | Runtime metadata and structured JSON log level |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_HOST_PORT` | `chatgpt_clone`, `postgres`, `postgres`, `5433` | PostgreSQL connection parameters |
| `DATABASE_URL` | `postgresql+asyncpg://postgres:postgres@localhost:5433/chatgpt_clone` | Async SQLAlchemy connection string |
| `REDIS_URL`, `REDIS_HOST_PORT` | `redis://localhost:6379/0`, `6379` | Redis URL (`CACHE_FALLBACK_*` configures in-memory fallback) |
| `JWT_SECRET_KEY`, `JWT_ALGORITHM`, `ACCESS_TOKEN_EXPIRE_MINUTES` | `dev-only-...`, `HS256`, `60` | Bearer token signing & TTL |
| `CORS_ORIGINS` | `["http://localhost:5173","http://localhost:3000"]` | Allowed frontend origins |
| `LLM_PROVIDER` | `ollama` | `"ollama"` for live inference or `"mock"` for deterministic offline mode |
| `OLLAMA_BASE_URL`, `DOCKER_OLLAMA_BASE_URL` | `http://localhost:11434`, `http://host.docker.internal:11434` | Native vs Docker host Ollama origins |
| `OLLAMA_DEFAULT_MODEL`, `OLLAMA_NUM_CTX`, `OLLAMA_TIMEOUT_SECONDS` | `gemma4:e2b`, `4096`, `120` | Default model, context budget, and HTTP timeout |
| `OLLAMA_ENABLE_THINKING_DEFAULT`, `MAX_HISTORY_MESSAGES`, `MAX_TOOL_ITERATIONS` | `false`, `16`, `3` | Reasoning flag, sliding history cap, and tool loop bound |
| `RATE_LIMIT_ENABLED`, `RATE_LIMIT_AUTH_*`, `RATE_LIMIT_CHAT_*` | `true`, `20/60s`, `30/60s` | Sliding-window quotas for `/auth/*` and chat/upload routes |
| `ATTACHMENT_STORAGE_DIR`, `MAX_ATTACHMENT_BYTES`, `MAX_ATTACHMENTS_PER_MESSAGE` | `./uploads` (`/app/uploads` in Docker), `10485760`, `4` | Attachment disk storage directory, 10 MB per-file cap, and max files per message |
| `MAX_PDF_STORED_CHARS`, `MAX_PDF_CONTEXT_CHARS`, `IMAGE_VISION_MAX_EDGE_PX`, `MAX_VISION_HISTORY_TURNS` | `40000`, `12000`, `1024`, `2` | Bounded PDF extraction/context budget and vision image resizing/turn caps |

---

## API Endpoints Overview

- **Health:** `GET /health/live`, `GET /health/ready`
- **Auth (`/api/v1/auth`):** `POST /register`, `POST /login`, `POST /logout`, `GET /me`
- **Models & Settings (`/api/v1`):** `GET /models`, `GET /settings`, `PATCH /settings`
- **Attachments (`/api/v1/attachments`):** `POST ""` (multipart upload), `GET /{id}/content`, `GET /{id}/text`, `DELETE /{id}`
- **Conversations (`/api/v1/conversations`):** `GET ""` (`q`, `from`, `to`, `limit`, `offset`), `POST ""`, `GET /{id}`, `PATCH /{id}`, `DELETE /{id}`, `GET /{id}/export?format=md|json`
- **Messages & Chat (`/api/v1/conversations/{id}`):** `GET /messages`, `POST /messages`, `POST /messages/stream`, `POST /messages/{msg_id}/regenerate`, `POST /messages/{msg_id}/regenerate/stream`, `PATCH /messages/{msg_id}/feedback`

---

## Running Tests & Quality Checks

```bash
# Static lint
uv run ruff check app tests

# Unit & integration suite (excludes live Ollama daemon specs)
uv run pytest -m "not live_ollama" --ignore=tests/integration/test_deployed_docker_api.py --cov=app --cov-report=term-missing --cov-fail-under=85

# Live Docker API integration suite (when container stack is running on :8000)
uv run pytest tests/integration/test_deployed_docker_api.py -v
```

---

## Assumptions & Design Trade-Offs

- **VRAM-Constrained Context Budget:** `OLLAMA_NUM_CTX=4096` and `MAX_HISTORY_MESSAGES=16` keep `gemma4:e2b` reliable within a 6 GB GPU memory envelope while preserving leading system prompts.
- **Explicit Service-Boundary Commits:** Write services (`AuthService`, `SettingsService`, `ConversationService`, `MessageService`, `ChatStreamService`) commit transactions via a shared `maybe_commit` hook **before** Redis cache invalidation or returning HTTP responses, avoiding FastAPI post-`yield` read-after-write races on immediate chained requests.
- **Docker -> Host Ollama Networking on Linux:** Reaching host Ollama from the backend container via `host.docker.internal:11434` requires binding host Ollama to `OLLAMA_HOST=0.0.0.0:11434` (and allowing Docker bridge traffic on TCP `11434`).
- **Offline Testability:** `LLM_PROVIDER=mock` allows full FE development, CI checks, and Postman/Newman verification even without local GPU resources.

---

## Demo Video

* **Full-Stack Feature Walkthrough (Google Drive):** [Watch Demo Recording](https://drive.google.com/file/d/1WogAp7oa1xggCR3m440CNTRuqplLGWRz/view?usp=sharing) *(screen recording without audio)*

---

## UI Screenshots (`docs/screenshots/`)

| Login (Dark Default + Demo Fill) | Empty Chat & Starter Prompts |
| :---: | :---: |
| ![LumenChat Desktop Login](./docs/screenshots/desktop-login.png) | ![LumenChat Empty Chat](./docs/screenshots/desktop-empty-chat.png) |

| Rich Demo: GFM Table, Code & Recharts | Rich Demo: SVG Diagram & Choice Chips |
| :---: | :---: |
| ![LumenChat Rich Demo Top](./docs/screenshots/desktop-rich-demo-top.png) | ![LumenChat Rich Demo Bottom](./docs/screenshots/desktop-rich-demo-bottom.png) |

| Live Streamed Thinking vs. Response & Telemetry | Mobile Rich Demo & Navigation Drawer |
| :---: | :---: |
| ![LumenChat Thinking Streamed](./docs/screenshots/desktop-thinking-streamed.png) | ![LumenChat Mobile Rich Demo](./docs/screenshots/mobile-rich-demo.png) ![LumenChat Mobile Drawer](./docs/screenshots/mobile-drawer.png) |

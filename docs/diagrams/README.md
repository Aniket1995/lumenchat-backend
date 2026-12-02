# LumenChat Backend Architecture Diagrams

Code-verified architecture, database schema, sequence, and lifecycle diagrams for **lumenchat-backend**.  
Each diagram is provided as a GitHub-renderable **Draw.io editable SVG** (`*.drawio.svg`) alongside its **Mermaid source** (`*.mmd`).

## Quick Index

| ID | Diagram | Rendered SVG | Mermaid Source |
| :--- | :--- | :--- | :--- |
| **B1** | Topology, Containers & 4-Layer FastAPI Separation | [View SVG](./B1-backend-topology.mmd.drawio.svg) | [Source](./B1-backend-topology.mmd) |
| **B2** | PostgreSQL 16 Database Schema & Alembic Indexes | [View SVG](./B2-database-schema-er.mmd.drawio.svg) | [Source](./B2-database-schema-er.mmd) |
| **B3** | Auth, Sliding-Window Rate Limiting & Fail-Open Cache | [View SVG](./B3-auth-and-cache-sequence.drawio.svg) | [Source](./B3-auth-and-cache-sequence.mmd) |
| **B4** | Multimodal Attachments, Bounded Tool Loop & SSE Streaming | [View SVG](./B4-multimodal-streaming-sequence.mmd.drawio.svg) | [Source](./B4-multimodal-streaming-sequence.mmd) |
| **B5** | Edit & Resend, Regenerate, Delete Cleanup & Export | [View SVG](./B5-edit-regenerate-cleanup-activity.drawio.svg) | [Source](./B5-edit-regenerate-cleanup-activity.mmd) |

---

### B1 — Backend Topology & 4-Layer Architecture
Docker containers, `uploads_data` volume, host Ollama (`gemma4:e2b`), ASGI middleware (`CORSMiddleware`, pure-ASGI `RequestIDMiddleware`), route-level `SlidingWindowRateLimiter`, `CacheService` (Redis + `TTLCache`), and 4-layer FastAPI separation.

> [Open full-size SVG](./B1-backend-topology.mmd.drawio.svg) · [Mermaid source](./B1-backend-topology.mmd)

![B1 Backend Topology](./B1-backend-topology.mmd.drawio.svg)

---

### B2 — PostgreSQL 16 Database Schema (ER Diagram)
Tables (`users`, `user_settings`, `conversations`, `messages`, `attachments`), `ON DELETE CASCADE` relationships, `BIGINT Identity()` monotonic `sequence`, `clock_timestamp()`, and Alembic `0001`–`0003` indexes (`pg_trgm`, partial & covering indexes).

> [Open full-size SVG](./B2-database-schema-er.mmd.drawio.svg) · [Mermaid source](./B2-database-schema-er.mmd)

![B2 Database Schema](./B2-database-schema-er.mmd.drawio.svg)

---

### B3 — Auth, Rate Limiting & Fail-Open Cache Sequence
IP-scoped `SlidingWindowRateLimiter` (`v1:ratelimit:*` Redis ZSET with in-memory `deque` fallback), Argon2id login + HS256 JWT issuance, dual-tier `jti` blocklist revocation (`v1:jwt:blacklist:{jti}`), and fail-open Redis -> `TTLCache` cache-aside reads.

> [Open full-size SVG](./B3-auth-and-cache-sequence.drawio.svg) · [Mermaid source](./B3-auth-and-cache-sequence.mmd)

![B3 Auth and Cache Sequence](./B3-auth-and-cache-sequence.drawio.svg)

---

### B4 — Multimodal Attachments, Bounded Tool Loop & SSE Streaming
Magic-byte upload validation (`Pillow`, `pypdf`), `build_llm_history()` (bounded PDF context + `<=1024px` vision resizing), local `execute_tool()` (`render_chart`, `render_diagram`, `present_choices`) inside `MAX_TOOL_ITERATIONS=3`, optional chart recovery, 9-event SSE stream, and disconnect/cancellation `is_stopped=true` persistence.

> [Open full-size SVG](./B4-multimodal-streaming-sequence.mmd.drawio.svg) · [Mermaid source](./B4-multimodal-streaming-sequence.mmd)

![B4 Multimodal Streaming Sequence](./B4-multimodal-streaming-sequence.mmd.drawio.svg)

---

### B5 — Edit & Resend, Regenerate, Delete Cleanup & Export
Sequence-based suffix truncation with attachment retention (`Edit & Resend`), `Regenerate`, SSE vs. Sync DB commit & post-commit disk cleanup order, `DELETE` conversation storage cleanup, and `.md`/`.json` export formatting.

> [Open full-size SVG](./B5-edit-regenerate-cleanup-activity.drawio.svg) · [Mermaid source](./B5-edit-regenerate-cleanup-activity.mmd)

![B5 Edit Regenerate Cleanup Activity](./B5-edit-regenerate-cleanup-activity.drawio.svg)

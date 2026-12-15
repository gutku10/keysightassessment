-- Shared GPU Job Broker schema.
-- SQLite is the authoritative persistent state.
-- Integer timestamps are simulated seconds (or absolute epoch seconds).

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    team TEXT NOT NULL,
    requested_gpus INTEGER NOT NULL,
    estimated_duration_seconds INTEGER NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    submitted_at INTEGER NOT NULL,
    started_at INTEGER,
    completed_at INTEGER,
    idempotency_key TEXT NOT NULL,
    actual_duration_seconds INTEGER,
    recorded_outcome TEXT,
    -- Globally unique: same key must never create two jobs.
    UNIQUE (idempotency_key)
);

CREATE TABLE IF NOT EXISTS nodes (
    node_id TEXT PRIMARY KEY,
    node_type TEXT NOT NULL,
    gpu_capacity INTEGER NOT NULL,
    hourly_price REAL NOT NULL,
    state TEXT NOT NULL,
    launched_at INTEGER NOT NULL,
    ready_at INTEGER,
    terminated_at INTEGER,
    idle_since INTEGER,
    owner_team TEXT
);

CREATE TABLE IF NOT EXISTS allocations (
    allocation_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL UNIQUE,
    node_id TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    started_at INTEGER NOT NULL,
    ended_at INTEGER,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id),
    FOREIGN KEY (node_id) REFERENCES nodes(node_id)
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    execute_at INTEGER NOT NULL,
    sequence_no INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    -- Stale-event guards (optional fields depending on type)
    related_job_id TEXT,
    related_node_id TEXT,
    idle_epoch INTEGER
);

CREATE INDEX IF NOT EXISTS idx_events_pending
    ON events(status, execute_at, sequence_no);

CREATE TABLE IF NOT EXISTS simulation_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    -- Named sim_time (not current_time) to avoid SQLite's current_time() function.
    sim_time INTEGER NOT NULL,
    next_sequence_no INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS provider_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    rng_state_json TEXT NOT NULL,
    outages_json TEXT NOT NULL,
    next_node_seq INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS capacity_reservations (
    reservation_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL UNIQUE,
    node_type TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    node_id TEXT,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id)
);

-- Billing intervals: one row per node lifetime (closed when terminated).
CREATE TABLE IF NOT EXISTS billing_intervals (
    interval_id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL,
    team TEXT NOT NULL,
    hourly_price REAL NOT NULL,
    started_at INTEGER NOT NULL,
    ended_at INTEGER,
    billed_seconds INTEGER,
    cost REAL,
    FOREIGN KEY (node_id) REFERENCES nodes(node_id)
);

INSERT OR IGNORE INTO simulation_state (id, sim_time, next_sequence_no)
VALUES (1, 0, 1);

INSERT OR IGNORE INTO provider_state (id, rng_state_json, outages_json, next_node_seq)
VALUES (1, '{}', '[]', 1);

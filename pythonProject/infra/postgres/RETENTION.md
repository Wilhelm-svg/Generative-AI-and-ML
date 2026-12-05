# Data retention

`request_logs`, `security_events`, `eval_results`, `agent_runs`, `jobs` and
`predictions` only ever grow. `init.sql` defines `prune_old_rows()`, which deletes
rows older than a number of days, in batches. Nothing runs it automatically.

## Run it once

With the compose stack up (container `ai-platform-postgres`):

```powershell
docker exec ai-platform-postgres psql -U ai -d ai_platform -c "SELECT * FROM prune_old_rows(90);"
```

The result lists the rows deleted per table:

```
   table_name    | rows_deleted
-----------------+--------------
 request_logs    |        12000
 security_events |            0
 ...
```

Arguments: `prune_old_rows(retention_days => 90, batch_size => 5000, max_batches => 1000)`.

- `retention_days` must be at least 1. A smaller value raises an error instead of
  deleting everything.
- Each table is deleted in batches of `batch_size`, at most `max_batches` batches
  per call. If a table's count equals `batch_size * max_batches`, call it again.
- `agent_runs` and `jobs` lose only `completed` and `failed` rows, so work that
  is still pending or running is never deleted.
- It is idempotent: running it twice in a row deletes nothing the second time.
- The function is one transaction, so row locks last until it returns. Prefer
  off-peak hours for a first run against a large backlog, and a smaller
  `max_batches` if it holds locks for too long.

## Run it on a schedule

Pick one. All of them call the same function.

**Linux or macOS host (cron), daily at 03:30:**

```
30 3 * * * docker exec ai-platform-postgres psql -U ai -d ai_platform -v ON_ERROR_STOP=1 -c "SELECT * FROM prune_old_rows(90);"
```

**Windows host (Task Scheduler), daily at 03:30:**

```powershell
schtasks /Create /SC DAILY /ST 03:30 /TN "ai-platform-prune" /TR "docker exec ai-platform-postgres psql -U ai -d ai_platform -v ON_ERROR_STOP=1 -c \"SELECT * FROM prune_old_rows(90);\""
```

**Managed Postgres with the `pg_cron` extension:**

```sql
SELECT cron.schedule('prune-old-rows', '30 3 * * *', $$SELECT prune_old_rows(90)$$);
```

## Existing databases

`init.sql` is idempotent. Re-applying it to an existing database installs the
function and, for databases created before the change, widens
`request_logs.id` from `INTEGER` to `BIGINT`. That widening rewrites the table
once under an exclusive lock, so apply it in a quiet window if the table is large.

```powershell
Get-Content infra/postgres/init.sql -Raw | docker exec -i ai-platform-postgres psql -U ai -d ai_platform -v ON_ERROR_STOP=1
```

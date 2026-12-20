# SOP-101: PostgreSQL Connection Pool Exhaustion
**Symptoms:** HTTP 504 Gateway Timeout or 500 Internal Server Error, API latency > 3500ms, active DB connections at 100%, log message containing `TimeoutError: QueuePool limit of size 20 overflow 10 reached`.
**Root Cause:** Unclosed database sessions in `/api/v1/checkout` or sudden traffic spike saturating PgBouncer pool.
**Immediate Remediation:**
1. Terminate idle transactions: `SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle in transaction' AND state_change < now() - interval '5 minutes';`
2. Scale PgBouncer `default_pool_size` from 20 to 50.
3. Restart payment-worker deployment: `kubectl rollout restart deployment/payment-service -n prod`.
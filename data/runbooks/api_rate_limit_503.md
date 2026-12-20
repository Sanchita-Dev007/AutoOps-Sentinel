# SOP-102: Upstream Gateway Rate Limiting & Circuit Breaker Open
**Symptoms:** Burst of HTTP 429 or 503 errors, payload sizes normal (< 50KB), CPU usage normal (< 45%), error spikes on `/api/v1/auth` or `/api/v1/search`.
**Root Cause:** Credential stuffing bot attack or missing exponential backoff on upstream partner API.
**Immediate Remediation:**
1. Enable strict WAF rate-limiting rule `RULE_BLOCK_BURST_IP` at edge gateway.
2. Flush Redis rate-limit bucket: `redis-cli DEL rate_limit:auth_gateway`.
3. Activate fallback cache mode in config service.
# SOP-103: Worker Container Memory Leak & OOMKill Risk
**Symptoms:** Gradual rise in `memory_mb` (> 3600MB out of 4096MB), `cpu_usage` > 88%, latency steadily climbing from 200ms to 2500ms, HTTP 502 Bad Gateway.
**Root Cause:** Unbounded in-memory caching of large media payloads (> 500KB) inside `/api/v1/report-export`.
**Immediate Remediation:**
1. Trigger heap dump snapshot for diagnostics: `jcmd 1 GC.heap_dump /tmp/heap.hprof`.
2. Roll back recent worker release or restart pod: `kubectl delete pod -l app=export-worker --grace-period=30`.
3. Enforce streaming response pagination in `export_controller`.
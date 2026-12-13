# Label audit review sheet

For each candidate, answer one question: **does this section, on its own, state every key fact of the expected answer?** Write `yes` or `no` in the Verdict line, without looking at anyone else's verdicts. Only `yes` verdicts confirmed by both reviewers lead to a label change, recorded in eval/CHANGELOG.md.

## G-02 (debug-symptom)

**Question:** Kafka consumer lag keeps growing and adding more consumers made it worse. What caused this last time and how was it fixed?

**Expected answer:** PM-007 (ledger-service). A new per-message enrichment call made a batch of 500 records take up to 5 minutes, exceeding max.poll.interval.ms (300000), so consumers were removed from the group and the group rebalanced continuously; more consumers meant more rebalances. The fix reduced max.poll.records from 500 to 50, cached the enrichment results, and switched to cooperative sticky assignment.

**Labelled `PM-007#root-cause`:** The new enrichment call added about 600 ms per message. With `max.poll.records=500`, one batch took up to 5 minutes, exceeding `max.poll.interval.ms=300000` (5 minutes). The broker considered the consumer dead and triggered a rebalance; the consumer's commit then failed and the batch was reprocessed after rejoining. Every consumer hit the same limit, so the group was rebalancing most of the time. Adding consumers increased rebalance frequency rather than throughput.

**Labelled `PM-007#resolution`:** `max.poll.records` was reduced to 50, keeping each poll loop well under the interval. Enrichment results are now cached, reducing per-message time to about 40 ms. The group switched to cooperative sticky assignment to make rebalances incremental.

### Candidate `PM-007#timeline` (coverage 0.65)

All times UTC.
- 13:05 New ledger-service version deployed; it adds an enrichment call per message.
- 13:20 Alert: consumer lag above 100,000 messages.
- 13:42 Logs show `CommitFailedException` and members being removed from the group.
- 14:30 Scaling consumers from 12 to 24 makes the situation worse; rebalances become more frequent.
- 15:10 On-call identifies that batch processing time exceeds `max.poll.interval.ms`.
- 15:25 `max.poll.records` reduced from 500 to 50; rebalancing stops.
- 16:11 Lag drained to zero; incident resolved.

Verdict: no (missing batch duration of up to 5 minutes, max.poll.interval.ms threshold of 300000, caching enrichment results, and switching to cooperative sticky assignment)

## G-03 (debug-symptom)

**Question:** Merchants are being logged out of the dashboard at random. Has this happened before, and what was the cause and fix?

**Expected answer:** Yes, PM-017. Large report previews were cached in the same Redis instance as sessions; when it hit maxmemory, the allkeys-lru policy evicted session keys. The fix moved previews to a separate cache cluster and set the session instance to noeviction so that writes fail loudly instead of sessions disappearing.

**Labelled `PM-017#root-cause`:** The session store and the new report preview cache shared one Redis instance. Each preview was 200 to 600 KB, compared with about 2 KB per session. The instance was configured with `allkeys-lru`, which allows eviction of any key, including sessions without TTLs. Nothing alerted on evictions because eviction is expected behaviour for a cache, and the instance had been labelled as a cache even though sessions require durability.

**Labelled `PM-017#resolution`:** Preview caching was disabled and the preview keys removed. Previews now use a separate cache cluster. The session instance was switched to `maxmemory-policy noeviction` and is monitored as a datastore: writes fail loudly instead of sessions disappearing silently.

### Candidate `PM-017#summary` (coverage 0.54)

Merchants were logged out of the dashboard repeatedly over several hours. The Redis instance storing sessions reached its memory limit after a new feature started storing large report previews in the same instance. With `maxmemory-policy allkeys-lru`, Redis evicted the least recently used keys, which were often valid sessions of merchants who had been idle for a few minutes.

Verdict: no (missing fixes: moving previews to a separate cache cluster and setting the session Redis instance to noeviction so writes fail loudly instead of sessions disappearing)

### Candidate `PM-017#action-items` (coverage 0.42)

- [x] Move report previews to a dedicated cache cluster (Dashboard team).
- [x] Set `noeviction` on session Redis and alert at 75% memory (SRE team).
- [x] Alert on any `evicted_keys` increase for instances tagged as datastores (SRE team).
- [ ] Inventory every Redis instance and classify it as cache or datastore (Platform team).

Verdict: no (missing root cause details: report previews sharing the session Redis instance, allkeys-lru evicting sessions, and why noeviction prevents silent session loss)

### Candidate `PM-017#timeline` (coverage 0.33)

All times UTC.
- 10:00 Report preview feature enabled; previews cached in `redis-sessions` with a 24-hour TTL.
- 12:30 `used_memory` reaches `maxmemory` (8 GB); `evicted_keys` counter starts rising.
- 13:10 Support receives the first reports of random logouts.
- 15:45 Dashboard on-call correlates logouts with the eviction counter.
- 16:05 Report preview caching disabled; previews deleted with a key-pattern scan.
- 16:20 Evictions stop; incident resolved.

Verdict: no (missing allkeys-lru eviction policy explanation, moving previews to a dedicated cache cluster, and setting noeviction on the session instance)

## G-05 (debug-symptom)

**Question:** p99 latency on the API gateway spikes even though average CPU usage is only about a third of the limit. What was the cause and what did we change?

**Expected answer:** PM-021. The CPU limit is enforced by the CFS quota in 100 ms periods; bursts of work used the quota early in each period and the process was throttled for the rest of it, which averages hide. The CPU limit was removed for api-gateway while keeping CPU requests, latency-sensitive services may opt out of limits, and a throttling alert was added.

**Labelled `PM-021#root-cause`:** CPU limits in Kubernetes are enforced as a quota per 100 ms period. api-gateway handles connection bursts with many threads, so it could consume its 100 ms of CPU time in the first 20 to 30 ms of a period and then wait. Average utilisation looked low because it is averaged over seconds. The CPU limit had been added by a cluster-wide policy six months earlier, applied without load tests on latency-sensitive services. Note that the timeline above covers the diagnosis on day 5 only; the latency problem itself lasted five days.

**Labelled `PM-021#resolution`:** CPU limits were removed for api-gateway while keeping CPU requests for scheduling. The cluster policy now allows latency-sensitive services to opt out of CPU limits. A throttling ratio alert was added for all services.

### Candidate `PM-021#summary` (coverage 0.60)

api-gateway p99 latency spiked every few seconds even though average CPU usage was only 35% of the limit. The container CPU limit of 1 core was enforced by the Linux CFS quota in 100 ms periods, and bursts of TLS handshakes used the whole quota early in a period, so the process was throttled for the rest of it.

Verdict: no (missing fixes: removing CPU limits for api-gateway while keeping CPU requests, allowing latency-sensitive services to opt out of CPU limits, and adding a throttling alert)

## G-10 (debug-error)

**Question:** api-gateway logs show "x509: certificate has expired or is not yet valid" on calls to auth-service. Why did this happen last time and how did we recover?

**Expected answer:** PM-005. cert-manager renewal had been failing because a staging job used up the internal CA issuer's shared rate limit, and nothing alerted on the failed renewals. Recovery was issuing a certificate manually, stopping the staging job, and adding per-namespace rate limits on the issuer.

**Labelled `PM-005#root-cause`:** cert-manager attempts renewal 15 days before expiry. The internal CA issuer had been reconfigured with a stricter rate limit of 10 certificates per hour shared by all namespaces. A misbehaving staging job requested certificates in a loop and consumed the limit, so every renewal attempt for `auth-service-mtls` failed with a rate-limit error. cert-manager recorded the failure in the Certificate resource status, but nothing alerted on it.

**Labelled `PM-005#resolution`:** A certificate was issued manually and the staging job was stopped. The issuer now has per-namespace rate limits so one namespace cannot starve another.

### Candidate `PM-005#timeline` (coverage 0.50)

All times UTC.
- 03:00 Certificate `auth-service-mtls` reaches its notAfter time.
- 03:02 Alert: api-gateway upstream errors above 20%; logs show `x509: certificate has expired or is not yet valid`.
- 03:15 Night on-call joins; suspects a recent gateway deploy and rolls it back with no effect.
- 03:38 On-call inspects the certificate and confirms expiry.
- 03:52 Manual renewal through cert-manager fails with an issuer rate-limit error.
- 04:05 A certificate is issued manually from the internal CA and mounted as a secret.
- 04:11 Error rate returns to baseline.

Verdict: no (missing root cause details: staging job consuming the shared rate limit and lack of alerting on failed renewals; missing fixes: stopping the staging job and adding per-namespace rate limits)

## G-14 (debug-error)

**Question:** PostgreSQL writes fail with "No space left on device" and the pg_wal directory is huge. What caused this before and what did we do?

**Expected answer:** PM-002. An inactive logical replication slot (cdc_analytics_v1) left behind when the CDC pipeline was replaced forced the primary to retain WAL, with max_slot_wal_keep_size unset. The orphaned slot was dropped, and max_slot_wal_keep_size was set to 200 GB.

**Labelled `PM-002#root-cause`:** Three weeks earlier, the analytics team replaced the change-data-capture pipeline and stopped the consumer of slot `cdc_analytics_v1`, but did not drop the slot. A logical replication slot forces the primary to keep every WAL segment the consumer has not confirmed, so WAL grew continuously. `max_slot_wal_keep_size` was unset (unlimited), so nothing capped the retention. The 90% disk alert fired only six minutes before the disk was full because WAL growth accelerated during the morning batch import.

**Labelled `PM-002#resolution`:** The orphaned slot was dropped, freeing 1.6 TB after the next checkpoint. `max_slot_wal_keep_size` was set to 200 GB so a stalled slot is invalidated instead of filling the disk.

### Candidate `PM-002#timeline` (coverage 0.41)

All times UTC.
- 09:10 Alert: orders-db disk usage above 90%.
- 09:16 Disk reaches 100%; PostgreSQL enters read-only behaviour, writes fail with "No space left on device".
- 09:19 SEV1 declared; checkout-api error rate at 100%.
- 09:31 Database on-call finds 1.6 TB in `pg_wal` and an inactive replication slot named `cdc_analytics_v1`.
- 09:44 Slot dropped with `pg_drop_replication_slot`; PostgreSQL removes old WAL segments at the next checkpoint.
- 09:58 Writes succeed again; checkout error rate returns to baseline.

Verdict: no (missing orphaned logical replication slot from replacing the CDC pipeline, max_slot_wal_keep_size being unset, and setting max_slot_wal_keep_size to 200 GB)

### Candidate `PM-002#action-items` (coverage 0.41)

- [x] Set `max_slot_wal_keep_size = 200GB` on all PostgreSQL primaries (Database team).
- [x] Alert on replication slot lag above 50 GB and on inactive slots older than 24 hours (Database team).
- [ ] Add disk growth-rate alerting (predicted full within 4 hours), not only a static 90% threshold (SRE team).
- [ ] Decommission checklist for CDC consumers must include dropping their slots (Analytics team).

Verdict: no (missing full root cause context—such as the orphaned CDC slot and unset max_slot_wal_keep_size—and the immediate remediation action of dropping the orphaned cdc_analytics_v1 slot)

## G-15 (pattern)

**Question:** Which incidents were caused by retrying a non-idempotent operation after a timeout?

**Expected answer:** PM-006, where charge requests were retried without an idempotency key after the client timeout was lowered to 5 seconds, causing duplicate card charges; and PM-013, where notification-service retried email sends after a 10-second client timeout without a deduplication ID, so each timed-out request still produced an email.

**Labelled `PM-006#root-cause`:** checkout-api wraps payments-gateway calls in a generic retry policy (3 attempts with backoff) that was originally applied only to idempotent reads. A refactor in May applied the same policy to the charge call. The processor supports an `Idempotency-Key` header, but payments-gateway did not send it. With a 30 s timeout, retries almost never triggered; with 5 s, every slow processor response produced up to three charges, because the first request was still being processed when the retry arrived.

**Labelled `PM-013#root-cause`:** notification-service used an HTTP client timeout of 10 s for the provider's send endpoint and retried up to 8 times on timeout. The provider continued processing requests after our client gave up, so every timed-out request still produced an email. Messages had no deduplication key, although the provider supports one through a `Message-Dedup-Id` header.

### Candidate `PM-006#summary` (coverage 0.53)

After the payments-gateway client timeout was lowered from 30 s to 5 s, slow responses from the card processor caused checkout-api to retry charge requests. The retries did not carry an idempotency key, so the processor treated each retry as a new charge. Some shoppers were charged two or three times for one order.

Verdict: no (missing the other required incident PM-013 involving email send retries after a 10-second timeout without a deduplication ID)

### Candidate `PM-006#timeline` (coverage 0.47)

All times UTC.
- 10:00 Deploy lowers payments-gateway client timeout to 5 s to reduce tail latency.
- 11:20 Card processor latency rises (p95 7 s) due to an issue on their side.
- 11:48 Shopper complaints of double charges reach merchant support channels.
- 12:30 Payments on-call confirms multiple processor charge IDs per order ID.
- 12:41 Timeout change reverted; retries disabled for charge requests.
- 12:48 No new duplicates observed. Refund job started at 13:10.

Verdict: no (missing lack of an idempotency key in PM-006 and completely missing PM-013)

## G-16 (pattern)

**Question:** Which incidents happened because one slow dependency or tenant used up a shared pool of threads or workers?

**Expected answer:** PM-015, where a hanging card processor occupied all 200 threads of payments-gateway's shared pool and blocked other payment methods; and PM-027, where one slow, high-volume merchant webhook endpoint occupied webhook-dispatcher's shared worker pool.

**Labelled `PM-015#root-cause`:** payments-gateway used a single shared thread pool of 200 threads for all outbound providers, a 30-second timeout and no circuit breaker. When one provider hung, its requests occupied every thread, starving other providers. Failover to the backup processor existed but was manual and depended on the gateway being able to process the control request.

**Labelled `PM-027#root-cause`:** Deliveries were dispatched from one FIFO queue to a shared worker pool, with no limit on concurrent requests per destination host. A slow destination with high volume therefore occupied the pool, creating head-of-line blocking for everyone else. The 30-second timeout made each blocked worker unavailable for a long time. This is the same isolation failure as PM-015, in a different service.

### Candidate `PM-027#summary` (coverage 0.79)

A large merchant's webhook endpoint started taking 25 seconds to respond. webhook-dispatcher uses a shared pool of 64 delivery workers, and the merchant's high event volume meant that almost every worker was soon waiting on that one endpoint. Webhook deliveries for all other merchants were delayed by up to 52 minutes.

Verdict: no (missing PM-015 and its details about a hanging card processor occupying all 200 threads of payments-gateway's shared pool)

### Candidate `PM-015#timeline` (coverage 0.67)

All times UTC.
- 19:10 Card processor starts timing out on about 30% of requests.
- 19:14 Alert: payments-gateway success rate below 90%.
- 19:22 payments-gateway thread pool reaches 200 of 200 busy threads; all payment methods start failing.
- 19:35 On-call routes card traffic to the backup processor using a manual switch; switch takes effect slowly because the gateway is saturated.
- 19:50 payments-gateway pods restarted to clear hung threads.
- 20:08 Card processor recovers; traffic moved back.

Verdict: no (does not explicitly state that the thread pool was shared, and completely misses PM-027)

## G-17 (pattern)

**Question:** Which incidents were caused by a time or clock problem?

**Expected answer:** PM-010, where a local-time cron schedule at 01:30 ran twice when daylight saving time ended and produced duplicate invoices; and PM-028, where one node's clock drifted beyond the 60-second validation leeway and tokens were rejected.

**Labelled `PM-010#root-cause`:** The scheduler stored cron expressions in local time per billing region and evaluated them with wall-clock time. The invoicing job was scheduled at 01:30 local, a time that occurs twice when daylight saving time ends. billing-service did not enforce uniqueness on the pair of merchant ID and billing period, so the second run created a second invoice instead of failing. The same weakness existed for the spring transition, where 02:30 local does not exist, but that job was scheduled at 01:30 and did not trigger the problem.

**Labelled `PM-028#root-cause`:** The time synchronisation daemon on `pool-b-17` crashed after a package update and was not restarted, because its service unit lacked a restart policy. Clocks drift slowly, so the offset grew over several days until it exceeded the 60-second leeway auth-service allows when validating `nbf` and `iat`. There was no monitoring of clock offset on nodes.

### Candidate `PM-028#resolution` (coverage 0.46)

The node was drained and replaced. The node image now includes a restart policy for the time daemon, and a node exporter metric for clock offset alerts at 1 second. auth-service leeway was kept at 60 seconds; widening it would hide real problems.

Verdict: no (missing PM-028 root cause—clock drift exceeding the 60-second validation leeway causing token rejections—and completely misses PM-010)

## G-22 (change-risk)

**Question:** Before we lower an HTTP client timeout to cut tail latency, which past incidents should we know about?

**Expected answer:** PM-006: lowering the payments-gateway client timeout from 30 s to 5 s made retries fire on slow processor responses, and without idempotency keys this caused duplicate charges. PM-013 shows the same timeout-then-retry problem for email sends. Lower timeouts only when retried calls are idempotent.

**Labelled `PM-006#root-cause`:** checkout-api wraps payments-gateway calls in a generic retry policy (3 attempts with backoff) that was originally applied only to idempotent reads. A refactor in May applied the same policy to the charge call. The processor supports an `Idempotency-Key` header, but payments-gateway did not send it. With a 30 s timeout, retries almost never triggered; with 5 s, every slow processor response produced up to three charges, because the first request was still being processed when the retry arrived.

**Labelled `PM-013#root-cause`:** notification-service used an HTTP client timeout of 10 s for the provider's send endpoint and retried up to 8 times on timeout. The provider continued processing requests after our client gave up, so every timed-out request still produced an email. Messages had no deduplication key, although the provider supports one through a `Message-Dedup-Id` header.

### Candidate `PM-013#timeline` (coverage 0.36)

All times UTC.
- 18:00 Email provider latency rises to 12 s per send.
- 18:05 Shoppers start receiving duplicate confirmations.
- 18:35 Merchant reports on the community forum reach support.
- 19:02 Notification on-call sees the send queue growing while the success count is higher than order count.
- 19:20 Retries disabled for email sends; duplicates stop.
- 19:30 Provider notifies us of the throttle. Incident mitigated; throttle lifted at 00:30.

Verdict: no (missing timeout and missing deduplication ID / non-idempotent retry details, missing PM-006, and missing the takeaway to lower timeouts only when retried calls are idempotent)

### Candidate `PM-013#action-items` (coverage 0.36)

- [x] Send a deduplication ID with every message (Notifications team).
- [x] Retry only on explicit retryable error codes, never on client timeout (Notifications team).
- [ ] Separate sending domains for transactional and account-security email (Notifications team).
- [ ] Alert when emails sent per order exceed 1.5 over 10 minutes (SRE team).

Verdict: no (missing PM-006, the timeout-reduction retry mechanism, and the general guidance on idempotency before lowering timeouts)

### Candidate `PM-013#lessons-learned` (coverage 0.36)

This is the same pattern as PM-006: a timeout followed by a retry of a non-idempotent operation. Retry policies should be reviewed together with the idempotency of the downstream call.

Verdict: no (missing key concrete facts from PM-006—lowering timeout from 30 s to 5 s without an idempotency key causing duplicate charges—and from PM-013—email send retries after timeout causing duplicate emails)

### Candidate `PM-013#summary` (coverage 0.29)

notification-service sent duplicate order confirmation emails, up to nine copies per order. The email provider accepted each message but responded slowly, and notification-service treated the slow response as a failure and retried. Shoppers complained and several merchants' sending domains were flagged for spam.

Verdict: no (missing explicit mention of no deduplication ID / non-idempotent retries in PM-013, missing PM-006, and missing the timeout guidance)

### Candidate `PM-013#resolution` (coverage 0.29)

Retries on timeout were disabled for sends. Each message now carries a deduplication ID derived from order ID and template, and the timeout was raised to 30 s. The deliverability team worked with the provider to lift the throttle.

Verdict: no (only covers PM-013 remediation, missing the incident cause/mechanism and completely missing PM-006 and the timeout takeaway)


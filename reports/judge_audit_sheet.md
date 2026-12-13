# Judge audit sheet

For each claim, decide one thing: **does the CONTEXT shown for that question support the claim?** Use only the context. Supported means the context states it, in the same or different words. Not supported means the context contradicts it, gives a different number or name, or does not say it. Write `yes` or `no` after `Human:`. The judge's verdicts are deliberately not shown.

## G-01

**Question:** Pods of a JVM service keep restarting with OOMKilled, but the application logs show no OutOfMemoryError. Have we seen this before, and what was the cause and fix?

**CONTEXT**

> **[PM-008#summary] PM-008: search-service OOMKilled restart loop from an unbounded cache | Summary**
>
> search-service pods were repeatedly killed by Kubernetes with reason `OOMKilled`. A new in-memory cache for query suggestions had no size limit and grew until the JVM exceeded the container memory limit. Product search was degraded across storefronts for 49 minutes.

> **[PM-008#action-items] PM-008: search-service OOMKilled restart loop from an unbounded cache | Action Items**
>
> - [x] Bound all in-process caches by entry count and TTL (Search team).
> - [x] Use `MaxRAMPercentage` instead of a fixed `-Xmx` (Platform team).
> - [ ] Alert on container restarts with reason OOMKilled more than 3 times in 15 minutes (SRE team).
> - [ ] Add a memory soak test of 2 hours to the release checklist for JVM services (Search team).

> **[PM-008#timeline] PM-008: search-service OOMKilled restart loop from an unbounded cache | Timeline**
>
> All times UTC.
> - 08:30 search-service 4.12 deployed, adding a suggestion cache.
> - 09:05 First pods restarted with `OOMKilled`; container memory limit 4 GiB.
> - 09:12 Alert: search-service availability below 95%.
> - 09:25 Restart count climbs; pods crash about 35 minutes after start.
> - 09:40 Heap dump from a pod shows 2.9 GB held by `SuggestionCache` entries.
> - 09:54 Rollback to 4.11 completed; pods stable.

> **[PM-008#lessons-learned] PM-008: search-service OOMKilled restart loop from an unbounded cache | Lessons Learned**
>
> An OOMKill leaves no application error, so the logs looked clean while the pods kept dying. Every cache needs an eviction policy from day one.

**J-01** This issue has been seen before

Human: Yes (PM-008 documents a previous OOMKilled restart loop in search-service.) 

**J-02** The first pods were restarted with OOMKilled after 35 minutes

Human: Yes (The timeline states that pods crashed about 35 minutes after starting, with OOMKilled restarts.)

**J-03** A heap dump showed 2.9 GB held by SuggestionCache entries

Human: Yes(The heap dump showed 2.9 GB held by SuggestionCache entries.)

**J-04** The container memory limit was set to 4 GiB

Human: Yes (The timeline explicitly states that the container memory limit was 4 GiB.)

**J-05** Implementing an eviction policy for the cache and using MaxRAMPercentage instead of a fixed -Xmx fixed the issue

Human: No (The context lists cache bounding and MaxRAMPercentage as completed action items, but the incident timeline identifies rollback to 4.11 as the recovery action. It does not explicitly state that those two changes fixed this incident.)

## G-02

**Question:** Kafka consumer lag keeps growing and adding more consumers made it worse. What caused this last time and how was it fixed?

**CONTEXT**

> **[PM-007#lessons-learned] PM-007: Ledger consumer lag from a Kafka rebalance storm | Lessons Learned**
>
> Lag was a symptom; the rebalance rate was the signal. Scaling out a consumer group that is failing liveness checks makes it worse.

> **[PM-007#timeline] PM-007: Ledger consumer lag from a Kafka rebalance storm | Timeline**
>
> All times UTC.
> - 13:05 New ledger-service version deployed; it adds an enrichment call per message.
> - 13:20 Alert: consumer lag above 100,000 messages.
> - 13:42 Logs show `CommitFailedException` and members being removed from the group.
> - 14:30 Scaling consumers from 12 to 24 makes the situation worse; rebalances become more frequent.
> - 15:10 On-call identifies that batch processing time exceeds `max.poll.interval.ms`.
> - 15:25 `max.poll.records` reduced from 500 to 50; rebalancing stops.
> - 16:11 Lag drained to zero; incident resolved.

> **[PM-007#summary] PM-007: Ledger consumer lag from a Kafka rebalance storm | Summary**
>
> ledger-service consumers repeatedly left and rejoined their Kafka consumer group, causing continuous rebalances. While the group was rebalancing, no partitions were consumed, so lag on the `payments.settled` topic grew to 2.1 million messages and merchant balances were delayed by more than three hours.

> **[PM-007#root-cause] PM-007: Ledger consumer lag from a Kafka rebalance storm | Root Cause**
>
> The new enrichment call added about 600 ms per message. With `max.poll.records=500`, one batch took up to 5 minutes, exceeding `max.poll.interval.ms=300000` (5 minutes). The broker considered the consumer dead and triggered a rebalance; the consumer's commit then failed and the batch was reprocessed after rejoining. Every consumer hit the same limit, so the group was rebalancing most of the time. Adding consumers increased rebalance frequency rather than throughput.

**J-06** To fix the issue, max.poll.records was reduced from 500 to 50, which stopped the rebalancing and allowed the lag to drain to zero

Human: Yes (The timeline explicitly states that reducing max.poll.records from 500 to 50 stopped rebalancing and allowed lag to drain to zero.)

**J-07** This change prevented the consumer from hitting the same limit, thus resolving the incident

Human: Yes (The root cause was batch processing exceeding max.poll.interval.ms. Reducing the batch size stopped rebalancing, supporting the claim that consumers no longer hit that limit.)

## G-03

**Question:** Merchants are being logged out of the dashboard at random. Has this happened before, and what was the cause and fix?

**CONTEXT**

> **[PM-017#impact] PM-017: Session keys evicted from Redis under memory pressure | Impact**
>
> - About 9,000 merchants were logged out at least once; some up to 10 times.
> - Unsaved product edits were lost for merchants logged out mid-edit.
> - No security impact; evicted sessions could not be reused.

> **[PM-016#impact] PM-016: All access tokens rejected after signing key rotation without overlap | Impact**
>
> - 100% of authenticated requests failed for 20 minutes; partial failures for a further 11 minutes.
> - All merchant dashboard sessions ended; merchants had to log in again.
> - API integrations using client-credential tokens failed until their tokens were reissued.

> **[PM-025#timeline] PM-025: Reporting ETL overloaded the read replica and caused replication lag | Timeline**
>
> All times UTC.
> - 10:00 New ETL job `daily_merchant_revenue_v2` starts on a 15-minute schedule.
> - 10:30 Alert: replica lag above 5 minutes.
> - 11:00 Lag above 30 minutes; dashboard staleness tickets arrive.
> - 11:20 Database on-call identifies the ETL query with `pg_stat_activity`; its plan is a sequential scan.
> - 11:35 ETL job paused; replica starts catching up.
> - 12:05 Lag back below 5 seconds. Incident resolved.

> **[PM-017#summary] PM-017: Session keys evicted from Redis under memory pressure | Summary**
>
> Merchants were logged out of the dashboard repeatedly over several hours. The Redis instance storing sessions reached its memory limit after a new feature started storing large report previews in the same instance. With `maxmemory-policy allkeys-lru`, Redis evicted the least recently used keys, which were often valid sessions of merchants who had been idle for a few minutes.

**J-08** This incident has happened before, specifically PM-016

Human: Yes (PM-016 also caused all merchant dashboard sessions to end, requiring merchants to log in again.)

**J-09** The issue was resolved once the tokens were reissued

Human: No (The context says API integration tokens were reissued, but does not state that reissuing tokens alone resolved the entire incident.)

**J-10** The problem was not related to the Redis instance or session keys

Human: No (This contradicts PM-017, which explicitly identifies Redis memory pressure and eviction of valid session keys as the root cause.)

**J-11** The Redis instance was configured to use maxmemory-policy allkeys-lru

Human: Yes (The context explicitly states that Redis used maxmemory-policy allkeys-lru.)

**J-12** The Redis instance evicted the least recently used keys, including valid sessions, when the memory limit was reached

Human: Yes (The context states that Redis evicted least recently used keys, including valid merchant sessions, after reaching its memory limit.)

## G-04

**Question:** Every deploy of a service causes a burst of 5xx errors for about two minutes that then goes away by itself. What caused this pattern before?

**CONTEXT**

> **[PM-021#root-cause] PM-021: api-gateway latency spikes caused by CPU throttling | Root Cause**
>
> CPU limits in Kubernetes are enforced as a quota per 100 ms period. api-gateway handles connection bursts with many threads, so it could consume its 100 ms of CPU time in the first 20 to 30 ms of a period and then wait. Average utilisation looked low because it is averaged over seconds. The CPU limit had been added by a cluster-wide policy six months earlier, applied without load tests on latency-sensitive services. Note that the timeline above covers the diagnosis on day 5 only; the latency problem itself lasted five days.

> **[PM-013#root-cause] PM-013: Order confirmation emails sent up to 9 times by a retry loop | Root Cause**
>
> notification-service used an HTTP client timeout of 10 s for the provider's send endpoint and retried up to 8 times on timeout. The provider continued processing requests after our client gave up, so every timed-out request still produced an email. Messages had no deduplication key, although the provider supports one through a `Message-Dedup-Id` header.

> **[PM-018#impact] PM-018: Traffic routed to pods that were not ready after a Helm chart change | Impact**
>
> - During each of four deploys that day, 20 to 35% of catalog-api requests failed for about 2 minutes.
> - Product pages on storefronts showed "temporarily unavailable" during those bursts.
> - Total error budget consumed: 38% of the monthly budget in one day.

> **[PM-011#timeline] PM-011: Public API rate limit set to 10 requests per second by a unit mistake | Timeline**
>
> All times UTC.
> - 15:12 Config change merged and pushed to config-service; api-gateway reloads within 30 seconds.
> - 15:14 Alert: API 429 rate above 10%.
> - 15:20 On-call sees the 429 spike starting exactly at the config reload.
> - 15:31 Config diff reviewed; the overrides block had been replaced, not merged.
> - 15:45 Previous config version restored; 429 rate returns to baseline.

**J-13** The pattern of 5xx errors during deploys is likely caused by the traffic being routed to pods that were not ready after a Helm chart change

Human: Yes (PM-018 explicitly identifies traffic being routed to unready pods after a Helm chart change.)

**J-14** The Helm chart change caused the catalog-api requests to fail for about 2 minutes

Human: Yes (PM-018 states that 20–35% of catalog-api requests failed for about two minutes during each of four deploys.)

**J-15** The fact that the 5xx errors go away by themselves after the deploy is complete suggests that it is a temporary issue related to the deployment process

Human: No (The context does not explicitly state that the errors disappear by themselves after deployment completes.)

## G-06

**Question:** About one in eight logins fails with "token used before issued", and retrying usually works. What was behind this last time?

**CONTEXT**

> **[PM-016#impact] PM-016: All access tokens rejected after signing key rotation without overlap | Impact**
>
> - 100% of authenticated requests failed for 20 minutes; partial failures for a further 11 minutes.
> - All merchant dashboard sessions ended; merchants had to log in again.
> - API integrations using client-credential tokens failed until their tokens were reissued.

> **[PM-016#summary] PM-016: All access tokens rejected after signing key rotation without overlap | Summary**
>
> A scheduled rotation of the JWT signing key in auth-service removed the old public key from the JWKS endpoint at the same moment the new key started signing. api-gateway caches JWKS for 15 minutes, so it could not verify tokens signed with the new key, and tokens signed with the old key failed in services that had already refreshed. Every merchant was effectively logged out and API clients failed authentication.

> **[PM-028#impact] PM-028: Clock drift on a node caused tokens to be rejected as not yet valid | Impact**
>
> - About 12% of login attempts failed over 6 hours on a weekday.
> - Users who retried often succeeded because the next request hit a different pod.
> - No security impact.

> **[PM-029#resolution] PM-029: Credential stuffing attack overloaded the login endpoint | Resolution**
>
> A bot challenge was enabled at the CDN for login, rate limits were added per username and per device fingerprint, and auth-service rejects unknown usernames using a cheap check before running password verification, with constant-time responses to avoid leaking account existence.

**J-16** The issue was caused by a clock drift on a node

Human: Yes (PM-028 explicitly identifies clock drift on a node and reports that about 12% of login attempts failed.)

**J-17** The issue was resolved by adjusting the clock on the affected node to ensure accurate token validation

Human: No (The context does not state that adjusting the affected node's clock resolved the issue.)

**J-18** The clock drift was likely due to a misconfigured or outdated clock synchronization mechanism

Human: No (The context does not mention a misconfigured or outdated clock synchronization mechanism.)

## G-07

**Question:** Products added yesterday do not show up in search results, but the nightly reindex job reports success. What happened when we saw this before?

**CONTEXT**

> **[PM-030#summary] PM-030: Search results stale for two days after a failed reindex alias swap | Summary**
>
> The nightly full reindex builds a new search index and then moves the `products` alias from the old index to the new one. On two consecutive nights the alias swap failed because the new index was missing a required mapping, but the job reported success. Storefront search kept serving the old index, so new and updated products did not appear in results for about two days.

> **[PM-030#timeline] PM-030: Search results stale for two days after a failed reindex alias swap | Timeline**
>
> All times UTC.
> - 02:00 (day 1) Nightly reindex runs; alias swap fails; job exits with status 0.
> - 02:00 (day 2) Same failure repeats.
> - 09:30 (day 3) Merchant ticket: "products added yesterday do not show in search".
> - 10:15 Search on-call finds the alias still pointing at the index from day 0.
> - 10:40 Reindex job logs show a mapping error during the alias swap step, logged as a warning.
> - 11:20 Mapping fixed and reindex run manually; alias swapped. Incident resolved.

> **[PM-030#impact] PM-030: Search results stale for two days after a failed reindex alias swap | Impact**
>
> - New products created over 2 days were missing from search for about 2,400 merchants.
> - Price changes did not appear in search results, although product pages showed correct prices.
> - Two merchants ran a promotion whose items could not be found through search.

> **[PM-030#resolution] PM-030: Search results stale for two days after a failed reindex alias swap | Resolution**
>
> The template was fixed and a manual reindex completed. The reindex script now fails on any error during the alias swap, and a freshness check compares the newest product update time in the database with the newest document in the served index.

**J-19** The nightly reindex job reported success on the previous night.

Human: Yes (The timeline states that the previous night's reindex failed but exited with status 0, reporting success.)

**J-20** The alias swap failed on the previous night because the new index was missing a required mapping.

Human: Yes (The timeline explicitly states that the alias swap failed because the new index was missing a required mapping.)

## G-08

**Question:** Webhook deliveries for all merchants are delayed by tens of minutes, and almost all delivery workers are busy with requests to one host. What was the cause and fix?

**CONTEXT**

> **[PM-027#summary] PM-027: One slow webhook endpoint blocked deliveries for all merchants | Summary**
>
> A large merchant's webhook endpoint started taking 25 seconds to respond. webhook-dispatcher uses a shared pool of 64 delivery workers, and the merchant's high event volume meant that almost every worker was soon waiting on that one endpoint. Webhook deliveries for all other merchants were delayed by up to 52 minutes.

> **[PM-027#timeline] PM-027: One slow webhook endpoint blocked deliveries for all merchants | Timeline**
>
> All times UTC.
> - 16:00 Merchant endpoint latency rises to about 25 s per request.
> - 16:12 Alert: webhook delivery queue age above 5 minutes.
> - 16:25 On-call sees 61 of 64 workers busy with requests to the same host.
> - 16:40 Delivery timeout reduced from 30 s to 5 s; worker occupancy drops slightly.
> - 16:55 Merchant's endpoint temporarily moved to a separate low-priority queue.
> - 17:20 Backlog drained; incident resolved.

> **[PM-027#impact] PM-027: One slow webhook endpoint blocked deliveries for all merchants | Impact**
>
> - Median webhook delivery delay rose from 1 s to 18 minutes; maximum 52 minutes.
> - Merchants relying on webhooks for order fulfilment shipped later than usual.
> - No webhooks were dropped.

> **[PM-027#action-items] PM-027: One slow webhook endpoint blocked deliveries for all merchants | Action Items**
>
> - [x] Per-destination concurrency limit of 4 (Integrations team).
> - [x] Fair scheduling across merchant queues (Integrations team).
> - [x] Delivery timeout lowered to 10 s (Integrations team).
> - [ ] Merchant-facing dashboard showing endpoint latency and failure rate (Integrations team).

**J-21** Moving the merchant's endpoint to a separate low-priority queue helped to reduce the load on the shared pool of delivery workers.

Human: No (The context states that the endpoint was moved to a separate low-priority queue, but does not explicitly say this reduced the load on the shared worker pool.)

## G-09

**Question:** A planned database failover finished in seconds, but applications still could not connect for over 20 minutes afterwards. What went wrong and how was it fixed?

**CONTEXT**

> **[PM-020#summary] PM-020: Connection storm after database failover exhausted PgBouncer | Summary**
>
> A planned failover of the orders database to its standby completed in 20 seconds, but all application pods reconnected at the same instant. PgBouncer reached `max_client_conn`, rejected new clients, and the applications retried immediately without backoff. The resulting connection storm kept the database unreachable for 23 minutes after the failover itself had succeeded.

> **[PM-020#impact] PM-020: Connection storm after database failover exhausted PgBouncer | Impact**
>
> - Checkout unavailable for 23 minutes.
> - About 11,000 failed checkout attempts.
> - The maintenance window announcement covered only 1 minute of expected downtime.

> **[PM-020#timeline] PM-020: Connection storm after database failover exhausted PgBouncer | Timeline**
>
> All times UTC.
> - 06:00 Planned failover starts; standby promoted at 06:00:20.
> - 06:01 PgBouncer reports `no more connections allowed (max_client_conn)`.
> - 06:04 CPU on PgBouncer hosts at 100% from TLS handshakes of reconnecting clients.
> - 06:12 On-call scales checkout-api down to 10 pods to reduce load; partial recovery.
> - 06:19 Retry backoff enabled through a config flag in all services.
> - 06:23 Connections stabilise; checkout-api scaled back up gradually. Incident resolved.

> **[PM-020#action-items] PM-020: Connection storm after database failover exhausted PgBouncer | Action Items**
>
> - [x] Exponential backoff with jitter in the shared database client (Platform team).
> - [x] Raise `max_client_conn` to 10,000 and add a second PgBouncer host (Database team).
> - [ ] Failover drills under production-like load in staging (Database team).
> - [ ] Alert on PgBouncer rejected-client rate (SRE team).

**J-22** The planned database failover completed in 20 seconds

Human: Yes (PM-020 explicitly states that the database failover completed in 20 seconds.)

**J-23** On-call scaled down the checkout-api to reduce load

Human: Yes (The timeline explicitly states that on-call scaled checkout-api down to 10 pods to reduce load.)

**J-24** Database team plans to add a second PgBouncer host

Human: No (The action items mark adding a second PgBouncer host as completed [x], not as planned future work.)

## G-10

**Question:** api-gateway logs show "x509: certificate has expired or is not yet valid" on calls to auth-service. Why did this happen last time and how did we recover?

**CONTEXT**

> **[PM-005#timeline] PM-005: Expired internal mTLS certificate between api-gateway and auth-service | Timeline**
>
> All times UTC.
> - 03:00 Certificate `auth-service-mtls` reaches its notAfter time.
> - 03:02 Alert: api-gateway upstream errors above 20%; logs show `x509: certificate has expired or is not yet valid`.
> - 03:15 Night on-call joins; suspects a recent gateway deploy and rolls it back with no effect.
> - 03:38 On-call inspects the certificate and confirms expiry.
> - 03:52 Manual renewal through cert-manager fails with an issuer rate-limit error.
> - 04:05 A certificate is issued manually from the internal CA and mounted as a secret.
> - 04:11 Error rate returns to baseline.

> **[PM-005#summary] PM-005: Expired internal mTLS certificate between api-gateway and auth-service | Summary**
>
> The internal mutual-TLS certificate that auth-service presents to api-gateway expired at 03:00 UTC. Every authenticated API call failed the token introspection step, so the public API and dashboard rejected logged-in users for 71 minutes. Automatic renewal had been failing silently for two weeks.

> **[PM-005#lessons-learned] PM-005: Expired internal mTLS certificate between api-gateway and auth-service | Lessons Learned**
>
> Automation that fails silently is worse than manual work, because nobody is watching. The first 36 minutes were spent on the wrong hypothesis; the error message named the cause, but we looked at the latest deploy first.

> **[PM-005#root-cause] PM-005: Expired internal mTLS certificate between api-gateway and auth-service | Root Cause**
>
> cert-manager attempts renewal 15 days before expiry. The internal CA issuer had been reconfigured with a stricter rate limit of 10 certificates per hour shared by all namespaces. A misbehaving staging job requested certificates in a loop and consumed the limit, so every renewal attempt for `auth-service-mtls` failed with a rate-limit error. cert-manager recorded the failure in the Certificate resource status, but nothing alerted on it.

**J-25** The internal mTLS certificate between api-gateway and auth-service expired at 03:00 UTC because cert-manager attempts renewal 15 days before expiry

Human: No (The certificate expired at 03:00 UTC, and cert-manager attempts renewal 15 days before expiry. However, renewal attempts failed because the CA issuer's rate limit was exhausted. The stated causal relationship is not supported.)

**J-26** The internal CA issuer had been reconfigured with a stricter rate limit of 10 certificates per hour shared by all namespaces

Human: Yes (The root cause explicitly states that the internal CA issuer was reconfigured with a limit of 10 certificates per hour, shared across all namespaces.)

## G-12

**Question:** The gateway is suddenly rejecting tokens with "kid not found". Have we seen this, and what is the right fix?

**CONTEXT**

> **[PM-016#timeline] PM-016: All access tokens rejected after signing key rotation without overlap | Timeline**
>
> All times UTC.
> - 02:00 Rotation job generates key `k-2025-11` and publishes a JWKS containing only that key.
> - 02:01 Alert: 401 rate above 50% at api-gateway.
> - 02:08 On-call identifies `kid not found` verification errors in api-gateway logs.
> - 02:15 api-gateway JWKS cache flushed manually; new tokens verify, old tokens still fail.
> - 02:20 Old key re-added to JWKS so both keys verify.
> - 02:31 Error rate at baseline. Incident resolved.

> **[PM-016#summary] PM-016: All access tokens rejected after signing key rotation without overlap | Summary**
>
> A scheduled rotation of the JWT signing key in auth-service removed the old public key from the JWKS endpoint at the same moment the new key started signing. api-gateway caches JWKS for 15 minutes, so it could not verify tokens signed with the new key, and tokens signed with the old key failed in services that had already refreshed. Every merchant was effectively logged out and API clients failed authentication.

> **[PM-005#lessons-learned] PM-005: Expired internal mTLS certificate between api-gateway and auth-service | Lessons Learned**
>
> Automation that fails silently is worse than manual work, because nobody is watching. The first 36 minutes were spent on the wrong hypothesis; the error message named the cause, but we looked at the latest deploy first.

> **[PM-016#action-items] PM-016: All access tokens rejected after signing key rotation without overlap | Action Items**
>
> - [x] Three-phase key rotation with enforced waits (Identity team).
> - [x] Staging gateways use the same JWKS cache TTL as production (Identity team).
> - [x] Alert on `kid not found` errors above 1% (SRE team).
> - [ ] Document key rotation in the security runbook with a rollback step (Security team).

**J-27** The root cause was the automation that failed silently

Human: No (PM-016 was caused by JWT key rotation without overlap between old and new keys. Silent automation failure belongs to PM-005, not PM-016.)

## G-13

**Question:** The node kernel log says "nf_conntrack: table full, dropping packet" and services randomly fail DNS lookups. What was the cause and fix?

**CONTEXT**

> **[PM-009#timeline] PM-009: Intermittent DNS resolution failures inside the Kubernetes cluster | Timeline**
>
> All times UTC.
> - 11:00 Weekly partner sync job starts; outbound calls to external domains rise 4x.
> - 11:20 Alert: webhook-dispatcher delivery failures above 2%.
> - 12:05 On-call finds `lookup ... no such host` errors on several services.
> - 13:10 Node kernel logs show `nf_conntrack: table full, dropping packet`.
> - 13:40 `nf_conntrack_max` raised from 131072 to 524288 on all nodes; failures drop to near zero.
> - 14:30 Monitoring confirms stability; incident resolved.

> **[PM-009#root-cause] PM-009: Intermittent DNS resolution failures inside the Kubernetes cluster | Root Cause**
>
> Pods use the Kubernetes default `ndots:5`, so a name such as `api.partner.example` is first tried with every cluster search domain appended. Each external lookup became up to 5 queries for both A and AAAA records, about 10 UDP queries per name. CoreDNS traffic tripled during the partner sync job. UDP DNS flows each occupy a conntrack entry, and the default `nf_conntrack_max` on the node image was too small. When the table filled, the kernel dropped new packets, including DNS queries, which appeared as random timeouts.

> **[PM-009#action-items] PM-009: Intermittent DNS resolution failures inside the Kubernetes cluster | Action Items**
>
> - [x] Raise `nf_conntrack_max` in the node image and alert at 80% usage (Platform team).
> - [x] Set `ndots:2` for services with heavy external traffic (Platform team).
> - [x] Deploy NodeLocal DNSCache (Platform team).
> - [ ] Dashboard for CoreDNS query rate split by NXDOMAIN and success (SRE team).

> **[PM-009#resolution] PM-009: Intermittent DNS resolution failures inside the Kubernetes cluster | Resolution**
>
> `nf_conntrack_max` was raised on all nodes. Deployments that call external domains now set `ndots:2` in `dnsConfig`, and external hostnames are written with a trailing dot where supported. NodeLocal DNSCache was deployed to cache responses on each node.

**J-28** The fix was to raise nf_conntrack_max on all nodes

Human: Yes (The resolution explicitly states that nf_conntrack_max was raised on all nodes.)

**J-29** The ndots setting was adjusted to 2 for services with heavy external traffic

Human: Yes (The root cause, action items, and resolution explicitly mention setting ndots to 2 for services with heavy external traffic.)

## G-14

**Question:** PostgreSQL writes fail with "No space left on device" and the pg_wal directory is huge. What caused this before and what did we do?

**CONTEXT**

> **[PM-002#timeline] PM-002: Orders database primary ran out of disk due to WAL retention | Timeline**
>
> All times UTC.
> - 09:10 Alert: orders-db disk usage above 90%.
> - 09:16 Disk reaches 100%; PostgreSQL enters read-only behaviour, writes fail with "No space left on device".
> - 09:19 SEV1 declared; checkout-api error rate at 100%.
> - 09:31 Database on-call finds 1.6 TB in `pg_wal` and an inactive replication slot named `cdc_analytics_v1`.
> - 09:44 Slot dropped with `pg_drop_replication_slot`; PostgreSQL removes old WAL segments at the next checkpoint.
> - 09:58 Writes succeed again; checkout error rate returns to baseline.

> **[PM-002#summary] PM-002: Orders database primary ran out of disk due to WAL retention | Summary**
>
> The PostgreSQL primary for the orders database filled its data volume and stopped accepting writes. All checkouts failed for 42 minutes. The disk was consumed by write-ahead log (WAL) files retained for an abandoned logical replication slot.

> **[PM-002#resolution] PM-002: Orders database primary ran out of disk due to WAL retention | Resolution**
>
> The orphaned slot was dropped, freeing 1.6 TB after the next checkpoint. `max_slot_wal_keep_size` was set to 200 GB so a stalled slot is invalidated instead of filling the disk.

> **[PM-002#action-items] PM-002: Orders database primary ran out of disk due to WAL retention | Action Items**
>
> - [x] Set `max_slot_wal_keep_size = 200GB` on all PostgreSQL primaries (Database team).
> - [x] Alert on replication slot lag above 50 GB and on inactive slots older than 24 hours (Database team).
> - [ ] Add disk growth-rate alerting (predicted full within 4 hours), not only a static 90% threshold (SRE team).
> - [ ] Decommission checklist for CDC consumers must include dropping their slots (Analytics team).

**J-30** The issue was further mitigated by adding disk growth-rate alerting to predict when the disk would be full

Human: No (Disk growth-rate alerting is marked as incomplete [ ] in the action items, so it cannot be described as already added.)

## G-19

**Question:** What follow-up work from the duplicate card charges incident has not been done yet?

**CONTEXT**

> **[PM-006#impact] PM-006: Duplicate card charges caused by retries without idempotency keys | Impact**
>
> - 2,310 shoppers charged more than once; 186 charged three times.
> - Total duplicate amount: about 412,000 USD, fully refunded within 3 business days.
> - Elevated chargeback risk and press inquiries from two merchants.

> **[PM-006#timeline] PM-006: Duplicate card charges caused by retries without idempotency keys | Timeline**
>
> All times UTC.
> - 10:00 Deploy lowers payments-gateway client timeout to 5 s to reduce tail latency.
> - 11:20 Card processor latency rises (p95 7 s) due to an issue on their side.
> - 11:48 Shopper complaints of double charges reach merchant support channels.
> - 12:30 Payments on-call confirms multiple processor charge IDs per order ID.
> - 12:41 Timeout change reverted; retries disabled for charge requests.
> - 12:48 No new duplicates observed. Refund job started at 13:10.

> **[PM-006#action-items] PM-006: Duplicate card charges caused by retries without idempotency keys | Action Items**
>
> - [x] Send `Idempotency-Key` on every charge and refund request (Payments team).
> - [x] Separate retry policies for idempotent and non-idempotent calls; non-idempotent calls retry only with a key (Payments team).
> - [x] Alert when more than one successful charge exists for an order ID (Payments team).
> - [ ] Contract test against the processor sandbox for retry behaviour (Payments team).

> **[PM-006#resolution] PM-006: Duplicate card charges caused by retries without idempotency keys | Resolution**
>
> The timeout change was reverted and retries for charge requests were disabled. payments-gateway now sends an idempotency key derived from the order ID and attempt group, and the processor deduplicates retries within 24 hours. A refund job reversed every duplicate charge.

**J-31** The contract test against the processor sandbox for retry behaviour has not been done yet

Human: Yes (The contract test against the processor sandbox for retry behaviour is marked as incomplete [ ].)

## G-20

**Question:** We plan to add a CHECK constraint to a large table. What went wrong when we did something similar, and how should we do it safely?

**CONTEXT**

> **[PM-014#summary] PM-014: Schema migration locked the orders table during peak hours | Summary**
>
> A schema migration added a column with a default value and a NOT NULL constraint to the `orders` table. On our PostgreSQL version the constraint validation required a full table scan while holding an ACCESS EXCLUSIVE lock. All reads and writes to `orders` queued behind the lock, and checkout failed until the migration was cancelled.

> **[PM-014#root-cause] PM-014: Schema migration locked the orders table during peak hours | Root Cause**
>
> The migration combined `ADD COLUMN ... DEFAULT 'web' NOT NULL` with a `CHECK` constraint on the new column. Adding the column with a constant default is fast, but adding the CHECK constraint without `NOT VALID` validates every row while holding the ACCESS EXCLUSIVE lock taken by `ALTER TABLE`. The migration had no `lock_timeout`, so it waited for and then held the lock indefinitely. Our migration linter checked for some unsafe operations but not for constraints added without `NOT VALID`. The pipeline ran migrations at deploy time regardless of traffic.

> **[PM-014#resolution] PM-014: Schema migration locked the orders table during peak hours | Resolution**
>
> The migration was cancelled. It was rewritten in three steps: add the column, add the constraint as `NOT VALID`, then run `VALIDATE CONSTRAINT`, which takes a weaker lock. All migrations now set `lock_timeout = '3s'` and `statement_timeout`, and migrations on tables larger than 10 million rows require a scheduled window.

> **[PM-014#lessons-learned] PM-014: Schema migration locked the orders table during peak hours | Lessons Learned**
>
> A migration that is safe on a small table can take the whole product down on a large one. A short lock timeout turns a full outage into a failed deploy.

**J-32** This approach allows for faster validation and reduces the risk of a full outage

Human: No (The context says this approach uses a weaker lock during validation, but does not explicitly state that it makes validation faster. The claim goes beyond what is supported.)

## G-21

**Question:** We want to raise the DNS TTL on the API hostname to save on query costs. Has a TTL change caused problems before?

**CONTEXT**

> **[PM-026#resolution] PM-026: Regional failover delayed by a long DNS TTL | Resolution**
>
> The record TTL was lowered to 60 seconds and documented as a failover requirement. The long-term change moves the API hostname behind a global anycast load balancer, so regional failover no longer depends on DNS changes reaching clients.

> **[PM-026#impact] PM-026: Regional failover delayed by a long DNS TTL | Impact**
>
> - API requests to eu-west failed for 74 minutes; the failover itself was done 12 minutes after the start.
> - About 40% of European API traffic kept failing for most of the hour after the DNS change.
> - Some mobile clients cached the old address even longer, until the app was restarted.

> **[PM-026#root-cause] PM-026: Regional failover delayed by a long DNS TTL | Root Cause**
>
> The record's TTL had been raised from 60 to 3,600 seconds a year earlier to reduce DNS query costs, and the failover runbook was not updated. The runbook assumed a 60-second TTL and promised a 5-minute failover. Several large enterprise customers also run resolvers that enforce a minimum TTL, so even a low TTL would not fully protect them.

> **[PM-026#summary] PM-026: Regional failover delayed by a long DNS TTL | Summary**
>
> The eu-west region lost network connectivity to its database tier because of a cloud provider networking issue. The failover runbook switches the public API hostname to the eu-central region by updating a DNS record, but the record had a TTL of 3,600 seconds. Many clients and resolvers kept sending traffic to the failed region for up to an hour after the switch.

**J-33** A TTL change has caused problems before

Human: Yes (PM-026 explicitly documents that increasing DNS TTL from 60 to 3,600 seconds caused problems during regional failover.)

## G-22

**Question:** Before we lower an HTTP client timeout to cut tail latency, which past incidents should we know about?

**CONTEXT**

> **[PM-027#impact] PM-027: One slow webhook endpoint blocked deliveries for all merchants | Impact**
>
> - Median webhook delivery delay rose from 1 s to 18 minutes; maximum 52 minutes.
> - Merchants relying on webhooks for order fulfilment shipped later than usual.
> - No webhooks were dropped.

> **[PM-027#timeline] PM-027: One slow webhook endpoint blocked deliveries for all merchants | Timeline**
>
> All times UTC.
> - 16:00 Merchant endpoint latency rises to about 25 s per request.
> - 16:12 Alert: webhook delivery queue age above 5 minutes.
> - 16:25 On-call sees 61 of 64 workers busy with requests to the same host.
> - 16:40 Delivery timeout reduced from 30 s to 5 s; worker occupancy drops slightly.
> - 16:55 Merchant's endpoint temporarily moved to a separate low-priority queue.
> - 17:20 Backlog drained; incident resolved.

> **[PM-027#action-items] PM-027: One slow webhook endpoint blocked deliveries for all merchants | Action Items**
>
> - [x] Per-destination concurrency limit of 4 (Integrations team).
> - [x] Fair scheduling across merchant queues (Integrations team).
> - [x] Delivery timeout lowered to 10 s (Integrations team).
> - [ ] Merchant-facing dashboard showing endpoint latency and failure rate (Integrations team).

> **[PM-011#impact] PM-011: Public API rate limit set to 10 requests per second by a unit mistake | Impact**
>
> - 61% of public API traffic rejected with HTTP 429 for 33 minutes.
> - Large merchants with custom limits (up to 2,000 requests per second) were cut to 10.
> - Order imports from two marketplace partners were delayed by about an hour.

**J-34** Before lowering an HTTP client timeout to cut tail latency, we should know about PM-011

Human: No (PM-011 concerns an API rate-limit configuration error, not an HTTP client timeout incident. The context does not establish its relevance to this decision.)

**J-35** This incident highlights the importance of monitoring API traffic and rate limits

Human: No (PM-011 describes HTTP 429 errors and a rate-limit configuration problem, but does not explicitly state this monitoring lesson.)

**J-36** We should also consider PM-027

Human: Yes (PM-027 documents reducing the delivery timeout from 30 seconds to 5 seconds and the resulting change in worker occupancy, making it relevant to the question.)

**J-37** These incidents demonstrate the need to carefully evaluate the impact of changes to HTTP client timeouts

Human: No (The context provides details of an HTTP timeout change, but does not explicitly state the broader lesson that such changes must be carefully evaluated.)

## G-23

**Question:** What incidents has the orders database had?

**CONTEXT**

> **[PM-002#impact] PM-002: Orders database primary ran out of disk due to WAL retention | Impact**
>
> - 100% of checkout attempts failed with HTTP 503 for 42 minutes.
> - Approximately 9,400 failed checkout attempts; merchants were notified via the status page.
> - ledger-service writes queued and were replayed after recovery; no data was lost.

> **[PM-014#impact] PM-014: Schema migration locked the orders table during peak hours | Impact**
>
> - Checkout failed for 26 minutes during the European afternoon peak.
> - About 7,800 failed checkout attempts.
> - Merchant dashboards timed out when loading order lists.

> **[PM-025#impact] PM-025: Reporting ETL overloaded the read replica and caused replication lag | Impact**
>
> - Merchants saw stale order lists and revenue numbers for about 2 hours; lag peaked at 47 minutes.
> - 230 support tickets about "missing orders"; no orders were actually lost.
> - Fulfilment partners polling the API (also served from the replica) shipped some orders late.

> **[PM-014#lessons-learned] PM-014: Schema migration locked the orders table during peak hours | Lessons Learned**
>
> A migration that is safe on a small table can take the whole product down on a large one. A short lock timeout turns a full outage into a failed deploy.

**J-38** The incident PM-014 caused checkout failures for 26 minutes

Human: Yes (PM-014's impact section explicitly states that checkout failed for 26 minutes.)

**J-39** The incident PM-025 caused replication lag

Human: Yes (Both the title and impact section of PM-025 explicitly identify replication lag.)

**J-40** The incident PM-025 led to stale order lists and revenue numbers

Human: Yes (PM-025's impact section explicitly states that merchants saw stale order lists and revenue numbers for about two hours.)


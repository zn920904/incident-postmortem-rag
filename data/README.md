# Data

`postmortems/` is the incident knowledge base that the RAG service answers from: 30
post-mortems written by the engineering organisation of **Quillmarsh**, a fictional
company that runs a multi-service backend (APIs, PostgreSQL, Redis, Kafka, Kubernetes,
a CDN and third-party integrations).

The incidents cover problems backend engineers meet on call: database disk, locks and
failover; cache capacity and eviction; consumer lag and data retention in Kafka; pod
memory and CPU limits; DNS and TLS certificates; retries, timeouts and idempotency;
rate limits, feature flags and configuration pushes; schedulers, deploys and node
upgrades.

Everything is synthetic. Every company, service, customer, number and domain in these
files is invented for this project; no real company or customer data is used. Domains
use the reserved `.example` top-level domain.

## Format

Each file is Markdown with YAML front matter:

| Field | Meaning |
|---|---|
| `id` | `PM-NNN`, equal to the file name |
| `title` | One-line description |
| `date` | Incident date (ISO 8601) |
| `severity` | `SEV1` (major outage), `SEV2` (partial impact), `SEV3` (minor impact) |
| `services` | Affected services, kebab-case |
| `duration_minutes` | Minutes from the first to the last timeline entry |
| `detected_by` | `alert` or `customer report` |

The body has exactly these sections, in order: Summary, Impact, Timeline, Root Cause,
Resolution, Action Items, Lessons Learned. Timeline entries start with `- HH:MM` in UTC;
a `(day N)` marker after the time applies to that entry and later ones.

Sections are the unit of evaluation labels: an answer location is written as a section
ID such as `PM-014#root-cause`, which does not change when chunking parameters change.

`python -m pmrag.corpus` (or `make corpus`) validates every file against this schema.

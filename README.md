# Incident Post-Mortem RAG & Evaluation Harness

> Work in progress. Sections below are filled in as each part lands.

## Problem

Teams that run production systems write a post-mortem after every incident. After a
few dozen of them, the knowledge is there but nobody can find it when it matters:

- **On-call debugging.** An engineer paged at night describes a symptom ("pods keep
  getting OOMKilled but there are no Java errors", "`x509: certificate has expired`
  from the gateway") and needs the root cause and fix of similar past incidents, fast.
- **Writing and reviewing post-mortems.** Is this the second time the same failure
  pattern has hit us? Which action items from earlier incidents are still open?
- **Checking a risky change.** Before lowering a DNS TTL, adding a constraint to a large
  table or changing Kafka consumer settings: has a change like this caused an incident?
- **Onboarding.** What incidents has the orders database had, and why?

This project answers those questions with retrieval-augmented generation over a corpus
of post-mortems, and every answer cites the incident and section it came from so the
engineer can verify it.

An answer that looks right is not enough, so the core of the project is the evaluation
harness: a golden question set committed before any retrieval code, retrieval metrics
implemented from scratch, LLM-as-judge faithfulness scoring with a calibrated judge,
and regression gates in CI so retrieval quality cannot silently get worse.

All data is synthetic; see [data/README.md](data/README.md).

## Architecture

## Quickstart

## Evaluation results

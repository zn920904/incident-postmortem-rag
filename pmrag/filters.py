"""Metadata filters: restrict retrieval to incidents of given services and/or severities.

An on-call engineer usually knows which service paged them before they know the cause.
A filter turns that knowledge into a smaller search space: retrieval only considers chunks
of incidents that match.

Semantics: within a field the values are alternatives (services A or B), across fields
they must all hold (service A and SEV1). An incident matches a service when the service is
one of the services listed in its front matter, by exact name: "orders-db" does not match
"orders-db-replica" (the filter evaluation shows what that costs on a history question).

Filters resolve to a set of incident ids in Python, over the 30 loaded post-mortems, and
the retrievers restrict themselves to those ids. Chroma stores an incident's services as
one comma-joined string and cannot test membership in it, so the vector store only ever
sees `doc_id IN (...)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

SEVERITIES = ("SEV1", "SEV2", "SEV3")


@dataclass(frozen=True)
class Filters:
    services: tuple[str, ...] = ()
    severities: tuple[str, ...] = ()

    @classmethod
    def of(cls, services: Iterable[str] | None = None, severities: Iterable[str] | None = None) -> "Filters":
        return cls(tuple(dict.fromkeys(services or ())), tuple(dict.fromkeys(severities or ())))

    @property
    def empty(self) -> bool:
        return not self.services and not self.severities

    def as_dict(self) -> dict:
        return {"services": list(self.services), "severity": list(self.severities)}


def catalog(docs: Mapping[str, object]) -> dict:
    """The values a filter may use, with how many incidents carry each."""
    services: dict[str, int] = {}
    severities: dict[str, int] = {}
    for d in docs.values():
        for s in d.services:
            services[s] = services.get(s, 0) + 1
        severities[d.severity] = severities.get(d.severity, 0) + 1
    return {"services": dict(sorted(services.items())), "severity": dict(sorted(severities.items()))}


def validate(filters: Filters, docs: Mapping[str, object]) -> list[str]:
    """Problems with the filter values themselves (unknown names), not with what they match."""
    known = catalog(docs)
    problems = [f"unknown service {s!r}" for s in filters.services if s not in known["services"]]
    problems += [f"unknown severity {s!r} (use one of {', '.join(SEVERITIES)})"
                 for s in filters.severities if s not in SEVERITIES]
    return problems


def matching_doc_ids(docs: Mapping[str, object], filters: Filters) -> frozenset[str] | None:
    """Incident ids that satisfy the filters; None when there are no filters (search everything)."""
    if filters.empty:
        return None
    return frozenset(
        doc_id for doc_id, d in docs.items()
        if (not filters.services or any(s in d.services for s in filters.services))
        and (not filters.severities or d.severity in filters.severities)
    )

# ADR 0001: single-tenant modular monolith

Status: accepted (phase 0)

## Context

The prompt requires a single-tenant application: one instance serves one organisation, with
no tenant registration, switching or per-tenant isolation. It also asks for a modular
monolith with clean interfaces between modules.

## Decision

One deployable process, one SQLite database, one Qdrant collection. Modules are Python
packages with constructor injection; cross-module calls go through small protocols. No
tenant identifier exists in the schema, in requests, or in configuration.

## Consequences

* The schema has no `tenant_id`, and nothing in the code resolves a tenant. Adding
  multi-tenancy later would be a re-architecture, which is the intended cost.
* Security does not rely on tenancy: the API is closed with an API key when configured,
  uploads are validated before they touch disk, SQL is parameterised.
* Testing is cheap: every module can be constructed with fakes, no HTTP or database server
  required.

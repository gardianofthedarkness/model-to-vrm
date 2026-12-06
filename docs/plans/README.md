# Plan status as data

Every milestone, test, data step and release of the MARROW interior model (head and body), from all plans to date,
as JSON for a dashboard. One item per milestone; fields in `schema.json`.

| File | Contents |
|---|---|
| index.json | counts by status and track, current focus, pending user decisions, active and archived docs |
| open.json | not achieved yet: `horizon` "now" (current body chain) or "later" (agreed future work) |
| done.json | achieved, with key results and costs |
| closed.json | dropped or superseded, kept for history |
| parked.json | head-stage ideas never carried into the body plan |

Active plan docs: `docs/plan-generator-scaling.md`, `docs/plan-unify-head-body.md`, and `docs/model-registry.md`.
When an item changes, edit its entry here (move it between files when its status changes) and update index.json.

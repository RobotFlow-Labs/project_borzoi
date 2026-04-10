# PRD-05: API & Docker Serving

> Module: BORZOI | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective

Package BORZOI behind a stable API surface and container entrypoint suitable for stack composition and demo serving.

## Context (from paper)

The paper is detector/tracker-focused, so this PRD is an ANIMA adaptation layer rather than a direct paper component.

## Acceptance Criteria

- [ ] FastAPI service exposes `/health`, `/ready`, `/predict`
- [ ] Docker image builds from project root
- [ ] environment variables support backend selection and asset paths
- [ ] health checks reflect asset availability and model boot state

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_borzoi/api.py` | FastAPI service | ANIMA adaptation | ~120 |
| `docker/Dockerfile` | container image | ANIMA adaptation | ~30 |
| `docker/docker-compose.yml` | local compose profile | ANIMA adaptation | ~30 |

## Dependencies

- `fastapi`
- `uvicorn`

## Test Plan

`curl localhost:8000/health`

## References

- ANIMA deployment conventions

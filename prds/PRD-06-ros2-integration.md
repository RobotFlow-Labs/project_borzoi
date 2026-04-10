# PRD-06: ROS2 Integration

> Module: BORZOI | Priority: P1
> Depends on: PRD-05
> Status: ⬜ Not started

## Objective

Expose BORZOI as a ROS2-compatible tri-modal tracking node for ANIMA stack composition.

## Context (from paper)

ROS2 is not part of the paper. This PRD maps the MM-UAV logic to our robotics runtime.

## Acceptance Criteria

- [ ] ROS2 node wrapper exists
- [ ] RGB / IR / Event topics are defined
- [ ] detection + track outputs are published in a stable schema
- [ ] launch file exists for simulator wiring

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_borzoi/ros2_node.py` | node wrapper | ANIMA adaptation | ~140 |
| `launch/borzoi.launch.py` | launch description | — | ~30 |
| `anima_module.yaml` | module manifest | — | ~40 |

## Data Requirements

camera bridge topics, event stream transport, output schema

## Test Plan

Run node in loopback mode against recorded sample frames.

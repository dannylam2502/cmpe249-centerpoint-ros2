# logging_schema templates

DRAFT for Horse review. These files are schema-shaped stubs.

- `profiler_run.schema.json` — JSON Schema for the bundled run document.
- `example_run.json` — one run object with `frames: []`, `resource_samples: []`, and measurable fields set to `null`.
- `example_run.jsonl` — a single `record_type: "run"` line; no frame or resource lines.
- `example_frames.jsonl` / `example_resources.jsonl` — empty (zero records).
- `frame_record.template.json` / `resource_record.template.json` — field shapes with all timings/resources `null`, flagged `_template` and `_label: "PLACEHOLDER: no real data"`.
- CSV files — **header row only**, no data rows.

Do not add invented timings or utilizations to these templates.

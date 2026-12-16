# AI-to-Backend Observation Contract

> **Incremental selected-target extension:** A producer may send `observation_id`,
> `run_id`, `stream_session_id`, and `source_time_s` together to the existing
> endpoint. Optional fields are `segment_id`, `capture_time_utc`,
> `ingest_time_utc`, `time_quality`, `crop_quality`, and
> `crop_bbox_visibility`. Run-scoped observations enter the new selected-target
> path; local distractors receive no global ID. Partial run metadata is rejected.
> Selection currently requires a cached observation with a finite, nonzero 512-D
> appearance embedding and crop quality of at least 0.7. Candidate scores are
> experimental similarities, never probabilities or automatic confirmations.
> Existing payloads without run metadata retain legacy behavior. The current
> AI producer and dashboard are not yet migrated to the new path; see
> `docs/TRACKX_IMPLEMENTATION_STATUS.md`.

## Transport

For the POC, send one observation per HTTP request:

```text
POST /api/observations
Content-Type: application/json
```

`/ws/events` is a backend-to-client notification stream. It broadcasts accepted
observations and other backend events; it is not an observation-ingestion
endpoint.

## Observation payload

Send one observation for each tracked person in each processed frame. Keep
`local_track_id` stable for the duration of a local track; it is scoped to its
camera and is not a cross-camera identity.

```json
{
  "event_type": "observation",
  "camera_id": "CAM_01",
  "timestamp_utc": "2026-12-01T05:30:00.000Z",
  "local_track_id": 7,
  "bbox_xyxy": [125.5, 40.0, 260.0, 410.5],
  "detector_confidence": 0.94,
  "frame_id": 123,
  "appearance_embedding": [0.12, -0.08, 0.31]
}
```

| Field | Contract |
| --- | --- |
| `event_type` | `"observation"` |
| `camera_id` | Exact `camera_id` configured in `config/cameras.json` (currently `CAM_01` through `CAM_04`). |
| `timestamp_utc` | Observation time as an ISO 8601 UTC timestamp. |
| `local_track_id` | Integer local tracker ID, stable within the camera and local track. |
| `bbox_xyxy` | Four pixel coordinates `[x1, y1, x2, y2]` relative to the source frame, with the origin at its top-left. |
| `detector_confidence` | Number in the inclusive range `[0, 1]`. |
| `frame_id` | Integer frame sequence number, increasing per camera. |
| `appearance_embedding` | Optional numeric vector. If sent, keep its dimensions and encoding consistent across observations. |

`timestamp_utc` and `event_type` have backend defaults, but producers should
send them explicitly. No other fields are required.

## Response and validation

A successful request returns HTTP `200` with the received camera ID, local
track ID, and event type. Unknown camera IDs return `404`; invalid payloads
return `422`.

The backend validates the bounding box has exactly four coordinates and
confidence is between zero and one. Accepted observations are kept in the
recent event buffer and broadcast to connected `/ws/events` clients. Active
track aggregation and cross-camera global matching are not implemented yet.

# HTTP interface

Everything the pages do goes through this interface. A machine needs only the first call.

## Send a picture

```bash
curl -H "X-API-Key: $KEY" --data-binary @part.png http://127.0.0.1:8280/api/inspections
```

The body is one PNG or JPEG, 512 x 512 pixels, 8 bits per channel, at most 8 MB. The answer:

```json
{
  "id": 1,
  "verdict": "fail",
  "headline": "Scratch of 9.4 mm, over the 6 mm limit.",
  "findings": [
    {
      "kind": "scratch", "by": "model", "outcome": "reject",
      "reason": "Scratch of 9.4 mm, over the 6 mm limit.",
      "score": 0.999, "size": 9.43, "unit": "mm", "limit": 6.0, "box": [132, 114, 166, 144]
    }
  ],
  "model": "v1", "care": 0.0, "certainty": 1.0, "tightened": false,
  "milliseconds": {"locate": 29.8, "known_defects": 7.1, "anomaly": 30.7, "total": 67.8},
  "received_at": "2026-12-25T14:05:22.987+00:00", "received_by": "line-1", "review": null, "duplicate": false
}
```

* `verdict` is `pass`, `fail` or `review`. Treat anything that is not `pass` as "do not ship".
* `by` says what found it: `model`, `measurement` or `anomaly check`.
* `outcome` is `reject`, `review` or `allowed`. Allowed marks are reported too.
* `box` is in pixels of the straightened plate, which `GET /api/inspections/{id}/picture` returns (448 x 336).
* The same picture sent again returns the first record with `"duplicate": true` and is not counted twice.

| Code | Meaning |
|---|---|
| 401 | No key, or an unknown one |
| 403 | The key or the person may not do this |
| 413 | Larger than 8 MB |
| 422 | Not a readable PNG or JPEG of the right size. `detail` says what is wrong |

## Everything else

These calls need a signed-in person: `POST /api/session` with `{"name", "password"}` sets a cookie. Calls that change
something also need the header `X-Station: 1`.

| Call | Who | What |
|---|---|---|
| `GET /api/line` | everyone | Newest parts, this shift, drift state |
| `GET /api/inspections/{id}` | everyone | One record with every review it had |
| `GET /api/inspections/{id}/picture?view=plate\|frame` | everyone | The straightened plate, or the picture as taken |
| `GET /api/reviews/waiting` | reviewer, supervisor | Parts waiting for a person |
| `POST /api/inspections/{id}/review` | reviewer, supervisor | `{"good", "kind", "box", "note", "replaces"}`. `replaces` is the id of the review being changed. 409 if someone was faster |
| `GET /api/operating-point`, `/preview?care=&certainty=` | everyone | Limits in use, and what others would have done on parts of known condition |
| `PUT /api/operating-point` | supervisor | `{"care", "certainty"}` |
| `GET /api/models`, `/{name}/comparison` | everyone | Versions, training runs, comparison with the one in use |
| `POST /api/models` | supervisor | Train a new version from the reviews |
| `POST /api/models/{name}/use` | supervisor | Put a version in use. 409 if the comparison says it is worse |
| `GET /api/report`, `/api/report.csv` | everyone | `?day=2026-12-26&shift=early` |
| `GET /api/log` | reviewer, supervisor | Who changed what, and whether the chain is unbroken |

"Everyone" means every signed-in person. An API key may only send pictures.

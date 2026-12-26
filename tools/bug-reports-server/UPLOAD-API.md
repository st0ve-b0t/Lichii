# Lichii report upload API, version 1

What the Lichii app and this server agree on. The server implements all of it.

## In short

- The app makes a random key for each report, creates the report, sends the ZIP in 8 MiB parts, then completes it.
- Limit at launch: **256 MiB per ZIP**. The app reads the limit from the server, so it can change without an app release. Never hard-code it. The protocol allows up to 1 GiB (128 parts).
- Aim for 100 MiB or less where the extra data adds little: 100 MiB takes about 85 s at 10 Mbit/s upload, and 256 MiB about 215 s.
- Every call is safe to repeat. After any failure, ask which parts arrived and send the rest.
- The ZIP stays on the player's disk until the server confirms the whole file.

Why these numbers: Cloudflare Free and Pro refuse a request body over 100 MB, so parts are far below that and a lost part costs little. mini-pc-1 has about 52 GiB free. A 20 GiB store holds about 80 reports of 256 MiB.

## Basics

- **Base URL:** one build-time value, `https://lichii-bugs.zortos.me`. Empty means uploading is off and Ctrl+F12 saves to disk as today. Release builds accept `https` only. Plain `http` is for tests against 127.0.0.1.
- **TLS:** normal certificate checks. Do not follow redirects.
- **Headers on every call:** `User-Agent: Lichii/<build tag>` and `Accept: application/json`.
- **Unknown response fields:** ignore them.
- **Times:** UTC, RFC 3339. **Sizes:** bytes. **Hashes:** SHA-256, lower-case hex.

### Report key

There is no secret in the app. For each report the app makes 32 random bytes from the system's secure generator, encodes them as base64url without padding (43 characters), and sends `Authorization: Bearer <key>` on every call for that report.

- The server stores only the SHA-256 of the key.
- The key allows upload, status, "Still happens" and deletion for that one report. Nothing else.
- Store it in the local queue with the report ID. Never put it in the ZIP, the log or the UI.
- Make a new key for every report. Never reuse one, or it becomes an install ID.

### Report ID

The server makes it: `LR-XXXX-XXXX`, using `0123456789ABCDEFGHJKMNPQRSTVWXYZ` (no I, L, O or U). It is safe to show and to post on Discord. It gives no access without the key.

## Endpoints

### 1. `GET /v1/status` (no key)

Call it before packing the ZIP. Wait at most 5 s. If it fails, pack for 256 MiB and carry on.

```json
{ "accepting": true, "max_bytes": 268435456, "part_bytes": 8388608, "message": "" }
```

`accepting: false` means keep the ZIP queued and try again later. `message` is optional plain text for the player, at most 200 characters. Show it as text, never as HTML.

### 2. `POST /v1/reports`: create

JSON, at most 64 KiB. Send it when the ZIP is finished, because it needs the final size and hash.

```json
{
  "schema": 1,
  "kind": "manual",
  "created_at": "2026-12-23T15:04:05Z",
  "description": "Sky turns white after the first cutscene",
  "build": { "tag": "build-731", "commit": "0d1788a...", "channel": "stable" },
  "platform": { "os": "windows", "os_version": "Windows 11 26H2", "arch": "x86_64" },
  "game": { "program_id": "0400486024DEC000", "version": "1.0.1", "title": "...", "switch2": true },
  "gpu": { "name": "...", "driver": "...", "api": "1.4.303" },
  "state": "running",
  "file": { "format": "lichii-bug-bundle", "format_version": 1, "bytes": 104857600, "sha256": "..." }
}
```

| Field | Rule |
|---|---|
| `schema`, `kind`, `created_at`, `build`, `platform.os`, `platform.arch`, `file` | Required |
| `kind` | `manual` |
| `description` | Optional, at most 4,000 characters |
| `build.channel` | `stable`, `nightly` or `dev`. `dev` is any build that isn't published, also one with a `build-771` tag. The server stores its `nightly-` tag as `dev-` |
| `platform.os` | `windows`, `linux`, `macos` or `android` |
| `game` | `null` when no game is loaded. `program_id` is 16 upper-case hex digits |
| `gpu` | `null` when unknown |
| `state` | Optional: `menu`, `loading`, `running`, `paused` or `stuck` |
| Other strings | At most 200 characters |

No file name, path or user name. Unknown fields are ignored.

**201** (new) or **200** (same key and same `file` as before, so a repeated create is safe):

```json
{
  "id": "LR-7K3M-9QXA",
  "state": "uploading",
  "part_bytes": 8388608,
  "part_count": 13,
  "received_parts": [],
  "upload_expires_at": "2026-12-30T15:04:06Z"
}
```

Use `part_bytes` from this answer, not from `/v1/status`. If a repeated create returns `received`, the upload is already done.

### 2b. `POST /v1/auto-reports`: an automatic report

One request, at most 16 KiB, without a ZIP. The key works as in `POST /v1/reports`.

```json
{
  "schema": 1,
  "kind": "crash",
  "day": "2026-12-24",
  "build": { "tag": "nightly-0123456789", "commit": "0123456789abcdef0123456789abcdef01234567", "channel": "nightly", "id": "ad2b305fb4d2bac5fb34002797a6f92ed1fb65d7" },
  "platform": { "os": "windows", "os_version": "Windows 11 26200", "arch": "x86_64" },
  "game": { "program_id": "0400C3F00006E000", "version": "1.4.0" },
  "state": "running",
  "hardware": { "cpu": "AMD Ryzen 5 5600", "memory_gib": 16, "gpu": "NVIDIA GeForce RTX 3060", "gpu_driver": "621.47.0.0", "gpu_api": "1.4.312" },
  "failure": { "code": "0xc0000005", "where": "", "thread": "GPU", "frames": [{ "module": "lichii.exe", "offset": "0x1c4e7a2" }] },
  "settings": { "use_vsync": 2, "mesh_shaders": false },
  "memory": { "pc_limit_mib": 46080, "pc_left_mib": 430, "pc_lichii_mib": 26973, "graphics_used_mib": 7801, "graphics_available_mib": 8064, "refused_graphics_kib": 65536 }
}
```

- `kind` is `crash`, `device_lost`, `out_of_memory` or `launch_failed`. `state` is `menu`, `loading` or `running`. `game` can be null.
- `failure.code` of a `device_lost` is empty, or `queries_missing` when query results never came and no driver call returned the loss.
- A frame's module is `guest` for the game's own code. There are at most 64 frames.
- `build.id` is the program's build ID. It can be empty.
- `memory` is optional, and so is each number in it. A value the app doesn't know is left out, never 0. All are whole numbers.

  | Number | Meaning |
  |---|---|
  | `pc_limit_mib`, `pc_left_mib` | PC memory in all and what was left of it, RAM and page file (swap) together. The limit is a multiple of 1024 |
  | `pc_lichii_mib` | PC memory that Lichii used, with the game's |
  | `graphics_used_mib`, `graphics_available_mib` | Graphics memory that Lichii used, and all that it may use. The second is a multiple of 128 |
  | `refused_pc_kib`, `refused_graphics_kib` | The size of a request that was refused, by the memory it was for |

  The two multiples are there because an exact size that never changes could tell a PC from others.
- `graphics_start` is optional, and only for a `launch_failed` with the code `video_core`: `{ "error": "VK_ERROR_INITIALIZATION_FAILED", "cards": 0 }`. `error` is the name of the Vulkan error and `cards` the number of graphics cards that were found. Each can be missing.
- Builds from before `memory` and `graphics_start` send neither. A server from before them refuses a report that has one, so update the server first.
- A setting is a switch or a number. Any other field, any free text and any build that isn't published is refused with **400** `invalid_request`: see `automatic.go` for the exact form of each value.
- **201** or, for a repeated request with the same key and body, **200**: `{ "id", "state": "received", "delete_after" }`. The same key with another body gives **409** `key_reused`.
- An address can send 10 an hour and 20 a day, apart from its limit for other reports. Past `BUGREPORTS_AUTOMATIC_PER_DAY` for all senders together, the answer is **503** `not_accepting` until midnight UTC.
- `DELETE /v1/reports/{id}` works as for other reports.

### 3. `PUT /v1/reports/{id}/parts/{n}`

`n` runs from 0 to `part_count - 1`. The body is the raw bytes from offset `n * part_bytes`. Every part is exactly `part_bytes` long except the last.

Headers: `Content-Type: application/octet-stream`, a real `Content-Length`, and `X-Part-SHA256`.

Server note: Cloudflare may pass the body on as chunked without `Content-Length`. The server must accept that, count the bytes itself and stop at the limit.

**204** means the part is safely on disk. Sending a part again replaces it.

### 4. `GET /v1/reports/{id}`

```json
{ "id": "LR-7K3M-9QXA", "state": "uploading", "part_bytes": 8388608, "part_count": 13,
  "received_parts": [0, 1, 2], "upload_expires_at": "2026-12-30T15:04:06Z" }
```

| `state` | Meaning for the app |
|---|---|
| `uploading` | Send the parts not in `received_parts`, then complete |
| `received` | Done. The whole file arrived and its hash matched |
| `rejected` | The server could not use the ZIP. Do not send it again. Keep the local file |

`received` and `rejected` answers have no part fields. `received` has `delete_after`. The server opens the ZIP after `complete`, so `rejected` can only show up later. The app does not have to poll for it.

Every answer to this call also has `outcome`: what happened to the problem that the report is about. A server from before
that leaves it out, so without it the app keeps showing what it knew.

```json
"outcome": { "status": "should_be_fixed", "answer": "Turn off the mod, then start the game again.",
  "nightly": { "tag": "nightly-66ed645124", "date": "2026-12-24T04:43:00Z" }, "stable": null, "reopened_in": null }
```

| `status` | Meaning |
|---|---|
| `received` | Nobody has looked at it yet |
| `in_progress` | Someone is working on it |
| `should_be_fixed` | The fix is merged. Never call it "fixed" without "should be" |
| `not_fixed` | It was marked fixed and came back. `reopened_in` is the build where, or `null` when that isn't a published build |
| `closed` | No change is planned. With an `answer`, the answer is what the player needs |

- `answer` is plain text from the maintainers, at most 280 characters, or empty. It can come with any status. Show it as text.
- `nightly` and `stable` are the first releases with the fix, or `null` while there is none. `date` is `null` when the
  server doesn't know the release. Pick one by the player's update channel. A build that is the same or newer has the fix.
- A status the app doesn't know counts as `received`.
- **Ask about one report at a time, at most once a day, and spread the calls out.** Reports asked about together could be
  linked to one PC. The server writes nothing down about these calls.
- The answer never has the maintainers' private note, the problem's title or its linked issue.

### 5. `POST /v1/reports/{id}/complete`

Empty body. The server joins the parts and checks the size and hash.

**200:** `{ "id": "LR-7K3M-9QXA", "state": "received", "delete_after": "2027-03-23T15:06:00Z" }`

Repeating it gives the same answer. Only after this may the app show "Sent" and delete its local copy. Wait up to 120 s for the answer. On a timeout, call endpoint 4 before repeating it.

### 6. `DELETE /v1/reports/{id}`

Deletes the report and its files, in any state. **204**. The server clears old copies from its database's log right after, or as soon as the database is free. A later call gives 404, which the app treats as deleted. Copies in backups go when the backup expires.

### 7. `POST /v1/reports/{id}/still-happens`

`{ "build": "nightly-66ed645124" }`: the build the player has now. When that build should have the fix, the problem opens again
and `outcome.status` becomes `not_fixed`. In any other state nothing changes, so repeating it is safe.

**200** with the same body as endpoint 4. **400** `invalid_request` when `build` isn't the tag of a published build. A server from
before this call answers **404** `not_found`, so use it only when endpoint 4 gave an `outcome`.

## Errors

Errors from the server have this body:

```json
{ "error": { "code": "parts_missing", "message": "2 parts are missing", "missing_parts": [4, 7] } }
```

Cloudflare can answer first with an HTML page. If the body is not this JSON, act on the status alone.

| Status | `code` | What the app does |
|---|---|---|
| 400 | `invalid_request` | Stop. A bug in the app |
| 401 | `key_required` | Stop. The key header is missing or malformed |
| 404 | `not_found` | Unknown ID, wrong key, deleted or expired (all look the same). While sending, create again once with a **new** key, then stop. When asking about a sent report, it is no longer on the server |
| 409 | `key_reused` | Same key, different file. Make a new key and create again |
| 409 | `parts_missing` | Send `missing_parts`, then complete again |
| 409 | `already_complete` | A part sent after completion. Treat the report as sent |
| 413 | `too_large` | The body has `max_bytes`. Pack a smaller ZIP once, with a new key |
| 422 | `part_mismatch` | Wrong part size or hash. Read that part again and resend, at most 3 times |
| 422 | `file_mismatch` | The joined file has the wrong hash. The server has dropped all parts. Check the local ZIP, then send everything again once |
| 429 | `rate_limited` | Wait, then retry |
| 503 | `not_accepting`, `storage_full` | Keep the ZIP queued and wait, then retry |
| 403 | (from Cloudflare) | Retry after an hour, at most 3 times |
| other 4xx | | Stop |
| 408, 425, 5xx including 520 to 530, or no answer | | Retry |

"Stop" always means: keep the ZIP on disk, say it could not be sent, and offer the folder and "Try again".

## Retry and resume

1. Honour `Retry-After` (seconds) when present. Otherwise wait 2, 4, 8 and so on up to 300 s, with random jitter of 20 percent either way. Reset the delay after any part that succeeds.
2. After a lost connection, a restart of the app or a wake from sleep, call endpoint 4 first. Then send only the missing parts.
3. Write the queue entry to disk before the first request: key, ID once known, ZIP path, size, hash, and time queued. On start, resume entries after the main window is up.
4. Give up after 7 days from the time queued. An unfinished upload expires on the server 7 days after the last part arrived, or earlier when all places are taken (see [Limits](#limits)).
5. One report and one part at a time. Read the ZIP in small blocks. Never load a whole part into memory twice, and never load the whole ZIP.
6. Use a stall limit, not a total limit: 15 s to connect, and 60 s with no bytes moving. A part may take minutes on a slow line.
7. Run on a low-priority thread, away from the emulation, render and UI threads.
8. Cancel stops the upload and calls endpoint 6 if an ID exists.

## Limits

| Limit | Value at launch |
|---|---|
| ZIP | 256 MiB (`max_bytes`), 1 GiB protocol ceiling |
| Part | 8 MiB |
| Create body | 64 KiB |
| Files in the ZIP | 20,000 |
| Unpacked size | 2 GiB, the same as `bundle_index.py` today. Change both together |
| New reports per address | 10 an hour, 30 a day |
| Unfinished uploads per address | 3 |
| Whole server | 20 unfinished uploads, 10 GiB of new data a day, 20 GiB stored |

The server counts per address in memory only. It never writes the address to disk or to a log. Restarting it resets the counts. IPv6 is counted per /64.

When all 20 places for unfinished uploads are taken, a new report takes the place of the one that has been silent the longest, if its last part (or its creation, before any part) was more than an hour ago. The server deletes that upload with its parts, and its app gets **404** `not_found` on the next call and creates the report again with a new key. If none has been silent that long, the new report gets **503** `not_accepting`. A new report that is refused for another reason drops nothing.

Cloudflare Free has one rate limiting rule, per address, over 10 s. Set it to 200 requests per 10 s on `/v1/`. It only stops floods. The app's own requests stay below it.

When storage is full, the server deletes the oldest unpinned ZIPs first and keeps their summaries. If that is not enough, it answers `storage_full`.

## ZIP rules

Relative UTF-8 names with `/`. No absolute paths, `..`, drive letters, symlinks, duplicate names or encryption. Store or Deflate. ZIP64 is fine. `bundle.json` and `README.md` are at the root. A file inside may use its own compression, such as `.raw.zst`. The server treats those as opaque.

A ZIP that breaks a rule becomes `rejected`. The summary from the create call stays, so the report still shows up.

## Privacy

This report is **not anonymous** and the app must not say so. It has a screenshot, logs, and the game's textures and shaders. Remove user names and paths from text files, as today. Reports are kept for 90 days after arrival (`delete_after`).

## Automatic reports

- Only `POST /v1/auto-reports` takes them, so a flood of them cannot block Ctrl+F12.
- Freezes are not reported yet. Nightlies only log what they would report. Freezes will get their own `kind`.
- They have no install ID and no field that links one to a Ctrl+F12 report.
- They need their own opt-in. Pressing Send on a Ctrl+F12 report never turns them on.

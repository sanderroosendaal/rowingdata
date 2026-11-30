# FIT Export – rowingdata support for Intervals.icu

The rowingdata library exports rowing sessions to Garmin FIT format for use with [Intervals.icu](https://intervals.icu) and other platforms. Here's what we export and how it maps.

> **This document describes rowingdata's behaviour, not the data format itself.**
> The developer field IDs, names, base types, scales and units that rowingdata
> writes are defined by the **Rowing Data Standard**, maintained by a committee at
> <https://github.com/Rowing-Industry-Trade-Association/rowing-data-standard> (working draft, nothing ratified).
> That repository — specifically `registry/field-ids.md` — is the single source of
> truth. Field tables are deliberately **not** reproduced here, so that this
> document cannot drift out of step with the registry. What you will find below is
> which rowingdata DataFrame columns feed which fields, and the choices rowingdata
> makes that the standard leaves open.

Per the [Garmin FIT SDK Activity structure](https://developer.garmin.com/fit/file-types/activity/), FIT files use Activity, Session, Lap, and Record messages. We emit summary data at session level (whole workout), split/interval level (per lapIdx), and record level (per stroke).

## Usage

```python
import rowingdata

row = rowingdata.rowingdata(csvfile="workout.csv")
row.exporttofit("workout.fit", sport="rowing", notes="My workout")
```

Parameters: **fileName** (output path), **notes** (default: "Exported by Rowingdata"), **sport** (e.g. rowing, indoor_rowing), **use_developer_fields** (default: True – include rowing-specific fields when present), **instroke_export** (default: 'off' – see In-stroke curve export below), **instroke_columns** (optional list of curve columns), **instroke_column_map** (optional override mapping), **instroke_downsample_points** (default: 16 for downsampled export; range 2–127), **instroke_abscissa_type** (optional; X-axis semantics for in-stroke curves – see In-stroke abscissa below; `None` = auto), **instroke_sample_interval_ms** (optional override for sample spacing; meaning depends on `instroke_abscissa_type`), **overwrite** (default: True – set False to raise `FileExistsError` if the target file or companion already exists), **garmin_parity_source_fit** (optional; path to a source FIT whose native Workout / WorkoutStep / Split / SplitSummary messages are preserved after Session – see Intervals.icu compatibility below).

**Return value**: `None` in the normal case. When notable conditions occur, returns a dict:
- `instroke_columns_available`: list of column names when in-stroke data is detected but `instroke_export='off'` (allows you to decide whether to re-export with `instroke_export='summary'` or `'companion'`)
- `suggestion`: hint to re-export with instroke_export enabled
- `companion_file`: path to the `.instroke.json` sidecar when `instroke_export='companion'` writes one

## Reference example FIT

The repository includes **`testdata/rowingdata_standard_example.fit`**: a full activity file (multi-lap, rowing developer fields, downsampled in-stroke curve + axis metadata) built from `testdata/rp3intervals2.csv`. See **`testdata/README_rowingdata_standard_example_fit.md`** for how it was produced and how to regenerate it after spec changes (`python tools/build_example_standard_fit.py`).

## Developer field definitions (machine-readable)

**`rowingdata/data/fit_export_spec.json`** (shipped with the package) holds the subset of the standard's registry that rowingdata emits: field IDs, FIT names, base types, scales, DataFrame column mappings, in-stroke dynamic ID ranges (`curve_start`), and the abscissa enum. `rowingdata/fitwrite_spec.py` loads and validates it; `rowingdata/fitwrite.py` and `rowingdata/otherparsers.py` both drive off the loaded tuples, so reading and writing stay in step.

That JSON is a **copy** for runtime use. When the committee changes the registry, update the JSON to match `registry/field-ids.md` upstream; `tests/test_fit_standard.py` asserts the resulting raw encodings, so a drifting scale or unit fails the build.

## Application IDs

Developer fields use one application ID:

- **Standard fields** use the Rowing Data Standard application UUID `89e86158-6d47-5c98-9d46-7d29437f27b9` (developer data index 0), a UUID v5 over the DNS namespace with name "rowingdata". This is the identifier the standard assigns, not a rowingdata-private one, so any conforming consumer can read these fields.
- **Protocol version.** The standard's `DeveloperDataId` message carries `application_version = 1` (§1.5). `FITParser` treats a missing version as a file written before protocol version 1, and then reads a record-level `WorkoutState` (field 9) with its older rowingdata meaning.
- **In-stroke curves:** only HandleForceCurve (60) and the axis metadata (90–92) are written to FIT, on the standard UUID. Other curves go to the companion `.instroke.json` file. The former `instroke_export='summary'` mode (IDs 20–59, reserved in the registry) was removed.

rowingdata 3.7.3 and earlier used a non-compliant 10-byte string `b'rowingdata'` as the application ID and metre-based scales for several fields. `FITParser` still recognises and reads those older files.

## Native vs developer fields

**Native fields** are part of the Garmin FIT SDK (timestamp, distance, heart_rate, position_lat, cycle_length, etc.). Every FIT-capable app understands them.

**Developer fields** are custom fields defined in the FIT file. They need extra metadata; apps may ignore them unless they explicitly support rowingdata's fields.

We export native fields for standard metrics plus developer fields for rowing-specific columns when use_developer_fields=True and the column exists.

## Naming and field choices

- **StrokeDriveTime** – drive phase time (ms). Named for symmetry with StrokeRecoveryTime.
- **DriveLength** – handle distance (meters). Per README: distance traveled by the handle along the longitudinal axis of the boat or erg. For OTW rowing, this is the projection of the handle trajectory on the longitudinal axis (not the full path the hands travel). For indoor rowing, typically handle travel catch-to-finish. Typical range: 1.2–1.5 m. This is a *stroke output* metric.
- **StrokeDistance** – distance traveled during the stroke cycle (meters). Per README: the distance the boat/erg travels during one stroke cycle. Distinct from DriveLength (handle distance). Typical range: 7–12 m for OTW. Uses native FIT field **cycle_length16** (UINT16, scale 100, max 655 m) for interoperability with Garmin Connect, Intervals.icu, and other FIT parsers.
- **DriveLength vs EffectiveArc** – Not duplicates. **DriveLength** is the actual distance the handle traveled during the stroke (~1.2–1.5 m). **EffectiveArc** is an oarlock metric in degrees: catch to finish, less slip and wash. Earlier drafts had a length (`EffectiveLength`, mm) in its place; it is still read from old files into the `effectiveLength` column (metres) but is not written.
- **Stroke Number** – stored in the native **total_cycles** field (Garmin/ANT+ cycles). Rowing machines report it via ANT+ to Garmin watches; we write it per record since data is per stroke.

**StrokeWork (J)** – work done over one **full stroke cycle** (joules), not drive-phase-only work. The exporter maps the first present DataFrame column among ` WorkPerStroke (joules)` and `driveenergy`. Those names describe the same physical quantity in most pipelines: device-reported joules per stroke, or derived **average power × stroke period** (e.g. `60 * Power / Cadence`). The internal name **`driveenergy`** is historical and can be misread as “drive phase only”; **StrokeWork** is the preferred FIT label for this full-cycle metric.

## Developer fields exported

For each field below, the **ID, base type, scale and units are defined upstream** in [`registry/field-ids.md`](https://github.com/Rowing-Industry-Trade-Association/rowing-data-standard/blob/main/registry/field-ids.md); look them up there, or in `rowingdata/data/fit_export_spec.json` for the machine-readable copy. The table here records only what is rowingdata's own choice: which DataFrame column feeds which standard field.

The one curve the standard puts in the FIT file, **HandleForceCurve**, has the fixed ID **60** under the standard application ID (§6). Every other curve (boat acceleration, oar angular velocity, seat) goes to the companion `.instroke.json` file (§6.1), even with `instroke_export='downsampled'` or `'full'`. In-stroke curve *summary* fields (`'summary'` mode) still use dynamic IDs from **`instroke_dynamic`** (from **20**); that range is *unallocated* upstream and is written under the private in-stroke application ID. In-stroke axis metadata uses the allocated IDs **90–92** (see [In-stroke abscissa](#in-stroke-abscissa-x-axis) below).

**Drive and peak force:** **Newtons** are preferred for new code: **` AverageDriveForce (N)`** / **` PeakDriveForce (N)`** → **AverageDriveForce** / **PeakDriveForce**. The standard has no pound-based fields: if only **`...(lbs)`** columns exist they are converted to Newtons on export. Fields 4 and 5 (**AverageDriveForceLbs** / **PeakDriveForceLbs**) are no longer written, but are still read from older files.

| rowingdata column | FIT field name |
|-------------------|----------------|
| DriveLength (meters) | DriveLength |
| DriveTime (ms) | StrokeDriveTime |
| DragFactor | DragFactor |
| StrokeRecoveryTime (ms) | StrokeRecoveryTime |
| AverageDriveForce (N) | AverageDriveForce |
| PeakDriveForce (N) | PeakDriveForce |
| AverageDriveForce (lbs) | AverageDriveForceLbs (read-only, legacy) |
| PeakDriveForce (lbs) | PeakDriveForceLbs (read-only, legacy) |
| AverageBoatSpeed (m/s) | AverageBoatSpeed |
| WorkoutState | WorkoutState (field 9: read-only, legacy; never written) |
| (session metadata, see Record message frequency) | RecordingStrategy |
| ` WorkPerStroke (joules)` (first match) or `driveenergy` | StrokeWork |
| Cadence (stokes/min) | StrokeRate (read-only, legacy; written as native `cadence256`) |
| catch, catchAngle | Catch |
| finish, finishAngle | Finish |
| slip | Slip |
| wash | Wash |
| peakforceangle | PeakForceAngle |
| effectiveArc | EffectiveArc |
| rel_peak_force_pos, PeakForcePositionNorm, `% of Stroke Complete When Peak Force Is Reached` | PeakForcePositionNorm |
| peak_force_pos, PeakForcePositionAbs | PeakForcePositionAbs |

**Note on units:** several fields are carried in millimetres in FIT (`DriveLength`, `PeakForcePositionAbs`) while the corresponding DataFrame columns are in metres. The conversion happens in the writer and is reversed on read. `AverageBoatSpeed` uses scale 100, which fits in the field description. Fields written by earlier rowingdata versions at scale 255 could not carry it (255 is the `uint8` invalid value), so such a file is read with the current scale of 100.

**Invalid values:** FIT reserves 255 (`UINT8`), 65535 (`UINT16`) and 32767 (`SINT16`) for "no data". The writer never writes them as a measurement: a value that would encode to one is clipped to the next valid value. The reader treats them as missing.

**PeakForceAngle** is the oar angle (degrees) at peak force measured by oarlock sensors (OTW). Oar angles use the rowing convention: **0° = oar perpendicular to the boat's longitudinal axis**; negative values = catch direction (blade toward bow, handle toward stern), positive values = finish direction (blade toward stern, handle toward bow). **PeakForcePositionNorm** and **PeakForcePositionAbs** describe where along the drive the force maximum occurs (indoor / RP3-style metrics). Do not confuse oar angle with position along the drive.

- **PeakForcePositionNorm** – UINT16 **0–10000**: ten-thousandths of unity along the drive phase (0 = catch, 10000 = end of drive). FIT `scale` is 1 (Garmin field descriptions allow scale 0–255 only). Source mapping:
  - **rel_peak_force_pos** (RowPerfect / RP3): relative position; values in 0–100 are treated as percent and converted; values in 0–1 are treated as fractions.
  - **PeakForcePositionNorm**: explicit column in the same units (0–1 or 0–100).
  - **`% of Stroke Complete When Peak Force Is Reached`** (ETH export): percent of stroke at peak force.
- **PeakForcePositionAbs** – handle travel from catch to peak force in **millimeters** (scale 1, units mm). **peak_force_pos** from RP3 is often in **centimetres**; values **> 2.5** are divided by 100 to obtain metres before conversion to mm; smaller values are assumed already in metres.

- **Stroke rate** – native **`cadence`** (integer spm, rounded half up) and **`cadence256`** (fractional spm, scale 256) are written on Record messages when the rate is known. Developer field 93 (**StrokeRate**) and native `fractional_cadence` are no longer written (the standard forbids `fractional_cadence`); `FITParser` still reads them from older files.
- **WorkoutState** (record field 9) was removed from the standard and its ID is reserved, so it is **no longer written**. The interval state travels only in the native Lap `intensity` field (0 Active, 1 Rest, 2 Warmup, 3 Cooldown, 4 Recovery, 5 Interval, 6 Other). The writer maps the rowingdata/Concept2 codes from the ` WorkoutState` column: 1 → Active; 0, 2, 3 → Rest; 4–9 → Interval; others → Other. `FITParser` maps back (Rest → 3, Interval → 5, everything else → 1) and still reads field 9 from older files.
- **StrokeState** (96) is written from a `` StrokeState`` column only when `recording_strategy=RECORDING_STRATEGY_TIME_SAMPLED`.
- **TimestampMs** (97, UINT16, ms) carries the sub-second part of the record time, which the native whole-second `timestamp` cannot hold (proposal 0002 of the standard). The writer computes it from `TimeStamp (sec)`: the time is rounded to the millisecond and then split by truncation, so the native `timestamp` is always the whole-second floor (12:00:05.999 is written as 12:00:05 and 999, never as 12:00:06 and 0). It is written only when some record has a non-zero sub-second part, and omitted on records where it is 0. `FITParser` adds it back to `TimeStamp (sec)` and `ElapsedTime (sec)`; values of 1000 or more are invalid and read as missing.
- **SlipThreshold / WashThreshold** (94 / 95, Session message, N) are written when `slip_threshold` / `wash_threshold` are passed.

Oarlock scalars (catch, finish, slip, wash, peakforceangle, effectiveArc) are exported when present. NK Logbook (Oarlock) uses these columns. See README *Oarlock scalars (OTW rigging)* for definitions. **EffectiveArc** (degrees) is distinct from **DriveLength**: the former is an angle, the latter is actual handle travel distance. The `effectiveArc` columns are written as given; rowingdata does not derive an arc from an old `effectiveLength` column.

These have no native equivalents. Apps like Intervals.icu can import them when the developer field descriptions are present.

## Symmetry with two oarlocks

When a rower uses two smart oarlocks (e.g. dual EmPower or Quiske per-side data), oarlock metrics can be reported per side: **port** (left) and **starboard** (right). We export per-side developer fields when both sides are present, and always export summary fields so partial implementations still get useful data. When both sides are present, the summary fields (Catch, Finish, Slip, Wash, PeakForceAngle, EffectiveArc; IDs 11–16) are written as the **average of port and starboard** (standard §5.3); a side that reads 0 is treated as missing and the other side's value is used.

### Per-side developer fields

The per-side field IDs are allocated upstream; see [`registry/field-ids.md`](https://github.com/Rowing-Industry-Trade-Association/rowing-data-standard/blob/main/registry/field-ids.md) for IDs, base types and scales, and group `oarlock_dual` in `rowingdata/data/fit_export_spec.json` for the copy rowingdata uses.

| rowingdata column | FIT field name |
|-------------------|----------------|
| catch_port, catchAngle_port | CatchPort |
| catch_starboard, catchAngle_starboard | CatchStarboard |
| finish_port, finishAngle_port | FinishPort |
| finish_starboard, finishAngle_starboard | FinishStarboard |
| slip_port | SlipPort |
| slip_starboard | SlipStarboard |
| wash_port | WashPort |
| wash_starboard | WashStarboard |
| peakforceangle_port | PeakForceAnglePort |
| peakforceangle_starboard | PeakForceAngleStarboard |
| effectiveArc_port | EffectiveArcPort |
| effectiveArc_starboard | EffectiveArcStarboard |

Per-side fields are exported only when both port and starboard columns exist for that metric.

### Summary fields (Catch, Finish, etc.)

The non-suffixed fields (Catch, Finish, Slip, Wash, PeakForceAngle, EffectiveArc) serve as summary values so developers who implement only the partial standard still get meaningful data:

| Scenario | Catch (and other oarlock scalars) |
|----------|-----------------------------------|
| Single oarlock (port or starboard) | That side's value |
| Dual oarlock (both present) | Average of Port and Starboard |
| Dual oarlock (one side missing) | The side that is present |

This keeps backward compatibility and gives partial implementers a representative per-stroke value. Full implementers can use the per-side fields for symmetry analysis (e.g. catch angle imbalance).

## Record message mapping (native fields)

| rowingdata column | FIT field | Notes |
|-------------------|-----------|-------|
| TimeStamp (sec) | timestamp | UTC; relative timestamps combined with row_date |
| cum_dist or Horizontal (meters) | distance | Cumulative meters (FIT scale 100) |
| Cadence (stokes/min) | cadence | Integer strokes/min, rounded; omitted if zero |
| Cadence (stokes/min) | cadence256 | Fractional strokes/min (scale 256) |
| HRCur (bpm) | heart_rate | Clamped 0–254 (255 is the FIT invalid value) |
| Power (watts) | power | Clamped 0–65535 |
| Stroke500mPace (sec/500m) | enhanced_speed | Converted to m/s via 500/pace |
| latitude | position_lat | Degrees; omitted if invalid |
| longitude | position_long | Degrees; omitted if invalid |
| Stroke Number or row index | total_cycles | Cumulative stroke count; may repeat across records in GPS-update mode |
| StrokeDistance (meters) | cycle_length16 | Native UINT16, scale 100, max 655 m |

## Record message frequency

Different vendors generate FIT Record messages at different frequencies, and **consumers MUST be agnostic** about this distinction:

- **Stroke-boundary records** (rowingdata, rowing-specific devices): One Record message per stroke cycle. Each Record represents a complete stroke. Stroke-specific metrics (cadence, stroke distance, drive time, etc.) describe that specific stroke. GPS position may be interpolated or repeated across strokes. **Required when in-stroke curve data is present** (InstrokeAbscissaType fields 90-92).

- **GPS-update records** (Garmin watches, multi-sport devices): Records generated when GPS position updates are available (typically roughly once per second, but not at fixed intervals). Stroke metrics may be averaged, interpolated, or represent the most recent completed stroke. GPS position is precisely measured at each record time. **Cannot include in-stroke curve data** since curves require stroke boundaries.

### Consumer requirements

To correctly handle both approaches, consumers MUST:

- **Not assume** a 1:1 correspondence between Record messages and strokes
- **Not interpolate** stroke-specific developer fields (DriveLength, StrokeDriveTime, Catch, Finish, oarlock angles, etc.) between records—these describe discrete stroke events, not continuous phenomena
- **Detect stroke occurrences** by monitoring changes in `total_cycles`, not by counting records. When `total_cycles` changes between consecutive records, at least one stroke completed in that interval. If the change is >1, multiple strokes occurred but per-stroke data for intermediate strokes is unavailable.
- **Calculate stroke rate** from the native `cadence256` field when present, else from integer `cadence`, not from record message frequency
- **Understand GPS-update limitations**: When records are generated at GPS updates rather than stroke boundaries, stroke timing is approximate (occurred sometime between records), and fast rowing may cause `total_cycles` to skip values

### Recording strategy metadata

The standard defines an optional session-level **RecordingStrategy** developer field declaring which of the two approaches produced the file; see the upstream registry and spec for its ID and enumerated values.

**What rowingdata does:** it writes `StrokeBoundary`, since it emits one Record per stroke. Because the field is optional and may be absent or `Unknown` in files from other producers, `FITParser` does not rely on it — detect strokes by monitoring `total_cycles`, as above.

In-stroke curve data can only appear in a stroke-boundary file, because curves are inherently per-stroke.

## Session, Lap, and Event messages

- **Session** – One message for the whole workout (total_distance, total_calories, avg_heart_rate, max_heart_rate, avg_cadence, avg_power). Start/end position in degrees when valid.
- **Lap** – One Lap message per interval: a new Lap starts when `lapIdx` changes **or** when the intensity (from ` WorkoutState`) changes, so that each Lap's `intensity` describes all of its records. (The standard allows a Lap to contain pauses, §4.1; this is the exporter's choice.) Every Lap carries the native `intensity` field (`active` when there is no ` WorkoutState`). On import, the Lap `intensity` wins over a record's WorkoutState. Each Lap has per-interval distance, elapsed time, total_calories, avg HR, max HR, avg cadence, avg power. **Elapsed and timer time** use **wall-clock** duration from the **first** stroke of the interval to the **first** stroke of the **next** interval (or the **last** stroke of the session for the final interval), matching typical Garmin FIT Lap semantics and avoiding zero-duration laps when an interval contains only one stroke. Per-interval avg HR, cadence, and power use **work strokes only** (WorkoutState 1,4,5,6,7,8,9); rest strokes (WorkoutState 3) are excluded from those averages. If `lapIdx` is missing or constant and the intensity does not change, one Lap for the whole session.
- **Event** – Lap boundaries are marked with Event messages (Event.LAP, EventType.START) before each lap's records. Timer start/stop events bracket the activity.

## Dependencies

```bash
pip install fit-tool
```

## Timestamps and structure

- Relative timestamps (below year 2000) are combined with row_date.
- FIT timestamps: milliseconds since Garmin epoch (1989-12-31 UTC).
- File structure: File ID, Activity, Event (start), Session, Developer data (if any), then for each interval: Event (lap start), Lap, Record messages for that interval, then Event (stop). If there is only one interval: one Lap, then all Records.

## FIT import (`FITParser`)

[`rowingdata.FITParser`](rowingdata/otherparsers.py) reads **Record** messages into a DataFrame. **` lapIdx`** is derived from **Lap** messages: each lap contributes **start_time** (or **timestamp** if **start_time** is absent), laps are sorted by time (then **message_index** when present), and each stroke gets the index of the **last** lap whose start is ≤ the record timestamp (0-based). Strokes before the first lap start use index **0**; there is no reliance on global message order, so laps listed before the first **Record** still bracket strokes correctly. If no lap times can be parsed, **` lapIdx`** is all zeros. **`rowingdata.fit_transcode.data_frame_from_garmin_fit`** uses **`FITParser`** internally so Garmin/ORM transcoding keeps the same **` lapIdx`** semantics.

## Intervals.icu compatibility

We structure the FIT file for compatibility with [Intervals.icu](https://intervals.icu):

- **Lap messages (default)**: We emit Lap messages for intervals (one per `lapIdx`). **By default** we do not emit Garmin **Split** messages; the column `lapIdx` is a rowingdata and Concept2-derived convention for interval indexing (not a Garmin FIT field). For Intervals.icu import behaviour this remains the default; see **Splits vs Laps** below and [issue #63](https://github.com/sanderroosendaal/rowingdata/issues/63).
- **Optional Split parity (Garmin / OpenRowingMonitor)**: When transcoding from a source FIT that already contains native **Workout**, **WorkoutStep**, **Split** (FIT global message number **312**), and **SplitSummary** (**313**), pass **`garmin_parity_source_fit=<path>`** to **`rowingdata.fitwrite.write_fit`** or **`rowingdata.rowingdata.exporttofit`**, or use **`rowingdata.fit_transcode.transcode_garmin_fit_to_rowingdata`**. Those native messages are re-read with **fitparse** and re-emitted after the **Session** message via **`rowingdata.fit_garmin_bridge`**; per-stroke **Record** data and **rowingdata** developer field definitions still come from the DataFrame (ORM-style record fields are mapped in **`fit_transcode.data_frame_from_garmin_fit`**). This gives viewers (e.g. fitfileviewer.com) Split + Lap + rowingdata-spec strokes; message ordering may still differ from a pure Garmin export.
- **Summary First ordering**: Each Lap message precedes the Record messages it summarizes. Garmin and OpenRowingMonitor use Summary Last (Records before Lap); we use Summary First for compatibility with Intervals.icu. **We need to confirm with Intervals.icu** whether they support Summary Last and whether switching would improve interoperability. See [issue #61](https://github.com/sanderroosendaal/rowingdata/issues/61).

### Splits vs Laps (Garmin practice and linkage)

Community analysis of Garmin native indoor rowing FIT files (see [issue #63](https://github.com/sanderroosendaal/rowingdata/issues/63), including feedback from OpenRowingMonitor) indicates:

- **Splits as intervals**: Garmin **Split** messages usually correspond 1:1 to **workout steps** (i.e. the logical intervals in the workout). Tools such as OpenRowingMonitor emit splits on that model because Garmin’s toolchain handles it well.

- **Split–Lap linkage is not absent in the wild**: Splits are summary messages and can be tied to laps. Observers report bidirectional linkage via native (sometimes undocumented) fields—for example a split field indicating **which lap the split starts on** (described in discussion as a “first lap index” style field) and lap fields such as a **workout step index** pointing back to the workout step (and thus the split, when steps and splits align 1:1). Exact field names and SDK exposure vary; rowingdata does not emit these yet.

- **Splits without full linkage**: A split message can still function as a **standalone per-interval summary**; consumers can parse and display interval totals from splits alone without recomputing from underlying Records. That can be preferable for some pipelines (e.g. where post-processing of stroke-level rowing data is weak).

- **Related lap fields**: Discussion of undocumented lap fields that make lap summaries closer to split-style summaries appears in [markw65/fit-file-writer#14](https://github.com/markw65/fit-file-writer/issues/14).

**Rowingdata today**: Default export remains Lap-only + Summary First for Intervals.icu. **Optional** Split + Workout step parity is implemented as above (`garmin_parity_source_fit`). Documented linkage fields on laps/splits are still not generated from rowingdata alone; full Garmin ordering (Summary Last, etc.) is not replicated unless contributed.

**Key clarifications from issue #63**:
- Garmin Split messages (FIT message 312) are the native format for workout intervals
- Splits correspond to Concept2 intervals; Laps correspond to Concept2 splits
- Native Garmin files include bidirectional linkage: Splits have "first lap index" field, Laps have "workout step index" field
- Split messages are self-contained summaries that can be parsed independently of Records
- The rowingdata `lapIdx` column represents intervals and would map to Garmin Splits (not Laps) in Garmin terminology
- Future enhancement: Native Split generation from DataFrame with proper linkage fields (contributions welcome)

- **sub_sport**: For rowing activities we infer from data when possible:
  - If `sport` is explicitly `indoor_rowing` or `indoor rowing` → `indoorRowing` (indoor/erg)
  - If `sport` is explicitly `water` → generic (on-water)
  - If `sport` is `rowing` or default → GPS present → generic (on-water OTW); no GPS → `indoorRowing`

## In-stroke abscissa (X-axis)

Y-only curve arrays are ambiguous (time vs handle distance vs oar angle). When **`instroke_export`** is **`'downsampled'`** or **`'full'`**, we add three per-Record **developer fields** (IDs 90–92) on every Record that carries curve data (and only on those). If the X-axis cannot be determined (no `instroke_abscissa_type`/interval and neither ` DriveTime (ms)` nor ` DriveLength (meters)`), the force curve is **not written** to the FIT file and a `UserWarning` is raised; the curve can still go in the companion JSON file:

| FIT field name | Base type | Meaning |
|----------------|-----------|---------|
| InstrokeAbscissaType | UINT8 | Enum (see below). |
| InstrokeSampleInterval | UINT16 | Spacing between samples; **interpretation depends on InstrokeAbscissaType** (see below). |
| InstrokePointCount | UINT8 | Number of points in each exported curve array for that record (≤127). |

**InstrokeAbscissaType** values (module constants in `rowingdata.fitwrite`: `INSTROKE_ABSCISSA_*`):

| Value | Constant | Meaning |
|-------|----------|---------|
| 0 | UNKNOWN | Abscissa not specified. **Never written** (standard §6.3); the curve is left out of the FIT file when no abscissa can be determined. |
| 1 | TIME_UNIFORM_MS | Uniform time sampling; **InstrokeSampleInterval** = milliseconds between samples. Default when ` DriveTime (ms)` is present: `drive_ms / (point_count - 1)` rounded. |
| 2 | HANDLE_DISTANCE_UNIFORM_M | Uniform spacing along handle travel; **InstrokeSampleInterval** = millimeters between samples |
| 3 | OAR_ANGLE_UNIFORM_DEG | Uniform oar angle spacing; **InstrokeSampleInterval** in 0.1° if documented with scale. |
| 4 | NORMALIZED_DRIVE_0_1 | Dimensionless 0–1 along drive; interval is step size in 1/10000 if using integer storage. |

**Oar angle and Catch / Finish.** For on-water curves sampled uniformly in **oar angle**, the meaningful domain is **[θ_catch, θ_finish]** using the rowing convention (**0° = oar perpendicular to boat's longitudinal axis**), matching the stroke scalars **Catch** and **Finish** (developer fields on the same Record). Conceptually, sample index `k` maps to θ_k = θ_catch + k × Δθ with Δθ derived from (θ_finish − θ_catch) and **InstrokePointCount**, or equivalently from **InstrokeSampleInterval** if that is how spacing is defined. Exporters should take θ_catch / θ_finish from those fields when present.

**Missing Catch / Finish and UNKNOWN.** If **Catch** or **Finish** is missing (or cannot be aligned with the curve), the abscissa is unspecified. The standard forbids writing **InstrokeAbscissaType = UNKNOWN (0)**, so rowingdata does not write the curve to the FIT file in that case. *Reading* is unchanged: older files that carry type 0 are still read, and consumers should treat such a curve as **shape-only**.

**Consistency (not enforced).** In angle-based or time-based modes, **InstrokeSampleInterval**, **InstrokePointCount**, and **InstrokeAbscissaType** are **expected** to be mutually consistent with **Catch**, **Finish**, and drive timing when those scalars exist. **rowingdata does not validate** that relationship; consumers may perform their own checks if strict consistency is required.

**Parameters:** `instroke_abscissa_type=None` selects type **1** when stroke drive time exists, else **0**. `instroke_sample_interval_ms` overrides the per-stroke interval array (scalar broadcast or one value per stroke).

**Companion JSON** (see below) includes a **`_rowingdata_instroke`** object with `version`, `instroke_abscissa_type`, `instroke_point_count`, and `instroke_sample_interval_ms` (per-stroke list, milliseconds when type is time-based).

Non-uniform abscissas are not stored in FIT (255-byte field limit); resample to uniform spacing or use the companion file and optional future `x` arrays in JSON.

## In-stroke curve export

Each record's curve is written at its own length and is never zero-padded: `InstrokePointCount` and `InstrokeSampleInterval` (drive length or drive time divided by `point_count - 1`) are computed per record.

When `instroke_export` is not `'off'`, comma-separated curve columns (RP3 `curve_data`, Quiske `boat accelerator curve`, `oar angle velocity curve`, `seat curve`) can be exported (only HandleForceCurve goes into FIT; the others are written to the companion file):

| instroke_export | Behavior |
|-----------------|----------|
| `'off'` (default) | No curve export; backward compatible. |
| `'downsampled'` | Fixed-length curve per stroke as UINT16 array. Use `instroke_downsample_points` (default 16, range 2–127); curves shorter than that are not upsampled. |
| `'full'` | Full-resolution curve up to 127 points per stroke. Curves with ≤127 points are stored as-is; longer curves are downsampled to 127. FIT developer fields have a 255-byte limit, so UINT16 (2 bytes) allows max 127 points. |
| `'companion'` | Sidecar `.instroke.json` file with full curve data per stroke (no FIT size limit). |

**Column mapping**: `curve_data` → HandleForceCurve, `boat accelerator curve` → BoatAcceleratorCurve, `oar angle velocity curve` → OarAngleVelocityCurve, `seat curve` → SeatCurve. Override via `instroke_column_map`. Columns are auto-detected when `instroke_columns` is None.

**Companion file format:** JSON object whose keys are canonical curve names (e.g. `HandleForceCurve`) mapping to a list of strokes, each stroke a list of numeric samples. A **`_rowingdata_instroke`** key (if present) holds metadata: `version`, `instroke_abscissa_type`, `instroke_point_count`, and `instroke_sample_interval_ms` (per-stroke list). Existing consumers that only read curve arrays remain compatible if they ignore unknown keys.

**instroke_downsample_points**: For `'downsampled'` mode, the number of points per stroke (default 16). Valid range 2–127. For `'full'` mode this parameter is ignored.

### In-FIT curve size limit (255 bytes)

The FIT protocol encodes developer field size in one byte, so each field is limited to 255 bytes. For UINT16 arrays that yields at most 127 points. We support `'full'` mode (up to 127 points) and configurable `'downsampled'` (2–127 points). For longer curves or lossless storage, use `'companion'`.

**Note:** Curve arrays use UINT16 base type with per-curve **Y scale** from `instroke_curve_types` in `fit_export_spec.json` (e.g. HandleForceCurve scale 10 = 0.1 N). Force values are clipped to [0, 65535] after scaling. Only HandleForceCurve is written to the FIT file in `'downsampled'` / `'full'` mode.

### Alternative approaches (not implemented)

**Option C – Two-part split**: Curves with >127 points could be split into two developer fields (e.g. `HandleForceCurve_Part0`, `HandleForceCurve_Part1`), each ≤127 points, giving up to 254 points total. Consumers would need to concatenate parts. This adds complexity to both export and parsing.

**Option E – UINT8/BYTE**: Using 1 byte per value would allow up to 255 points in a single field, but with lower precision (8-bit vs 16-bit). Scale/offset would map float curves to 0–255. Not implemented due to precision loss.

## Ecosystem and field stability

Field names, IDs and enums are governed by the Rowing Data Standard, **not** by this repository. Downstream tools (e.g. [Intervals.icu](https://intervals.icu)) can import them when they read developer field descriptions.

The standard is currently a **working draft and not ratified**, so encodings may still change. Propose renames, new IDs or enum additions at <https://github.com/Rowing-Industry-Trade-Association/rowing-data-standard>; do not file them here, and do not rely on unallocated IDs (including rowingdata's in-stroke curve ranges) in production. `tests/test_fit_standard.py` pins the standard to a specific upstream commit, so adopting a newer revision is an explicit, reviewed change here rather than a silent one.

## Missing columns

If a column is missing, the corresponding FIT field is omitted or zeroed. cum_dist is computed from Horizontal (meters) when absent. Developer fields are only written when the column exists.

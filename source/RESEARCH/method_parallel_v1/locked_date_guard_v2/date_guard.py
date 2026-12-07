"""numpy-facing guard helpers (PREPARED, V2.2).

V2.2 fixes the defects Codex reproduced on V2.1:

  D4  the array path only stripped hyphens, so ``'2024/09/21'`` was *not* protected while
      single-value normalisation turned it into a protected day, and
      ``'2024-03-21garbage'`` raised as a single value but was silently unprotected in an
      array; arrays now go through the same :func:`normalize_date` rule and raise;
  D5  ``allow_protected=True`` / ``allow_locked=True`` was a plain boolean bypass; it is
      replaced by an explicit ``authorization=<reference>`` argument (a bare boolean is a
      ``TypeError``), and the removed keyword is rejected by name.

D1/D2/D3 are fixed in :mod:`research_v3.locked_dates`.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import pathlib
import re
from typing import Iterable, Sequence

import numpy as np

from research_v3.locked_dates import (
    assert_constants_clean,
    assert_not_protected,
    assert_report_scope,
    approval_record,
    normalize_date,
    protected_dates,
    verify_authorization,
)

__all__ = ["MEASUREMENT_KEYS", "normalize_dates_array", "protected_mask",
           "assert_clean_cases", "constants_are_clean", "allowed_index",
           "year_slice_index", "load_arrays_guarded", "history_window_violations",
           "verify_prd_read", "monthly_source_record", "check_monthly_source",
           "load_region_coords", "m3_bundle_pre_read_assert", "joint_anomaly_plan_check",
           "slice_value_read_guard", "report_scope_from_env", "report_scope_from_manifest",
           "assert_report_scope", "sha256_file", "binding_of"]



def binding_of(binding=None, task=None, region=None, input_sha256s=None) -> dict:
    """Normalise the complete-binding arguments used by every guard.

    A caller may pass one ``binding={"task": ..., "region": ..., "input_sha256s": [...]}``
    mapping or the three keywords.  Missing pieces stay ``None`` and are refused by
    ``verify_authorization`` as soon as a protected date is actually involved.
    """
    resolved = {"task": task, "region": region, "input_sha256s": input_sha256s}
    if binding is not None:
        if not isinstance(binding, dict):
            raise TypeError("binding must be a mapping with task/region/input_sha256s")
        for key in ("task", "region", "input_sha256s"):
            if binding.get(key) is not None:
                resolved[key] = binding[key]
        unknown = sorted(set(binding) - {"task", "region", "input_sha256s"})
        if unknown:
            raise TypeError(f"binding has unknown key(s) {unknown!r}")
    return resolved


def _require_document(authorization, purpose: str, dates, binding=None) -> None:
    """Fail closed: a protected read needs a fully bound, verified document.

    ``verify_authorization`` returns ``None`` when nothing is cited, which is right for a
    caller that only *asks* about a document; every guard here must refuse in that case.
    """
    required = sorted({str(value) for value in dates})
    if not required:
        return
    bound = binding_of(**(binding or {}))
    verify_authorization(authorization, purpose=purpose, dates=required, **bound)
    if authorization is None:
        raise PermissionError(
            f"{purpose}: protected date(s) {required!r} require an authorization document "
            "(task + region + requested dates + input SHA-256); a bare boolean or a "
            "look-alike id string is not one")

def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

#: keys that carry measurements (reading any of them for a protected date is the leak)
MEASUREMENT_KEYS = ("field_linear", "count", "qa", "cloud")


def _no_boolean_bypass(legacy: dict, purpose: str) -> None:
    """Reject the removed V2.1 boolean bypass by name, so stale call sites fail loudly."""
    if legacy:
        raise TypeError(
            f"{purpose}: the bypass keyword(s) {sorted(legacy)!r} were removed in V2.2 "
            "(a bare boolean is not an authorization); cite authorization=<reference>")


def normalize_dates_array(dates, purpose: str = "date axis") -> np.ndarray:
    """Element-wise :func:`normalize_date` over a date axis (dash-less ``YYYYMMDD``).

    Every element must be a form the single-value path accepts; anything else raises with
    the offending index, because treating an unrecognised element as "not protected"
    fails open.
    """
    values = np.asarray(dates)
    flat = values.reshape(-1)
    keys = np.empty(flat.shape, dtype=object)
    for index, value in enumerate(flat):
        try:
            keys[index] = normalize_date(value)
        except ValueError as exc:
            raise ValueError(
                f"{purpose}: element {index} of the date axis is unusable: {exc}"
            ) from None
    return keys.reshape(values.shape)


def protected_mask(dates, purpose: str = "protected_mask") -> "np.ndarray | None":
    """Boolean mask over ``dates`` marking locked / previously-viewed days."""
    keys = normalize_dates_array(dates, purpose=purpose)
    protected = protected_dates()
    if not protected:
        return None
    return np.isin(keys, np.asarray(sorted(protected), dtype=object))


def assert_clean_cases(cases, context: str = "", authorization=None) -> None:
    """Reject any case whose target or donor day is protected."""
    flat = []
    for case in cases:
        if isinstance(case, dict):
            flat.extend([case.get("date"), case.get("donor_date")])
        else:
            flat.extend(list(case)[:2])
    assert_not_protected([value for value in flat if value is not None], context=context,
                         authorization=authorization)


def allowed_index(dates, purpose: str = "load", authorization=None, binding=None,
                  task=None, region=None, input_sha256s=None, **legacy) -> np.ndarray:
    """Indices of ``dates`` whose measurements may be read.

    Called *after* the date labels are loaded and *before* the measurements, it either
    returns the indices to read or raises.  ``authorization=<reference>`` is the only
    bypass, it must be an explicit non-boolean reference, and it is greppable on purpose.
    """
    _no_boolean_bypass(legacy, purpose)
    bound = binding_of(binding, task, region, input_sha256s)
    mask = protected_mask(dates, purpose=purpose)
    if mask is None:
        return np.arange(len(dates))
    keys = normalize_dates_array(dates, purpose=purpose)
    if mask.any():
        _require_document(authorization, purpose,
                          [key for key, blocked in zip(keys, mask) if blocked], bound)
        return np.arange(len(dates))
    if authorization is not None:
        verify_authorization(authorization, purpose=purpose, dates=list(keys), **bound)
    if mask.all():
        raise PermissionError(f"{purpose}: every candidate date is protected")
    if mask.any():
        keys = normalize_dates_array(dates, purpose=purpose)
        raise PermissionError(
            f"{purpose}: refusing to read measurements for protected day(s) "
            f"{sorted(set(keys[mask]))!r}; slice with allowed_index() or cite "
            "authorization=<reference> explicitly")
    return np.arange(len(dates))


def year_slice_index(dates, year, purpose: str = "year slice", authorization=None,
                     binding=None, task=None, region=None, input_sha256s=None,
                     **legacy) -> np.ndarray:
    """Indices for ``field[startswith(dates, "<year>-")]`` without the leak."""
    _no_boolean_bypass(legacy, purpose)
    bound = binding_of(binding, task, region, input_sha256s)
    keys = normalize_dates_array(dates, purpose=purpose)
    inside = np.flatnonzero([str(key).startswith(str(year)) for key in keys])
    if inside.size == 0:
        return inside
    mask = protected_mask(np.asarray(dates)[inside], purpose=purpose)
    if mask is None:
        return inside
    if mask.any():
        _require_document(authorization, purpose,
                          [key for key, blocked in zip(keys[inside], mask) if blocked],
                          bound)
        return inside
    return inside


def load_arrays_guarded(path, keys: Sequence[str] = MEASUREMENT_KEYS,
                        purpose: str = "load", with_coords: bool = True,
                        authorization=None, expected_keys: Sequence[str] = (),
                        binding=None, task=None, region=None, input_sha256s=None,
                        **legacy) -> dict:
    """Read an npz, guard the ``dates`` axis, and only then read the measurements.

    The ``dates`` array is read first, so the guard runs before any measurement byte is
    touched (hole H2); the measurement arrays are returned already sliced.
    """
    _no_boolean_bypass(legacy, purpose)
    with np.load(path) as archive:
        if "dates" not in archive:
            raise KeyError(f"{purpose}: archive has no 'dates' key; cannot guard before read")
        dates = archive["dates"]
        for key in expected_keys:
            if key not in archive:
                raise KeyError(f"{purpose}: archive is missing declared key {key!r}")
        index = allowed_index(dates, purpose=purpose, authorization=authorization,
                              binding=binding, task=task, region=region,
                              input_sha256s=input_sha256s)
        out = {"dates": dates[index], "index": index}
        for key in keys:
            if key in archive:
                out[key] = archive[key][index]
        for coord in ("lat", "lon"):
            if with_coords and coord in archive:
                out[coord] = archive[coord]
    return out


def history_window_violations(dates, day: int, window: int = 60, authorization=None,
                              binding=None, task=None, region=None, input_sha256s=None,
                              **legacy) -> list:
    """Protected days that feed the model as *history* input for ``day``.

    ``research_v2.multiyear_method._weighted_history`` builds its channels from
    ``field[max(0, day - window):day]``, so a development/inference day that follows a
    protected day silently consumes the protected day's measurements as a model input.
    This is a read-only detector (it never mutates the inputs): it returns the protected
    day strings inside that window, or raises when no authorization is cited.
    """
    _no_boolean_bypass(legacy, "history_window_violations")
    bound = binding_of(binding, task, region, input_sha256s)
    keys = np.asarray(normalize_dates_array(dates, purpose="history_window_violations"))
    if day <= 0 or day > len(keys):
        raise IndexError(f"history_window_violations: day {day} outside {len(keys)} dates")
    start = max(0, day - int(window))
    inside = keys[start:day]
    mask = protected_mask(np.asarray(dates)[start:day],
                          purpose="history_window_violations")
    if mask is None or not mask.any():
        return []
    hits = sorted(set(inside[mask]))
    _require_document(authorization, "history_window_violations", hits, bound)
    return hits


def constants_are_clean(constant: Iterable, context: str = "") -> bool:
    """Non-raising wrapper used by tests that want the reason as a value."""
    try:
        assert_constants_clean(constant, context=context)
        return True
    except PermissionError:
        return False


def verify_prd_read(authorization, purpose: str, root=None, region=None, dates=None,
                    extra_inputs: Sequence = (), task=None,
                    method: str = "prd") -> dict:
    """Bind a PRD (locked-region) read to a task, a region and the input manifest.

    Called *before* the values are read.  ``dates`` defaults to every protected day that
    the read could touch; the digests of the inputs actually read are required, so an
    authorization that names no input cannot open the read.
    """
    scope = sorted(set(dates)) if dates is not None else sorted(protected_dates())
    inputs = []
    if root is not None and region is not None:
        candidate = pathlib.Path(root) / str(region) / "field_linear.npy"
        if candidate.is_file():
            inputs.append(candidate)
    inputs.extend(pathlib.Path(item) for item in extra_inputs)
    digests = [sha256_file(item) for item in inputs if pathlib.Path(item).is_file()]
    if not digests:
        raise ValueError(
            f"{purpose}: no input file was found to bind the authorization to; a PRD read "
            "must cite the input manifest it depends on")
    if task is None:
        raise ValueError(
            f"{purpose}: a PRD read must name the task it belongs to; an authorization "
            "cannot be checked against an unnamed task")
    return verify_authorization(authorization, purpose=purpose, dates=scope, region=region,
                                input_sha256s=digests, task=task)


def monthly_source_record(path, purpose: str = "monthly source",
                          month_variable: str = "month") -> dict:
    """Identify a monthly source and the calendar months it contains.

    Only the month coordinate is read: the file carries one record per month, so the
    question "does it contain a locked day?" is answered by the calendar months it covers,
    never by the measurement variable.  A monthly mean that spans a protected day still
    contains that day's observations.
    """
    target = pathlib.Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"{purpose}: monthly source {target} does not exist")
    xr = importlib.import_module("xarray")
    with xr.open_dataset(target) as dataset:
        if month_variable not in dataset:
            raise ValueError(
                f"{purpose}: {target} has no {month_variable!r} coordinate, so its month "
                "coverage cannot be established; do not assume it excludes locked days")
        months = [str(value) for value in np.asarray(dataset[month_variable].values)]
        variables = sorted(str(name) for name in dataset.data_vars)
    protected = protected_dates()
    hits = {}
    for label in months:
        digits = re.sub(r"\D", "", label)
        if len(digits) < 6:
            continue
        inside = sorted(day for day in protected if day.startswith(digits[:6]))
        if inside:
            hits[label] = inside
    return {"path": str(target), "sha256": sha256_file(target), "months": months,
            "measurement_variables": variables, "months_containing_protected_dates": hits,
            "contains_protected_dates": bool(hits)}


def check_monthly_source(path, purpose: str = "monthly source", authorization=None,
                         role: str = "historical_baseline", binding=None, task=None,
                         region=None, input_sha256s=None) -> dict:
    """Refuse a monthly read whose months contain protected days unless authorized."""
    record = monthly_source_record(path, purpose=purpose)
    bound = binding_of(binding, task, region, input_sha256s)
    inside = sorted({day for days in record["months_containing_protected_dates"].values()
                     for day in days})
    _require_document(authorization, purpose, inside, bound)
    record["protected_dates_in_source"] = inside
    record["role"] = role
    return record


def load_region_coords(root, key, purpose: str = "coordinate-only read"):
    """Coordinates only: never opens ``field_linear``/``count``/``qa``/``cloud``."""
    folder = pathlib.Path(root) / str(key)
    lat = np.load(folder / "lat.npy")
    lon = np.load(folder / "lon.npy")
    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError(f"{purpose}: coordinates must be 1-D, got {lat.shape}/{lon.shape}")
    return lat, lon


def m3_bundle_pre_read_assert(dates, train_years, purpose: str, field_shape=None,
                              eval_date=None, authorization=None, binding=None,
                              task=None, region=None, input_sha256s=None) -> dict:
    """Assert the training-year slice and the real index list before values are read."""
    keys = normalize_dates_array(dates, purpose=purpose)
    # numpy reads a compact "20210107" as a *year*, so re-insert the separators first
    iso = np.asarray([f"{key[:4]}-{key[4:6]}-{key[6:8]}"
                      for key in np.asarray(keys).reshape(-1)], dtype="datetime64[D]")
    years = iso.astype("datetime64[Y]").astype(int) + 1970
    train_index = np.flatnonzero(np.isin(years, tuple(int(y) for y in train_years)))
    if train_index.size == 0:
        raise ValueError(f"{purpose}: no date falls inside training years {tuple(train_years)}")
    if field_shape is not None and int(field_shape[0]) != int(keys.size):
        raise ValueError(
            f"{purpose}: field axis-0 is {int(field_shape[0])} but the date axis has "
            f"{keys.size}; a slice would address the wrong days")
    labels = [str(keys[i]) for i in train_index]
    bound = binding_of(binding, task, region, input_sha256s)
    protected_inside = [label for label in labels if label in protected_dates()]
    _require_document(authorization, purpose, protected_inside, bound)
    if eval_date is not None:
        eval_key = normalize_date(eval_date)
        if eval_key not in {str(key) for key in np.asarray(keys).reshape(-1)}:
            raise ValueError(f"{purpose}: evaluation date {eval_key} is absent from the axis")
        if eval_key in protected_dates():
            _require_document(authorization, purpose, [eval_key], bound)
    return {"train_index": train_index.tolist(), "train_dates": labels,
            "n_dates": int(keys.size), "eval_date": None if eval_date is None
            else normalize_date(eval_date)}


def joint_anomaly_plan_check(plan, purpose: str, allowed_dates=None,
                             authorization=None, binding=None, task=None, region=None,
                             input_sha256s=None) -> list:
    """A reader that touches measurements needs an explicit date plan before the read."""
    if not isinstance(plan, dict):
        raise ValueError(f"{purpose}: the date plan must be a mapping, got "
                         f"{type(plan).__name__}")
    raw = plan.get("dates") or plan.get("allowed_dates") or plan.get("date_scope")
    if not raw:
        raise ValueError(
            f"{purpose}: the plan names no dates; a measurement read must be bound to an "
            "explicit date plan before any value is loaded")
    labels = [normalize_date(value) for value in raw]
    if len(set(labels)) != len(labels):
        raise ValueError(f"{purpose}: the plan repeats a date")
    if allowed_dates is not None:
        declared = {normalize_date(value) for value in allowed_dates}
        outside = sorted(set(labels) - declared)
        if outside:
            raise PermissionError(
                f"{purpose}: plan date(s) {outside!r} are outside the declared scope")
    bound = binding_of(binding, task, region, input_sha256s)
    protected_hit = sorted({label for label in labels if label in protected_dates()})
    _require_document(authorization, purpose, protected_hit, bound)
    return labels


def slice_value_read_guard(dates, indices, purpose: str, authorization=None,
                           binding=None, task=None, region=None,
                           input_sha256s=None) -> list:
    """Axis-0 slice reads (hashing, scoring) do read values, so bind the slice dates.

    ``sha256_npy_slices`` streams the requested slices; that is a value read, not a
    metadata operation, and it must name the dates it hashes.
    """
    keys = normalize_dates_array(dates, purpose=purpose)
    order = [int(index) for index in indices]
    if not order or len(set(order)) != len(order):
        raise ValueError(f"{purpose}: the index list must be non-empty and unique")
    if min(order) < 0 or max(order) >= keys.size:
        raise IndexError(f"{purpose}: index outside the date axis (size {keys.size})")
    labels = [str(keys[index]) for index in order]
    protected_hit = sorted({label for label in labels if label in protected_dates()})
    _require_document(authorization, purpose, protected_hit)
    return labels


def report_scope_from_manifest(manifest_path, purpose: str,
                               key: str = "report_date_scope") -> list:
    """The declared report date scope, from a frozen manifest (the sanctioned source)."""
    import json as _json

    path = pathlib.Path(manifest_path)
    if not path.is_file():
        raise PermissionError(f"{purpose}: report scope manifest {path} does not exist")
    payload = _json.loads(path.read_text(encoding="utf-8"))
    if key not in payload:
        raise PermissionError(
            f"{purpose}: manifest {path} has no {key!r}; the report date scope must be "
            "frozen before the report reads measurements")
    scope = payload[key]
    if isinstance(scope, (str, bytes)) or not isinstance(scope, (list, tuple)):
        raise PermissionError(f"{purpose}: {key!r} in {path} must be a list of dates")
    if not scope:
        raise PermissionError(f"{purpose}: {key!r} in {path} is empty")
    return [str(value) for value in scope]


def report_scope_from_env(purpose: str, variable: str = "NO2_REPORT_SCOPE_DATES") -> list:
    """Development-only convenience: ``NO2_REPORT_SCOPE_DATES`` **plus** an explicit opt-in.

    A formal report must take its date range from a frozen manifest or an explicit CLI
    argument; the environment variable is accepted only when
    ``NO2_ALLOW_ENV_REPORT_SCOPE=1`` is also set, and the caller should record that the
    run used the development path.
    """
    if os.environ.get("NO2_ALLOW_ENV_REPORT_SCOPE", "").strip() != "1":
        raise PermissionError(
            f"{purpose}: the environment variable {variable} is a development convenience "
            "only; take the report date scope from a frozen manifest "
            "(report_scope_from_manifest) or an explicit CLI argument, or set "
            "NO2_ALLOW_ENV_REPORT_SCOPE=1 and record that this run used the dev path")
    raw = os.environ.get(variable, "").strip()
    if not raw:
        raise PermissionError(
            f"{purpose}: set {variable}=YYYYMMDD,... ; an undeclared report scope is a "
            "refusal, because \"only a CSV\" is not a licence to read a locked day")
    return [part.strip() for part in raw.split(",") if part.strip()]

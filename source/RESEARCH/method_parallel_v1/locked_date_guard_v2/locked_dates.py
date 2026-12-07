"""Single authoritative accessor for date sets that model development must not touch.

V2.2 (PREPARED, not merged).  Fixes the four defects Codex reproduced on V2.1:

* D1 ``2024-02-31`` was accepted -- dates are now validated as real calendar days;
* D2 ``2024-03-21garbage`` was silently truncated to a valid date -- parsing is a strict
  full match now, so a typo stops the run instead of selecting a different day;
* D3 a malformed entry in the protocol list was skipped, an unparsable protocol file was
  ignored and an empty list was silently replaced by the fallback -- all three raise
  :class:`ProtocolError` now;
* D4 the array path stripped hyphens only -- see :mod:`research_v2.date_guard`, which now
  shares :func:`normalize_date`.

Stdlib only, no import cycles, fail-closed fallbacks.
"""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import re
from typing import Iterable, Mapping, Optional

__all__ = [
    "LOCKED_FALLBACK", "VIEWED_FALLBACK", "LOCKED_SPATIAL_REGION", "ProtocolError",
    "AuthorizationError", "AUTHORIZATION_REQUIRED_KEYS", "locked_dates",
    "viewed_dates", "protected_dates", "normalize_date", "load_authorization",
    "verify_authorization", "validate_authorization", "assert_report_scope",
    "resolve_approval_source", "approval_record", "SYNTHETIC_DATE",
    "ALLOW_SYNTHETIC_APPROVAL",
    "protocol_source",
    "is_locked", "is_protected", "assert_not_locked", "assert_not_protected",
    "assert_constants_clean", "assert_scope_consistent",
]

LOCKED_FALLBACK = frozenset(f"2024{month:02d}21" for month in range(1, 13))
VIEWED_FALLBACK = frozenset({"20240315", "20240615", "20240915"})
LOCKED_SPATIAL_REGION = "fenwei"

_PROTOCOL_RELPATH = pathlib.Path("RESEARCH") / "observation_aware_v4" / "protocol.json"
_CACHE: dict = {}


class ProtocolError(RuntimeError):
    """The date protocol is unreadable, incomplete, or self-contradictory."""


_TIME_SUFFIX = r"(?:[T ](?P<h>\d{2}):?(?P<mi>\d{2})(?::?(?P<s>\d{2})(?:\.\d+)?)?Z?)?"
_DATE_ANY_RE = re.compile(
    r"^(?:(?P<y1>\d{4})-(?P<m1>\d{2})-(?P<d1>\d{2})"
    r"|(?P<y2>\d{4})(?P<m2>\d{2})(?P<d2>\d{2})"
    r"|(?P<y3>\d{4})/(?P<m3>\d{2})/(?P<d3>\d{2}))"
    + _TIME_SUFFIX + r"$")
_AUTH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-.:/]{7,}$")


def normalize_date(value) -> str:
    """Return ``YYYYMMDD`` for every form this repository uses, or raise ``ValueError``.

    Accepted: ``'2024-07-21'``, ``'20240721'``, ``'2024/07/21'``,
    ``datetime.date``/``datetime.datetime`` and ``numpy.datetime64`` (which prints as
    ISO), each with an optional time suffix such as ``T05:00`` or
    ``T05:00:00.000000000`` -- exactly the forms the repository uses.
    Rejected: any trailing text (``'2024-03-21garbage'``, ``'2024-03-211'``,
    ``'20240321-tmp'``, ``'2024-3-21'``) and calendar-impossible days
    (``'2024-02-31'``, ``'2023-02-29'``).  The array path in
    :mod:`research_v2.date_guard` uses this same function, so both agree.
    Truncating instead of raising fails open: a typo would silently address a *different*
    day, which for a locked-date guard is worse than stopping.
    """
    if isinstance(value, (datetime.datetime, datetime.date)):
        return f"{value.year:04d}{value.month:02d}{value.day:02d}"
    text = str(value).strip()
    match = (_DATE_ANY_RE.match(text) if _DATE_ANY_RE else None)
    if not match:
        raise ValueError(
            f"cannot normalise date {value!r} to YYYYMMDD; accepted forms are "
            "'YYYY-MM-DD', 'YYYYMMDD' and 'YYYY/MM/DD' (optional time suffix), "
            "nothing else")
    groups = match.groupdict()
    suffix = "1" if groups.get("y1") else ("2" if groups.get("y2") else "3")
    year = int(groups["y" + suffix])
    month = int(groups["m" + suffix])
    day = int(groups["d" + suffix])
    try:
        datetime.date(year, month, day)
    except ValueError as exc:
        raise ValueError(f"date {value!r} is not a real calendar day: {exc}") from None
    return f"{year:04d}{month:02d}{day:02d}"



_MAILBOX_FILES = ("RESEARCH/_MAILBOX/to_copilot.md", "RESEARCH/_MAILBOX/to_codex.md")
_MESSAGE_ID = re.compile(r"^MSG-\d{3}(?:-[A-Z]+\d*)?$")


def _repo_root(repo_root=None) -> pathlib.Path:
    if repo_root is not None:
        return pathlib.Path(repo_root)
    env = os.environ.get("NO2_REPO_ROOT")
    if env:
        return pathlib.Path(env)
    here = pathlib.Path(__file__).resolve()
    for parent in (here.parents[1], here.parents[2]):
        if (parent / "RESEARCH").is_dir():
            return parent
    return pathlib.Path.cwd()


def _approval_fields(payload, label: str, where: str,
                     allow_synthetic_approval: bool = False) -> dict:
    """Validate the fields of an approval record and normalise the date/region lists."""
    required = ("task", "regions", "date_scope", "input_sha256")
    missing = [key for key in required if key not in payload]
    if missing:
        raise AuthorizationError(
            f"{label}: the approval record in {where} does not state {missing!r}; an "
            "approval must name the task, region(s), date scope and input digests it "
            "approves (existence alone is not approval)")
    try:
        scope = frozenset(_approval_date(value, allow_synthetic_approval)
                          for value in payload["date_scope"])
    except (TypeError, ValueError) as exc:
        raise AuthorizationError(
            f"{label}: the approval record in {where} has an unusable date_scope: {exc}"
        ) from None
    if not scope:
        raise AuthorizationError(f"{label}: the approval record in {where} approves no date")
    regions = payload["regions"]
    if isinstance(regions, (str, bytes)) or not isinstance(regions, Iterable):
        raise AuthorizationError(f"{label}: the approval record in {where} must list regions")
    digests = payload["input_sha256"]
    if isinstance(digests, (str, bytes)) or not isinstance(digests, Iterable):
        raise AuthorizationError(
            f"{label}: the approval record in {where} must list input_sha256 digests")
    return {
        "task": str(payload["task"]),
        "regions": {str(region) for region in regions},
        "date_scope": scope,
        "input_sha256": {str(value).lower() for value in digests},
        "authorization_sha256": (str(payload["authorization_sha256"]).lower()
                                 if payload.get("authorization_sha256") else None),
    }


def _approval_date(value, allow_synthetic: bool) -> str:
    """Normalise one approval date, accepting the synthetic placeholder only in tests."""
    text = str(value).strip().lower()
    if text == SYNTHETIC_DATE:
        if not (allow_synthetic or ALLOW_SYNTHETIC_APPROVAL):
            raise AuthorizationError(
                f"the synthetic date placeholder {SYNTHETIC_DATE!r} is accepted only in "
                "tests; a real approval must cite real dates")
        return SYNTHETIC_DATE
    return normalize_date(value)


def resolve_approval_source(value, repo_root=None, purpose: str = "",
                            document: Optional[Mapping] = None,
                            allow_synthetic_approval: bool = False) -> dict:
    """Resolve the approval provenance **and** check it against the authorization document.

    ``document`` is the loaded authorization document; when given, the approval fields are
    compared item by item, so a source that exists but approves a different task, region,
    date scope or input manifest is refused.
    """
    label = purpose or "approval_source"
    text = str(value).strip() if value is not None else ""
    if not text:
        raise AuthorizationError(
            f"{label}: the authorization document cites no approval source; record where "
            "the user approved this task and scope")
    root = _repo_root(repo_root)
    candidates = [pathlib.Path(text)]
    if not pathlib.Path(text).is_absolute():
        candidates.append(root / text)

    payload = None
    where = None
    record = None
    for candidate in candidates:
        if candidate.is_file():
            where = str(candidate)
            raw = candidate.read_text(encoding="utf-8", errors="replace")
            try:
                payload = json.loads(raw)
            except ValueError:
                raise AuthorizationError(
                    f"{label}: the approval source {where} is not a JSON approval record; "
                    "a prose file cannot be checked against the task and scope") from None
            root_resolved = _repo_root(repo_root).resolve()
            inside_repo = root_resolved in pathlib.Path(where).resolve().parents
            record = {"kind": "file", "path": where, "sha256": _digest_file(candidate),
                      "value": text, "synthetic": not inside_repo}
            break
    if payload is None and _MESSAGE_ID.match(text.upper()):
        for rel in _MAILBOX_FILES:
            mailbox = root / rel
            if not mailbox.is_file():
                continue
            body = mailbox.read_text(encoding="utf-8", errors="replace")
            if text.upper() not in body:
                continue
            where = f"{mailbox}#{text.upper()}"
            payload = _approval_block(body, text.upper())
            if payload is None:
                raise AuthorizationError(
                    f"{label}: mailbox message {text.upper()} carries no ```json approval "
                    "block with task/regions/date_scope/input_sha256; a free-text statement "
                    "cannot be checked against the scope")
            record = {"kind": "mailbox", "path": str(mailbox), "message": text.upper(),
                      "sha256": _digest_file(mailbox), "value": text}
            break
        if payload is None and record is None:
            raise AuthorizationError(
                f"{label}: {text!r} looks like a mailbox id but is not present in "
                f"{list(_MAILBOX_FILES)}; the approval cannot be audited")
    if payload is None and record is None:
        raise AuthorizationError(
            f"{label}: {text!r} is neither an existing JSON approval record nor a known "
            "mailbox id; record a checkable approval source instead of a free-text claim")

    if record.get("synthetic") and not (allow_synthetic_approval
                                        or ALLOW_SYNTHETIC_APPROVAL):
        raise AuthorizationError(
            f"{label}: the approval record {where} is outside the repository, so it is a "
            "synthetic/test record; a real run must cite an in-repository approval or a "
            "mailbox message (pass allow_synthetic_approval=True only in tests)")
    fields = _approval_fields(payload, label, where,
                              allow_synthetic_approval=allow_synthetic_approval)
    record["approval"] = fields
    if document is not None:
        _cross_check_approval(fields, document, label, where)
    return record


def _approval_block(body: str, message: str):
    """The ```json approval block of *that* message only.

    The search is bounded to the cited message: from the heading that carries the id up to
    the next ``## MSG-`` heading, so a block belonging to a neighbouring message cannot be
    borrowed.
    """
    headings = [match.start() for match in re.finditer(r"(?m)^##\s*MSG-", body)]
    start = None
    for index, position in enumerate(headings):
        line_end = body.find("\n", position)
        heading = body[position:line_end if line_end >= 0 else len(body)]
        if message in heading.upper():
            start = position
            end = headings[index + 1] if index + 1 < len(headings) else len(body)
            break
    if start is None:
        return None
    section = body[start:end]
    for match in re.finditer(r"```json\s*(\{.*?\})\s*```", section, re.S):
        try:
            payload = json.loads(match.group(1))
        except ValueError:
            continue
        if isinstance(payload, Mapping) and "task" in payload:
            return payload
    return None


def _cross_check_approval(approval: Mapping, document: Mapping, label: str,
                          where: str) -> None:
    """Item-by-item comparison of the approval record with the authorization document."""
    if approval["task"] != document["task"]:
        raise AuthorizationError(
            f"{label}: the approval in {where} is for task {approval['task']!r} but the "
            f"authorization is for {document['task']!r}")
    missing_regions = sorted(document["regions"] - approval["regions"])
    if missing_regions:
        raise AuthorizationError(
            f"{label}: the approval in {where} does not cover region(s) {missing_regions!r} "
            "that the authorization grants")
    missing_dates = sorted(document["date_scope"] - approval["date_scope"])
    if missing_dates:
        raise AuthorizationError(
            f"{label}: the approval in {where} does not cover date(s) {missing_dates!r} "
            "that the authorization grants")
    missing_inputs = sorted(document["input_sha256"] - approval["input_sha256"])
    if missing_inputs:
        raise AuthorizationError(
            f"{label}: the approval in {where} does not cover input digest(s) "
            f"{missing_inputs!r} that the authorization grants")
    cited = approval["authorization_sha256"]
    if cited is not None and cited != document["sha256"]:
        raise AuthorizationError(
            f"{label}: the approval in {where} cites authorization {cited[:16]}… but the "
            f"document is {document['sha256'][:16]}…; approve the exact document in use")


def approval_record(authorization, repo_root=None, purpose: str = "",
                    allow_synthetic_approval: bool = False) -> dict:
    """The auditable provenance tuple for a verified authorization document."""
    document = load_authorization(
        authorization, purpose=purpose, repo_root=repo_root,
        allow_synthetic_approval=allow_synthetic_approval)
    if document is None:
        raise AuthorizationError(f"{purpose or 'approval'}: no authorization document cited")
    return {"authorization_path": document["path"],
            "authorization_sha256": document["sha256"],
            "authorization_id": document["authorization_id"],
            "approved_by": document["approved_by"],
            "approval_source": document["approval_source"],
            "approved_task": document["task"],
            "approved_regions": sorted(document["regions"]),
            "approved_date_scope": sorted(document["date_scope"]),
            "approved_input_sha256": sorted(document["input_sha256"])}


class AuthorizationError(PermissionError):
    """No usable authorization: absent, unreadable, or not binding this read.

    Subclasses ``PermissionError`` on purpose: every guard here is fail-closed, so a
    missing or non-binding authorization is a refusal to read, not a crash.
    """


#: every key an authorization document must carry
AUTHORIZATION_REQUIRED_KEYS = ("authorization_id", "task", "regions", "date_scope",
                               "input_sha256", "approved_by", "approval_source")
#: accepted aliases for the date list, so older drafts keep working
_DATE_SCOPE_KEYS = ("date_scope", "dates", "allowed_dates")
#: test seam only: no repository entry point sets this.  Real entry points use
#: their explicit `allow_synthetic_approval` argument (from --synthetic-smoke).
ALLOW_SYNTHETIC_APPROVAL = False
#: placeholder used by synthetic bundles; it carries no real date and is
#: accepted only so a synthetic run can be bound to a task/region/inputs
SYNTHETIC_DATE = "synthetic"


def _digest_file(path: pathlib.Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_authorization(authorization, purpose: str = "", repo_root=None,
                       allow_synthetic_approval: bool = False) -> Optional[dict]:
    """Read and check an authorization *document*; return its verified binding.

    ``authorization`` must be a path to an existing JSON file.  A bare boolean, a
    look-alike id string, a missing file, non-JSON content, a missing binding key, an
    unparsable date scope or an expired ``valid_until`` all raise.  Returns ``None`` only
    when ``authorization`` is ``None`` (nothing cited).
    """
    label = purpose or "authorization"
    if authorization is None:
        return None
    if isinstance(authorization, bool):
        raise TypeError(
            f"{label}: a bare boolean is not an authorization; cite a path to an "
            "authorization document")
    if isinstance(authorization, Mapping):
        raise TypeError(
            f"{label}: pass the path of the authorization document, not an in-memory "
            "mapping; an unsigned in-process dict cannot be audited")
    if not isinstance(authorization, (str, pathlib.Path, os.PathLike)):
        raise TypeError(
            f"{label}: {authorization!r} is not an authorization document path")
    path = pathlib.Path(str(authorization))
    if not path.is_file():
        raise AuthorizationError(
            f"{label}: authorization document {str(path)!r} does not exist; a reference "
            "string that is not a real file authorizes nothing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AuthorizationError(
            f"{label}: authorization document {path} is unreadable: {exc}") from None
    if not isinstance(payload, Mapping):
        raise AuthorizationError(
            f"{label}: authorization document {path} must be a JSON object")

    date_key = next((key for key in _DATE_SCOPE_KEYS if key in payload), None)
    missing = [key for key in AUTHORIZATION_REQUIRED_KEYS
               if key not in payload and not (key == "date_scope" and date_key)]
    if missing:
        raise AuthorizationError(
            f"{label}: authorization document {path} is missing required key(s) {missing!r}; "
            "an authorization must bind a task, region(s), date scope and input hashes")

    scope = set()
    for value in payload[date_key]:
        if str(value).strip().lower() == SYNTHETIC_DATE:
            scope.add(SYNTHETIC_DATE)             # synthetic placeholder, not a real date
            continue
        scope.add(normalize_date(value))          # malformed entry raises ValueError
    if not scope:
        raise AuthorizationError(
            f"{label}: authorization document {path} has an empty {date_key!r}; it "
            "authorizes no date")

    valid_until = payload.get("valid_until")
    if valid_until is not None:
        expiry = datetime.date.fromisoformat(str(valid_until))
        if datetime.date.today() > expiry:
            raise AuthorizationError(
                f"{label}: authorization document {path} expired on {expiry}")

    regions = payload.get("regions")
    if isinstance(regions, (str, bytes)) or not isinstance(regions, Iterable):
        raise AuthorizationError(
            f"{label}: authorization document {path} must list regions")
    hashes = payload.get("input_sha256")
    if isinstance(hashes, (str, bytes)) or not isinstance(hashes, Iterable):
        raise AuthorizationError(
            f"{label}: authorization document {path} must list input_sha256 digests")

    approved_by = str(payload.get("approved_by", "")).strip()
    if not approved_by:
        raise AuthorizationError(
            f"{label}: authorization document {path} names no approved_by; record who "
            "approved it, not just what it permits")
    pending = dict(payload)
    if "date_scope" not in pending and date_key:
        pending["date_scope"] = payload[date_key]
    approval = resolve_approval_source(payload.get("approval_source"), purpose=label,
                                       repo_root=repo_root,
                                       allow_synthetic_approval=allow_synthetic_approval,
                                       document={"task": str(payload.get("task", "")),
                                                 "regions": {str(r) for r in regions},
                                                 "date_scope": frozenset(scope),
                                                 "input_sha256": {str(v).lower()
                                                                  for v in hashes},
                                                 "sha256": _digest_file(path)})

    return {
        "path": str(path),
        "sha256": _digest_file(path),
        "authorization_id": str(payload["authorization_id"]),
        "task": str(payload["task"]),
        "regions": {str(region) for region in regions},
        "date_scope": frozenset(scope),
        "date_scope_key": date_key,
        "input_sha256": {str(value).lower() for value in hashes},
        "issued_by": str(payload.get("issued_by", "")),
        "approved_by": approved_by,
        "approval_source": approval,
        "valid_until": valid_until,
    }


def verify_authorization(authorization, purpose: str = "", dates=None, region=None,
                         input_sha256s=None, task=None, require_binding: bool = True,
                         repo_root=None, allow_synthetic_approval: bool = False
                         ) -> Optional[dict]:
    """Load an authorization document and prove it covers *this* read.

    ``require_binding`` (default) enforces the V2.4 rule: a cited document must be bound
    to the current **task**, the **region**, the **dates actually requested** and the
    **actual input digests**.  ``purpose`` is only an error label -- it is never compared
    as the task, and a date-only call is refused instead of passing silently.
    """
    document = load_authorization(authorization, purpose=purpose, repo_root=repo_root)
    if document is None:
        return None
    label = purpose or "authorization"

    missing = [name for name, value in (("task", task), ("region", region),
                                        ("dates", dates), ("input_sha256s", input_sha256s))
               if value is None or (hasattr(value, "__len__") and len(value) == 0)]
    if require_binding and missing:
        raise AuthorizationError(
            f"{label}: incomplete binding {missing!r}; an authorization must be checked "
            "against the current task, region, requested dates and the actual input "
            "SHA-256 digests (a purpose label or a bare date list is not a binding)")

    if task is not None and str(task) != document["task"]:
        raise AuthorizationError(
            f"{label}: authorization {document['authorization_id']} is for task "
            f"{document['task']!r}, not {str(task)!r}")
    if region is not None and str(region) not in document["regions"]:
        raise AuthorizationError(
            f"{label}: authorization {document['authorization_id']} covers regions "
            f"{sorted(document['regions'])!r}, not {str(region)!r}")
    if dates is not None:
        placeholders = {str(value).strip().lower() for value in dates} & {SYNTHETIC_DATE}
        requested = sorted({normalize_date(value) for value in dates
                            if str(value).strip().lower() != SYNTHETIC_DATE})
        if placeholders:
            if SYNTHETIC_DATE not in document["date_scope"]:
                raise AuthorizationError(
                    f"{label}: authorization {document['authorization_id']} does not carry "
                    "the synthetic placeholder this run declares")
            requested = sorted(set(requested) | placeholders)
        if not requested:
            raise AuthorizationError(
                f"{label}: no date was named, so the authorization cannot be checked")
        # the scope authorizes *protected* days; ordinary days need no authorization, but
        # the full request is recorded so the read can be audited afterwards
        outside = [value for value in requested
                   if value in protected_dates() and value not in document["date_scope"]]
        if outside:
            raise AuthorizationError(
                f"{label}: authorization {document['authorization_id']} does not cover the "
                f"requested protected date(s) {outside!r} "
                f"(scope {sorted(document['date_scope'])!r})")
        document = dict(document, requested_dates=requested)
    if input_sha256s is not None:
        wanted = {str(value).lower() for value in input_sha256s}
        if not wanted:
            raise AuthorizationError(
                f"{label}: no input digest was given, so the authorization cannot be "
                "bound to the inputs actually read")
        unbound = sorted(wanted - document["input_sha256"])
        if unbound:
            raise AuthorizationError(
                f"{label}: authorization {document['authorization_id']} does not cover "
                f"input digest(s) {unbound!r}; the read is not bound to the authorized "
                "input manifest")
    return document


def validate_authorization(authorization, purpose: str = "", **binding):
    """Backwards-compatible name for :func:`verify_authorization`.

    Kept so existing call sites keep one entry point; the strictness changed in V2.3:
    only an existing authorization document that binds the requested dates/region/inputs
    is accepted.
    """
    return verify_authorization(authorization, purpose=purpose, **binding)


def assert_report_scope(dates, allowed_dates, purpose: str = "", authorization=None,
                        protocol_path=None, task=None, region=None,
                        input_sha256s=None) -> dict:
    """Report-only readers still need a declared date scope.

    ``allowed_dates`` is the explicit, non-empty set of dates the report is allowed to
    read.  Every requested date must be inside it, and any protected date additionally
    requires a verified authorization that covers it -- "this number only goes into a
    CSV" is not by itself a licence to read a locked day.
    """
    label = purpose or "report scope"
    declared = sorted({normalize_date(value) for value in allowed_dates})
    if not declared:
        raise ValueError(f"{label}: allowed_dates must not be empty; declare the report scope")
    requested = sorted({normalize_date(value) for value in dates})
    outside = [value for value in requested if value not in declared]
    if outside:
        raise PermissionError(
            f"{label}: requested date(s) {outside!r} are outside the declared report scope")
    protected_hit = [value for value in requested
                     if value in protected_dates(protocol_path)]
    document = None
    if protected_hit:
        document = verify_authorization(authorization, purpose=label,
                                        dates=protected_hit, region=region,
                                        input_sha256s=input_sha256s, task=task)
        if document is None:
            raise PermissionError(
                f"{label}: protected date(s) {protected_hit!r} need an authorization "
                "document, even for a read-only report")
    return {"declared": declared, "requested": requested, "protected": protected_hit,
            "authorization": document,
            "approval": None if document is None else approval_record(document["path"],
                                                                     purpose=label)}


def _candidate_roots() -> list:
    roots = []
    env = os.environ.get("NO2_REPO_ROOT")
    if env:
        roots.append(pathlib.Path(env))
    here = pathlib.Path(__file__).resolve()
    roots.extend([here.parents[1], here.parents[2], pathlib.Path.cwd()])
    return roots


def _read_protocol(path: pathlib.Path) -> Mapping:
    try:
        payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ProtocolError(f"date protocol {path} is unreadable: {exc}") from None
    except ValueError as exc:
        raise ProtocolError(f"date protocol {path} is not valid JSON: {exc}") from None
    if not isinstance(payload, Mapping):
        raise ProtocolError(f"date protocol {path} must be a JSON object, "
                            f"got {type(payload).__name__}")
    return payload


_MISSING: list = []


def _protocol(protocol_path: Optional[pathlib.Path]) -> Mapping:
    """Read the protocol.

    A file that exists but is damaged raises :class:`ProtocolError`; a file that is
    simply absent falls back to the conservative built-in sets and records the
    fallback in :func:`protocol_source`, so the degradation is auditable instead of
    silent.
    """
    if protocol_path is not None:
        path = pathlib.Path(protocol_path)
        if not path.is_file():
            if str(path) not in _MISSING:
                _MISSING.append(str(path))
            return {}
        return _read_protocol(path)
    for root in _candidate_roots():
        candidate = root / _PROTOCOL_RELPATH
        if candidate.is_file():
            return _read_protocol(candidate)
    return {}


def protocol_source(protocol_path: Optional[pathlib.Path] = None) -> str:
    """Where the protected sets came from: a file path, or why they are the fallback."""
    if protocol_path is not None:
        if str(protocol_path) in _MISSING:
            return f"fallback (missing {protocol_path})"
        return str(protocol_path)
    for root in _candidate_roots():
        candidate = root / _PROTOCOL_RELPATH
        if candidate.is_file():
            return str(candidate)
    return "fallback (no protocol file found)"


def _date_set(payload: Mapping, key: str, fallback: frozenset,
              allow_empty: bool = False, source: str = "protocol") -> frozenset:
    if not payload:
        return frozenset(fallback)
    if key not in payload:
        raise ProtocolError(
            f"date protocol {source} has no {key!r} entry; refusing to guess "
            "(an absent list must not silently disable the guard)")
    values = payload[key]
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ProtocolError(
            f"{key!r} in {source} must be a list of dates, "
            f"got {type(values).__name__}")
    values = list(values)
    if not values:
        if allow_empty:
            return frozenset()
        raise ProtocolError(
            f"{key!r} in {source} is empty; an empty protected set silently "
            "disables the guard -- fill it, or pass allow_empty=True explicitly")
    out = set()
    for value in values:
        try:
            out.add(normalize_date(value))
        except ValueError as exc:
            raise ProtocolError(
                f"{key!r} in {source} contains a malformed entry: {exc}"
            ) from None
    return frozenset(out)


def locked_dates(protocol_path: Optional[pathlib.Path] = None,
                 allow_empty: bool = False) -> frozenset:
    key = ("locked", str(protocol_path), bool(allow_empty))
    if key not in _CACHE:
        _CACHE[key] = _date_set(_protocol(protocol_path), "external_locked_dates",
                                LOCKED_FALLBACK, allow_empty=allow_empty,
                                source=protocol_source(protocol_path))
    return _CACHE[key]


def viewed_dates(protocol_path: Optional[pathlib.Path] = None,
                 allow_empty: bool = False) -> frozenset:
    key = ("viewed", str(protocol_path), bool(allow_empty))
    if key not in _CACHE:
        _CACHE[key] = _date_set(_protocol(protocol_path),
                                "previously_viewed_external_dates", VIEWED_FALLBACK,
                                allow_empty=allow_empty,
                                source=protocol_source(protocol_path))
    return _CACHE[key]


def protected_dates(protocol_path: Optional[pathlib.Path] = None,
                    allow_empty: bool = False) -> frozenset:
    return frozenset(locked_dates(protocol_path, allow_empty=allow_empty)
                     | viewed_dates(protocol_path, allow_empty=allow_empty))


def _subset(dates: Iterable, allowed: frozenset) -> list:
    hit = []
    for value in dates:
        normalized = normalize_date(value)
        if normalized in allowed:
            hit.append(normalized)
    return hit


def is_locked(dates: Iterable, protocol_path: Optional[pathlib.Path] = None) -> list:
    return _subset(dates, locked_dates(protocol_path))


def is_protected(dates: Iterable, protocol_path: Optional[pathlib.Path] = None) -> list:
    return _subset(dates, protected_dates(protocol_path))


def assert_not_locked(dates: Iterable, context: str = "",
                      protocol_path: Optional[pathlib.Path] = None,
                      authorization=None) -> None:
    hit = is_locked(dates, protocol_path)
    if hit:
        verify_authorization(authorization, purpose=context or "assert_not_locked",
                             dates=hit)
    if hit and authorization is None:
        raise PermissionError(
            f"locked date(s) {sorted(set(hit))!r} reached {context or 'this call'}; "
            "selection must exclude them before any case is built"
        )


def assert_not_protected(dates: Iterable, context: str = "",
                         protocol_path: Optional[pathlib.Path] = None,
                         authorization=None) -> None:
    hit = is_protected(dates, protocol_path)
    if hit:
        verify_authorization(authorization, purpose=context or "assert_not_protected",
                             dates=hit)
    if hit and authorization is None:
        locked = set(locked_dates(protocol_path))
        kind = {d: ("locked" if d in locked else "previously_viewed") for d in hit}
        raise PermissionError(
            f"protected date(s) {sorted(set(hit))!r} {kind} reached "
            f"{context or 'this call'}"
        )


def assert_constants_clean(constant: Iterable, context: str = "",
                           protocol_path: Optional[pathlib.Path] = None,
                           authorization=None) -> None:
    """Guard for hard-coded date constants (``DATES`` / ``TARGET_DATES``).

    A literal list bypasses every selection-time guard, so the constant itself is what
    gets checked; call this where the constant is used.
    """
    assert_not_protected(constant, context=f"hard-coded date constant {context or '?'}",
                         protocol_path=protocol_path, authorization=authorization)


def assert_scope_consistent(scope: Mapping, cases: Iterable, context: str = "",
                            protocol_path: Optional[pathlib.Path] = None,
                            expect_no_cases: bool = False,
                            task: Optional[str] = None,
                            region: Optional[str] = None,
                            input_sha256s=None) -> None:
    """Make the manifest's access declarations checkable.

    Fails when
      * a case used a locked date while the scope claims ``locked_dates_accessed`` false;
      * a case belongs to the locked spatial region while ``fenwei_accessed`` is false;
      * the scope claims ``locked_dates_accessed`` true but cites no authorization;
      * the case list is empty and the caller did not say so explicitly -- an empty
        list must not be able to certify a declaration.
    """
    cases = list(cases)
    if not cases and not expect_no_cases:
        raise PermissionError(
            f"{context or 'run'}: empty case list cannot certify the scope declaration; "
            "pass expect_no_cases=True if the run genuinely produced no cases"
        )

    used, fenwei = [], []
    for case in cases:
        if isinstance(case, Mapping):
            values = (case.get("date"), case.get("donor_date"))
            region = str(case.get("region", ""))
        else:
            entry = list(case)
            values = tuple(entry[:2])
            region = str(entry[2]) if len(entry) > 2 else ""
        for value in values:
            if value is not None:
                used.extend(is_locked([value], protocol_path))
        if region == LOCKED_SPATIAL_REGION:
            fenwei.append(region)

    if scope.get("locked_dates_authorized") is True:
        raise TypeError(
            f"{context or 'run'}: locked_dates_authorized=True is a self-declaration and "
            "cannot authorize anything; cite an authorization document with "
            "'authorization': <path>")
    seen_regions = sorted({str(case.get("region", "")) for case in cases
                           if isinstance(case, Mapping) and case.get("region")})
    if not used and not fenwei:
        # nothing protected is touched: there is no binding to check
        return
    if region is None:
        if len(seen_regions) == 1:
            region = seen_regions[0]
        elif seen_regions:
            raise AuthorizationError(
                f"{context or 'run'}: the cases span regions {seen_regions!r}; declare one "
                "region (or check each authorization) so the binding is unambiguous")
        elif fenwei:
            region = LOCKED_SPATIAL_REGION
        else:
            raise AuthorizationError(
                f"{context or 'run'}: the cases declare no region, so the authorization "
                "cannot be checked against one; pass region=<region> explicitly")
    document = verify_authorization(
        scope.get("authorization") or scope.get("authorization_reference"),
        purpose=f"{context or 'run'} scope authorization",
        dates=sorted(set(used)) or None,
        region=region,
        input_sha256s=input_sha256s,
        task=task)
    reference = document
    if not scope.get("locked_dates_accessed") and used:
        raise PermissionError(
            f"{context or 'run'}: scope declares locked_dates_accessed=False but the run "
            f"used locked date(s) {sorted(set(used))!r}; fix the selection or the declaration"
        )
    if used and document is None:
        raise PermissionError(
            f"{context or 'run'}: locked_dates_accessed=True without an authorization "
            f"reference; cites {sorted(set(used))!r} but nothing authorizes it"
        )
    if fenwei and not scope.get("fenwei_accessed"):
        raise PermissionError(
            f"{context or 'run'}: cases touch the locked spatial region "
            f"{LOCKED_SPATIAL_REGION!r} while fenwei_accessed=False"
        )

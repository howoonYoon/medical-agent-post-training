"""Bounded read-only queries over the prepared patient index."""

import base64
import hashlib
import hmac
import json
import secrets

from medagent.data.source import fields, items
from medagent.fhir.parser import instant_sort_key, normalize_date


TOOL_TYPES = {"search_patients": "Patient", "search_observations": "Observation", "search_conditions": "Condition",
              "search_medication_requests": "MedicationRequest", "search_encounters": "Encounter"}
DATE_KEYS = {"Observation": ("effectiveDateTime", "effectiveInstant", "effectivePeriod.start"),
             "Condition": ("onsetDateTime", "onsetPeriod.start", "recordedDate"),
             "MedicationRequest": ("authoredOn",), "Encounter": ("period.start",)}


def _schema(name, description, strings, *, required=(), paging=False, sort=False):
    properties = {field: {"type": "string", "minLength": 1} for field in strings.split()}
    if paging:
        properties.update(count={"type": "integer", "minimum": 1, "maximum": 100, "default": 20}, cursor={"type": "string", "minLength": 1})
    if sort:
        properties["sort"] = {"type": "string", "enum": ["date", "-date"], "default": "-date"}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(required), "additionalProperties": False}}}


TOOL_SCHEMAS = [
    _schema("search_patients", "Find patients by exact ID or case-insensitive exact name. Multiple matches require clarification.", "name patient_id"),
    _schema("search_observations", "Find observation records. Filter by coding and inclusive date bounds. Follow next_cursor if the task requires all records.", "patient_id code system start_date end_date", required=("patient_id",), paging=True, sort=True),
    _schema("search_conditions", "List recorded conditions, optionally filtered by clinical status and coding.", "patient_id status code system", required=("patient_id",), paging=True),
    _schema("search_medication_requests", "List medication requests by status and coding. Active describes the record status.", "patient_id status code system", required=("patient_id",), paging=True),
    _schema("search_encounters", "Find encounters by inclusive start-date bounds, most recent first.", "patient_id start_date end_date", required=("patient_id",), paging=True),
]
PARAMETERS = {item["function"]["name"]: item["function"]["parameters"] for item in TOOL_SCHEMAS}


def response(records=(), *, cursor=None, error=None, retryable=False):
    return {"status": "error" if error else "ok", "records": list(records), "complete": not (cursor or error),
            "next_cursor": cursor, "error_code": error, "retryable": retryable}


def query_stamp(record):
    dates = record["dates"]
    return next((dates[key] for key in DATE_KEYS.get(record["resource_type"], ()) if key in dates), None)


def _date_key(value):
    return instant_sort_key(value) if value and value.endswith("Z") else (value or "", "")


def _names(resource):
    for item in items(resource.get("name")):
        name = fields(item)
        text = name.get("text")
        if isinstance(text, str) and text.strip():
            yield text.strip()
        else:
            yield " ".join(part for part in [*items(name.get("given")), name.get("family")] if isinstance(part, str) and part).strip()


def _status(record):
    raw = record["resource"]
    if record["resource_type"] == "Condition":
        return [fields(coding).get("code") for coding in items(fields(raw.get("clinicalStatus")).get("coding"))]
    return [raw.get("status")]


def _codings(codings):
    return [{key: coding[key] for key in ("system", "code") if key in coding} for coding in items(codings) if isinstance(coding, dict)]


def _compact_value(value):
    if value and value["type"] == "valueCodeableConcept":
        concept = value["value"]
        return {"type": value["type"], "value": {"coding": _codings(concept.get("coding", [])), **({"text": concept["text"]} if "text" in concept else {})}}
    if value and value["type"] == "valueQuantity":
        quantity = value["value"]
        return {"type": value["type"], "value": {key: quantity[key] for key in ("value", "unit", "system", "code", "comparator") if key in quantity}}
    return value


def _project(record):
    result = {"id": record["id"]}
    kind = record["resource_type"]
    if kind == "Patient":
        return {**result, "name": next((name for name in _names(record["resource"]) if name), None)}
    result.update(date=query_stamp(record), codings=_codings(record["codings"]))
    if kind == "Observation":
        result.update(value=_compact_value(record["value"]), components=[{"codings": _codings(part["codings"]), "value": _compact_value(part["value"])} for part in record["components"]])
    else:
        result["status"] = next(iter(_status(record)), None)
    return result


def valid_arguments(name, arguments):
    if not isinstance(name, str) or name not in PARAMETERS or not isinstance(arguments, dict):
        return False
    schema = PARAMETERS[name]
    if arguments.keys() - schema["properties"].keys() or not set(schema["required"]).issubset(arguments):
        return False
    for key, value in arguments.items():
        spec = schema["properties"][key]
        if spec["type"] == "integer":
            if type(value) is not int or not spec["minimum"] <= value <= spec["maximum"]:
                return False
        elif not isinstance(value, str) or not value.strip() or ("enum" in spec and value not in spec["enum"]):
            return False
    return bool(arguments) or name != "search_patients"


def paging_arguments(name, arguments):
    return {"count": 20, **({"sort": "-date"} if name == "search_observations" else {}), **arguments}


class FhirTools:
    def __init__(self, index, *, as_of=None, patient_ids=None, cursor_secret=None):
        self.index = index
        self.as_of = normalize_date(as_of) if as_of is not None else index.as_of
        self.patient_ids = frozenset(index.patient_ids if patient_ids is None else patient_ids)
        self._secret = cursor_secret if cursor_secret is not None else secrets.token_bytes(32)

    def _cursor(self, name, args, offset):
        body = str(offset)
        payload = json.dumps([name, args, self.as_of, body], sort_keys=True, separators=(",", ":")).encode()
        signature = base64.urlsafe_b64encode(hmac.digest(self._secret, payload, "sha256")).decode().rstrip("=")
        return f"{body}.{signature}"

    def call(self, name, arguments, *, page_limit=None):
        if not isinstance(name, str) or name not in PARAMETERS:
            return response(error="UNKNOWN_TOOL")
        if not valid_arguments(name, arguments):
            return response(error="INVALID_ARGUMENTS")
        if name == "search_patients":
            return self._patients(arguments)

        args = paging_arguments(name, arguments)
        cursor = args.pop("cursor", None)
        offset = 0
        try:
            start = normalize_date(args["start_date"]) if "start_date" in args else None
            end = normalize_date(args["end_date"]) if "end_date" in args else None
            if any(bound and not bound.endswith("Z") and len(bound) != 10 for bound in (start, end)) or (start and end and _date_key(start) > _date_key(end)):
                raise ValueError("invalid range")
        except (ValueError, OverflowError):
            return response(error="INVALID_ARGUMENTS")
        if cursor is not None:
            prefix, _, signature = cursor.partition(".")
            if not (prefix.isascii() and prefix.isdecimal() and 0 < len(prefix) <= 9 and signature.isascii() and
                    hmac.compare_digest(cursor, self._cursor(name, args, int(prefix)))):
                return response(error="INVALID_CURSOR")
            offset = int(prefix)
        patient_id = args["patient_id"]
        if patient_id not in self.patient_ids or self.index.get_patient(patient_id) is None:
            return response(error="PATIENT_NOT_FOUND")
        rows = []
        for record in self.index.get_resources(patient_id, TOOL_TYPES[name]):
            stamp = query_stamp(record)
            if stamp and self.as_of and _date_key(stamp) > _date_key(self.as_of if self.as_of.endswith("Z") else self.as_of + "T23:59:59.999999999Z"):
                continue
            if start and (not stamp or _date_key(stamp[:10] if len(start) == 10 else stamp) < _date_key(start)):
                continue
            if end and (not stamp or _date_key(stamp[:10] if len(end) == 10 else stamp) > _date_key(end)):
                continue
            if "status" in args and args["status"] not in _status(record):
                continue
            if any(key in args for key in ("system", "code")) and not any(
                all(coding.get(key) == args[key] for key in ("system", "code") if key in args) for coding in record["codings"]
            ):
                continue
            rows.append(record)
        rows.sort(key=lambda item: item["id"])
        rows.sort(key=lambda item: _date_key(query_stamp(item)), reverse=args.get("sort", "-date") == "-date")
        count = min(args["count"], page_limit) if page_limit is not None else args["count"]
        end_offset = offset + count
        next_cursor = self._cursor(name, args, end_offset) if end_offset < len(rows) else None
        return response((_project(row) for row in rows[offset:end_offset]), cursor=next_cursor)

    def _patients(self, args):
        ids = (args["patient_id"],) if "patient_id" in args else sorted(self.patient_ids)
        matches = []
        for patient_id in ids:
            if patient_id not in self.patient_ids:
                continue
            patient = self.index.get_patient(patient_id)
            if patient and ("name" not in args or args["name"].strip().casefold() in (value.casefold() for value in _names(patient["resource"]) if value)):
                matches.append(_project(patient))
        if len(matches) > 1:
            return response(error="AMBIGUOUS_PATIENT")
        return response(matches)

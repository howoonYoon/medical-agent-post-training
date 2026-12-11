"""Compute gold results directly from parsed records' original FHIR fields."""

from medagent.data.source import fields, items
from medagent.fhir.parser import instant_sort_key, normalize_date


def _pairs(coding):
    return [{k: item[k] for k in ("system", "code") if k in item} for item in items(coding) if isinstance(item, dict)]


def _value(raw):
    for field in ("valueQuantity", "valueCodeableConcept", "valueString"):
        if field in raw:
            value = raw[field]
            if value is None:
                return None
            if field == "valueCodeableConcept":
                value = {"coding": _pairs(value.get("coding", [])), **{key: value[key] for key in ("text",) if key in value}}
            elif field == "valueQuantity":
                value = {key: item for key, item in value.items() if key in {"value", "unit", "system", "code", "comparator"}}
            return {"type": field, "value": value}
    return None


def _time(value):
    return instant_sort_key(value) if value and value.endswith("Z") else (value or "", "")


def _row(record):
    raw = record["resource"]
    kind = raw["resourceType"]
    codes = fields(raw.get("code")).get("coding")
    statuses = [raw.get("status")]
    if kind == "Observation":
        dates = (raw.get("effectiveDateTime"), raw.get("effectiveInstant"), fields(raw.get("effectivePeriod")).get("start"))
    elif kind == "Condition":
        dates = (raw.get("onsetDateTime"), fields(raw.get("onsetPeriod")).get("start"), raw.get("recordedDate"))
        statuses = [fields(item).get("code") for item in items(fields(raw.get("clinicalStatus")).get("coding"))]
    elif kind == "MedicationRequest":
        dates = (raw.get("authoredOn"),)
        codes = fields(raw.get("medicationCodeableConcept")).get("coding")
    else:
        dates = (fields(raw.get("period")).get("start"),)
        codes = [coding for item in items(raw.get("type")) for coding in items(fields(item).get("coding"))]
    stamp = next((normalize_date(value) for value in dates if value is not None), None)
    row = {"id": raw["id"], "date": stamp, "codings": _pairs(codes)}
    if kind == "Observation":
        row.update(value=_value(raw), components=[{"codings": _pairs(fields(fields(item).get("code")).get("coding")), "value": _value(fields(item))} for item in items(raw.get("component"))])
    else:
        row["status"] = statuses[0] if statuses else None
    return row, statuses


def _patient_names(raw):
    names = []
    for item in items(raw.get("name")):
        name = fields(item)
        label = name.get("text")
        if not isinstance(label, str) or not label.strip():
            parts = [*items(name.get("given")), name.get("family")]
            label = " ".join(part for part in parts if isinstance(part, str) and part)
        names.append(label.strip())
    return names


class Oracle:
    def __init__(self, index):
        self.index = index

    def select(self, tool, args, *, as_of, patient_ids, removed=()):
        """Return full eligible rows and an ambiguity flag without tool execution."""
        if tool == "search_patients":
            matches = []
            for key in (args["patient_id"],) if "patient_id" in args else sorted(patient_ids):
                patient = self.index.get_patient(key) if key in patient_ids else None
                if patient is None or ("Patient", key) in removed:
                    continue
                names = [name for name in _patient_names(patient["resource"]) if name]
                if "name" not in args or any(args["name"].strip().casefold() == name.casefold() for name in names):
                    matches.append({"id": patient["resource"]["id"], "name": names[0] if names else None})
            return ([], True) if len(matches) > 1 else (matches, False)
        kind = {"search_observations": "Observation", "search_conditions": "Condition",
                "search_medication_requests": "MedicationRequest", "search_encounters": "Encounter"}[tool]
        if args["patient_id"] not in patient_ids:
            return [], False
        start = normalize_date(args["start_date"]) if "start_date" in args else None
        end = normalize_date(args["end_date"]) if "end_date" in args else None
        rows = []
        cutoff = as_of + "T23:59:59.999999999Z" if as_of and len(as_of) == 10 else as_of
        for record in self.index.get_resources(args["patient_id"], kind):
            raw_id = record["resource"]["id"]
            if (kind, raw_id) in removed:
                continue
            row, statuses = _row(record)
            stamp = row["date"]
            if cutoff and stamp and _time(stamp) > _time(cutoff):
                continue
            if any(bound and not stamp for bound in (start, end)):
                continue
            if start and _time(stamp[:10] if len(start) == 10 else stamp) < _time(start):
                continue
            if end and _time(stamp[:10] if len(end) == 10 else stamp) > _time(end):
                continue
            if "status" in args and args["status"] not in statuses:
                continue
            selectors = {key: args[key] for key in ("code", "system") if key in args}
            if selectors and not any(selectors.items() <= coding.items() for coding in row["codings"]):
                continue
            rows.append(row)
        if args.get("sort") == "date":
            rows.sort(key=lambda row: (_time(row["date"]), row["id"]))
        else:
            rows.sort(key=lambda row: row["id"])
            rows.sort(key=lambda row: _time(row["date"]), reverse=True)
        return rows, False

    def verify_page(self, records, expected, offset):
        if records != expected[offset:offset + len(records)]:
            raise ValueError("tool records disagree with independent oracle")

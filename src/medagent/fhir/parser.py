"""Patient linkage and normalized views for the five supported FHIR R4 resources."""

from collections import defaultdict
from datetime import date, datetime, timezone
import re
from urllib.parse import urlsplit

from medagent.data.source import CODING_FIELDS, fields, items


RESOURCE_TYPES = ("Patient", "Observation", "Condition", "MedicationRequest", "Encounter")
FHIR_ID = r"[A-Za-z0-9.\-]{1,64}"
PATIENT_REFERENCE = re.compile(rf"(?:^|/)Patient/(?P<id>{FHIR_ID})(?:/_history/(?P<version>{FHIR_ID}))?$")
REST_IDENTITY = re.compile(rf"/[A-Z][A-Za-z]+/{FHIR_ID}(?:/_history/{FHIR_ID})?$")
INSTANT = re.compile(r"(?P<seconds>\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?P<fraction>\.\d+)?(?P<zone>Z|[+-](?:0\d|1[0-3]):[0-5]\d|[+-]14:00)")
OBSERVATION_VALUES = {"valueQuantity": dict, "valueCodeableConcept": dict, "valueString": str}
DATE_FIELDS = {
    "Patient": ("birthDate", "deceasedDateTime"),
    "Observation": ("issued", "effectiveDateTime", "effectiveInstant", "effectivePeriod.start", "effectivePeriod.end"),
    "Condition": ("onsetDateTime", "onsetPeriod.start", "onsetPeriod.end", "abatementDateTime", "abatementPeriod.start", "abatementPeriod.end", "recordedDate"),
    "MedicationRequest": ("authoredOn",),
    "Encounter": ("period.start", "period.end"),
}


def resource_id(resource):
    value = resource.get("id")
    return value if isinstance(value, str) and re.fullmatch(FHIR_ID, value) else None


def absolute_rest_url(value):
    if not isinstance(value, str) or not value.startswith(("http://", "https://")):
        return None
    try:
        url = urlsplit(value)
    except ValueError:
        return None
    if url.netloc and not url.query and not url.fragment:
        return url
    return None


def aliases_for(entries, *, absolute_only=False):
    """Keep all occurrences so a colliding fullUrl cannot silently choose a target."""
    aliases = defaultdict(list)
    for entry in entries:
        full_url = entry.get("fullUrl")
        if not isinstance(full_url, str) or not full_url or (absolute_only and not absolute_rest_url(full_url)):
            continue
        resource = entry["resource"]
        aliases[full_url].append((resource["resourceType"], resource_id(resource), fields(resource.get("meta")).get("versionId")))
    return aliases


def resolve_patient(reference, source_url, bundle_aliases, absolute_aliases, patients):
    """Resolve a literal subject reference entirely against the local corpus."""
    if not isinstance(reference, str) or not reference:
        return None, "missing_literal_reference"
    literal_patient_id = None
    if reference.startswith("urn:"):
        candidates = bundle_aliases.get(reference, [])
    else:
        absolute = absolute_rest_url(reference)
        match = PATIENT_REFERENCE.search(absolute.path if absolute else reference)
        literal_patient_id = match["id"] if match else None
        version = match["version"] if match else None
        base = reference.rsplit("/_history/", 1)[0] if version else reference
        if absolute:
            key = base
        elif match and match.start() == 0 and base.startswith("Patient/"):
            source = absolute_rest_url(source_url)
            suffix = REST_IDENTITY.search(source.path) if source else None
            key = f"{source.scheme}://{source.netloc}{source.path[:suffix.start()]}/{base}" if suffix else base
        else:
            return None, "unsupported_reference_form"
        if key in bundle_aliases or key in absolute_aliases:
            candidates = bundle_aliases.get(key) or absolute_aliases[key]
            if version:
                candidates = [candidate for candidate in candidates if candidate[2] == version]
        elif key.startswith("Patient/") and match["id"] in patients and (not version or patients[match["id"]] == version):
            candidates = [("Patient", match["id"], patients[match["id"]])]
        else:
            candidates = []
    if len(candidates) != 1:
        return None, "ambiguous_full_url" if candidates else "target_not_found"
    kind, patient_id, _ = candidates[0]
    if kind != "Patient":
        return None, "target_is_not_patient"
    if patient_id not in patients:
        return None, "patient_missing_or_duplicate_id"
    if literal_patient_id is not None and literal_patient_id != patient_id:
        return None, "patient_id_url_mismatch"
    return patient_id, None


def normalize_date(value, *, instant=False):
    """Convert FHIR timestamps to UTC and preserve date-only precision."""
    if isinstance(value, str):
        match = INSTANT.fullmatch(value)
        if match:
            zone = "+00:00" if match["zone"] == "Z" else match["zone"]
            utc = datetime.fromisoformat(match["seconds"] + zone).astimezone(timezone.utc)
            fraction = (match["fraction"] or "").rstrip("0").rstrip(".")
            return utc.isoformat(timespec="seconds").removesuffix("+00:00") + fraction + "Z"
        if not instant and re.fullmatch(r"\d{4}(?:-\d\d(?:-\d\d)?)?", value):
            date.fromisoformat(value + {4: "-01-01", 7: "-01", 10: ""}[len(value)])
            return value
    raise ValueError("invalid FHIR date or timestamp")


def instant_sort_key(value):
    seconds, _, fraction = value.removesuffix("Z").partition(".")
    return seconds, fraction


def _codings(concepts):
    return [coding for concept in concepts for coding in items(fields(concept).get("coding")) if isinstance(coding, dict)]


def _choice(resource, prefix, issue, path=""):
    values = [(key, value) for key, value in resource.items() if key.startswith(prefix) and key[len(prefix):len(prefix) + 1].isupper() and value is not None]
    if len(values) > 1:
        issue("multiple_choice_values", field=path + prefix + "[x]")
    return values[0] if len(values) == 1 else (None, None)


def _observation_value(resource, issue, path=""):
    key, value = _choice(resource, "value", issue, path)
    if key is None:
        return None
    value_type = OBSERVATION_VALUES.get(key)
    if value_type is None:
        issue("unsupported_observation_value_type", field=path + key)
    elif not isinstance(value, value_type):
        issue("invalid_observation_value", field=path + key)
    else:
        return {"type": key, "value": value}
    return None


def parse_resource(entry, patient_id, split, issue):
    """Build a normalized record with the original, unmodified resource alongside it."""
    resource = entry["resource"]
    kind = resource["resourceType"]
    dates = {}

    def add_date(path, value):
        if value is None:
            return
        try:
            dates[path] = normalize_date(value, instant=path in {"issued", "effectiveInstant"})
        except (ValueError, OverflowError):
            issue("invalid_date", field=path)

    for path in DATE_FIELDS[kind]:
        key, _, child = path.partition(".")
        value = resource.get(key)
        add_date(path, fields(value).get(child) if child else value)

    concepts = resource.get(CODING_FIELDS.get(kind, ""))
    record = {
        "resource_type": kind,
        "id": resource_id(resource),
        "patient_id": patient_id,
        "split": split,
        "full_url": entry.get("fullUrl"),
        "codings": _codings(items(concepts) if kind == "Encounter" else [concepts]),
        "dates": dates,
        "resource": resource,
    }
    if kind == "Observation":
        effective, value = _choice(resource, "effective", issue)
        if effective in {"effectiveDateTime", "effectiveInstant"}:
            value = dates.get(effective)
        elif effective == "effectivePeriod":
            value = {bound: dates[f"{effective}.{bound}"] for bound in ("start", "end") if f"{effective}.{bound}" in dates}
        elif effective == "effectiveTiming":
            for index, event in enumerate(items(fields(value).get("event"))):
                add_date(f"effectiveTiming.event[{index}]", event)
            value = {"event": [stamp for key, stamp in dates.items() if key.startswith("effectiveTiming.event[")]}
        elif effective:
            issue("unsupported_observation_effective_type", field=effective)
            value = None
        record["effective"] = {"type": effective, "value": value} if effective else None
        record["value"] = _observation_value(resource, issue)
        record["components"] = [
            {
                "codings": _codings([fields(component).get("code")]),
                "value": _observation_value(fields(component), issue, f"component[{index}]."),
            }
            for index, component in enumerate(items(resource.get("component")))
        ]
    return record

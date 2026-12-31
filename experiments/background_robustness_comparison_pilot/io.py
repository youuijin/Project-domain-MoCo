"""Pilot 5 CSV and JSON helpers."""
import csv
import json

from .common import OUT


def write(name,rows):
    rows=list(rows)
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read(name):
    path=OUT/name
    if not path.exists():
        return []
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")

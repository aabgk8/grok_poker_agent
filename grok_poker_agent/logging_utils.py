from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def write_jsonl(records: Iterable[object], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            if hasattr(record, "to_dict"):
                payload = record.to_dict()
            else:
                payload = record
            handle.write(json.dumps(payload))
            handle.write("\n")
    return path

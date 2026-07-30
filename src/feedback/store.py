from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any


class JsonlFeedbackStore:
    def __init__(self, path: Path) -> None:
        self.path, self.lock = path, Lock()

    def append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

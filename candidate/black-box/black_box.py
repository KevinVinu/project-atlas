"""
PROJECT ATLAS — Engineering Black Box Python CLI & Module (Level 2)

Reads and updates `candidate/black-box/handover.json` atomically so Python controllers,
engineers, and fresh AI sessions share the exact same persistent shift handover state
as `candidate/black-box/store.js`.

Usage:
  python candidate/black-box/black_box.py summary
  python candidate/black-box/black_box.py query --status verified
  python candidate/black-box/black_box.py query --text speedScale
  python candidate/black-box/black_box.py validate
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BLACK_BOX_DIR = Path(__file__).resolve().parent
STORE_PATH = BLACK_BOX_DIR / "handover.json"
BACKUP_PATH = BLACK_BOX_DIR / "handover.backup.json"
VALID_STATUSES = {"verified", "outdated", "contradicted", "open"}


def _default_store() -> Dict[str, Any]:
    return {
        "schemaVersion": 1,
        "workcell": "ATLAS-6R Cell 04",
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "shiftHandover": {
            "fromShift": "Unknown",
            "robotState": {},
            "taskProgress": {"openTasks": []},
            "keyFiles": [],
        },
        "entries": [],
    }


def _is_valid(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and isinstance(data.get("entries"), list)
        and isinstance(data.get("shiftHandover"), dict)
    )


def load_store(store_path: Path = STORE_PATH) -> Dict[str, Any]:
    """Load Black Box store with safe recovery from backup if primary JSON is corrupted."""
    for candidate in (store_path, store_path.with_suffix(".backup.json") if store_path != STORE_PATH else BACKUP_PATH):
        if candidate.exists():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if _is_valid(data):
                    return data
            except (json.JSONDecodeError, OSError):
                continue
    return _default_store()


def save_store_atomic(data: Dict[str, Any], store_path: Path = STORE_PATH) -> None:
    """Persist Black Box store atomically via temp file + os.replace with backup."""
    data["updatedAt"] = datetime.now(timezone.utc).isoformat()
    store_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path = BACKUP_PATH if store_path == STORE_PATH else store_path.with_suffix(".backup.json")
    if store_path.exists():
        try:
            shutil.copy2(store_path, backup_path)
        except OSError:
            pass
    tmp_path = store_path.with_suffix(f".{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, store_path)


def upsert_entry(entry: Dict[str, Any], store_path: Path = STORE_PATH) -> Dict[str, Any]:
    if not entry.get("title") or not entry.get("summary"):
        raise ValueError("Entry requires 'title' and 'summary'")
    data = load_store(store_path)
    status = entry.get("status", "open")
    if status not in VALID_STATUSES:
        status = "open"
    eid = entry.get("id") or f"BB-{len(data['entries']) + 1:03d}"
    norm = {
        "id": eid,
        "status": status,
        "category": entry.get("category", "general"),
        "title": str(entry["title"]),
        "summary": str(entry["summary"]),
        "citations": [str(c) for c in entry.get("citations", [])],
        "tags": [str(t) for t in entry.get("tags", [])],
        "updatedAt": datetime.now(timezone.utc).isoformat(),
    }
    if entry.get("supersededBy"):
        norm["supersededBy"] = str(entry["supersededBy"])
    for idx, existing in enumerate(data["entries"]):
        if existing.get("id") == eid:
            data["entries"][idx] = norm
            break
    else:
        data["entries"].append(norm)
    save_store_atomic(data, store_path)
    return norm


def query_entries(
    status: Optional[str] = None,
    text: Optional[str] = None,
    store_path: Path = STORE_PATH,
) -> List[Dict[str, Any]]:
    data = load_store(store_path)
    out = []
    q_text = (text or "").lower().strip()
    for e in data["entries"]:
        if status and str(e.get("status", "")).lower() != status.lower():
            continue
        if q_text:
            hay = " ".join(
                [
                    str(e.get("id", "")),
                    str(e.get("title", "")),
                    str(e.get("summary", "")),
                    " ".join(e.get("citations", [])),
                    " ".join(e.get("tags", [])),
                ]
            ).lower()
            if q_text not in hay:
                continue
        out.append(e)
    return out


def format_summary(data: Dict[str, Any]) -> str:
    sh = data.get("shiftHandover", {})
    verified = [e for e in data["entries"] if e.get("status") == "verified"]
    bad = [e for e in data["entries"] if e.get("status") in ("outdated", "contradicted")]
    lines = [
        f"=== ATLAS BLACK BOX HANDOVER ({data.get('workcell')}) ===",
        f"Updated: {data.get('updatedAt')}",
        f"Runner : {sh.get('activeRunner', {}).get('target', 'unknown')}",
        "",
        f"VERIFIED FACTS ({len(verified)}):",
    ]
    for e in verified:
        lines.append(f"  [{e['id']}] {e['title']} (cite: {', '.join(e.get('citations', []))})")
    lines.append("")
    lines.append(f"OUTDATED / CONTRADICTED CLAIMS ({len(bad)}) — DO NOT REPEAT:")
    for e in bad:
        sup = f" -> see {e['supersededBy']}" if e.get("supersededBy") else ""
        lines.append(f"  [{e['id']}][{e['status'].upper()}] {e['title']}{sup}")
    open_tasks = sh.get("taskProgress", {}).get("openTasks", [])
    if open_tasks:
        lines.append("")
        lines.append("NEXT ACTIONS:")
        for t in open_tasks:
            lines.append(f"  - {t}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="ATLAS Engineering Black Box CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("summary", help="Print shift handover summary")
    sub.add_parser("validate", help="Validate handover.json structure and integrity")
    qp = sub.add_parser("query", help="Query Black Box entries")
    qp.add_argument("--status", choices=sorted(VALID_STATUSES))
    qp.add_argument("--text", default="")
    args = parser.parse_args()

    if args.cmd == "summary":
        print(format_summary(load_store()))
        return 0
    if args.cmd == "query":
        matches = query_entries(status=args.status, text=args.text)
        print(json.dumps(matches, indent=2))
        return 0
    if args.cmd == "validate":
        data = load_store()
        verified = [e for e in data["entries"] if e.get("status") == "verified"]
        bad = [e for e in data["entries"] if e.get("status") in ("outdated", "contradicted")]
        ok = bool(verified and bad and all(e.get("citations") for e in data["entries"]))
        print(json.dumps({"ok": ok, "verified": len(verified), "outdatedOrContradicted": len(bad)}))
        return 0 if ok else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())

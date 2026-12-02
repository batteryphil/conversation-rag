"""Git-diffable JSONL canon export, schema + secret validation, and idempotent import.

Inspired by Keutonim/Synapse (MIT, ``graph/*.jsonl`` + ``loader/validate.py``).
Lets users back up, review in pull requests, or seed ``gbrain`` living memory from
human-readable JSONL files while keeping WAL SQLite as the zero-daemon live store.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from conv_rag.gbrain import (
    GBrainStore,
    _VALID_CATEGORIES,
    _VALID_ENTITY_TYPES,
    _VALID_TRUST_TIERS,
    normalize_key,
    normalize_slug,
)
from conv_rag.security import load_deny_list, scan_object


def _read_jsonl(path: Path) -> List[Tuple[int, Dict[str, Any]]]:
    rows: List[Tuple[int, Dict[str, Any]]] = []
    if not path.is_file():
        return rows
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{line_no}: invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path.name}:{line_no}: expected JSON object")
        rows.append((line_no, obj))
    return rows


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def export_canon(
    gbrain: GBrainStore,
    output_dir: Path,
    *,
    include_history: bool = False,
) -> Dict[str, Any]:
    """Export living gbrain entities, active facts, and links to sorted, git-diffable JSONL."""
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    con = gbrain._connect()
    try:
        entities = [
            {
                "entity": str(r["entity"]),
                "display_name": str(r["display_name"]),
                "entity_type": str(r["entity_type"]),
                "summary": str(r["summary"]),
                "status": str(r["status"]),
            }
            for r in con.execute(
                """
                SELECT entity, display_name, entity_type, summary, status
                FROM gbrain_entities
                ORDER BY entity ASC
                """
            ).fetchall()
        ]
        facts = [
            {
                "entity": str(r["entity"]),
                "key": str(r["key"]),
                "content": str(r["content"]),
                "category": str(r["category"]),
                "provenance": str(r["provenance"]),
                "trust_tier": str(r["trust_tier"]),
            }
            for r in con.execute(
                """
                SELECT entity, key, content, category, provenance, trust_tier
                FROM gbrain_facts
                WHERE is_active = 1
                ORDER BY entity ASC, key ASC
                """
            ).fetchall()
        ]
        links = [
            {
                "source_entity": str(r["source_entity"]),
                "relationship": str(r["relationship"]),
                "target_entity": str(r["target_entity"]),
                "note": str(r["note"]),
            }
            for r in con.execute(
                """
                SELECT source_entity, relationship, target_entity, note
                FROM gbrain_links
                ORDER BY source_entity ASC, relationship ASC, target_entity ASC
                """
            ).fetchall()
        ]
        history: List[Dict[str, Any]] = []
        if include_history:
            history = [
                {
                    "entity": str(r["entity"]),
                    "key": str(r["key"]),
                    "content": str(r["content"]),
                    "category": str(r["category"]),
                    "provenance": str(r["provenance"]),
                    "trust_tier": str(r["trust_tier"]),
                    "valid_from": str(r["valid_from"]),
                    "valid_to": str(r["valid_to"]),
                    "reason": str(r["reason"]),
                }
                for r in con.execute(
                    """
                    SELECT entity, key, content, category, provenance, trust_tier,
                           valid_from, valid_to, reason
                    FROM gbrain_fact_history
                    ORDER BY valid_to ASC, entity ASC, key ASC
                    """
                ).fetchall()
            ]
    finally:
        con.close()

    _write_jsonl(out_dir / "entities.jsonl", entities)
    _write_jsonl(out_dir / "facts.jsonl", facts)
    _write_jsonl(out_dir / "links.jsonl", links)
    if include_history:
        _write_jsonl(out_dir / "history.jsonl", history)

    return {
        "status": "exported",
        "output_dir": str(out_dir),
        "counts": {
            "entities": len(entities),
            "facts": len(facts),
            "links": len(links),
            "history": len(history),
        },
    }


def validate_canon(
    canon_dir: Path,
    *,
    deny_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate schema, entity references, duplicates, and secret-leak rules for a JSONL canon dir."""
    root = Path(canon_dir).expanduser()
    counts = {"entities": 0, "facts": 0, "links": 0}
    problems: List[str] = []

    if not root.is_dir():
        return {
            "ok": False,
            "canon_dir": str(root),
            "counts": counts,
            "problems": [f"canon directory not found: {root}"],
        }

    ent_file = root / "entities.jsonl"
    fact_file = root / "facts.jsonl"
    link_file = root / "links.jsonl"
    hist_file = root / "history.jsonl"

    present = [p for p in (ent_file, fact_file, link_file, hist_file) if p.is_file()]
    if not present:
        return {
            "ok": False,
            "canon_dir": str(root),
            "counts": counts,
            "problems": ["no JSONL canon files found (expected entities.jsonl / facts.jsonl / links.jsonl)"],
        }

    deny = load_deny_list(deny_file)

    entities: List[Tuple[int, Dict[str, Any]]] = []
    facts: List[Tuple[int, Dict[str, Any]]] = []
    links: List[Tuple[int, Dict[str, Any]]] = []

    for p in present:
        try:
            loaded = _read_jsonl(p)
        except ValueError as exc:
            problems.append(str(exc))
            continue

        for line_no, obj in loaded:
            for finding in scan_object(obj, path=f"{p.name}:{line_no}", deny_literals=deny):
                problems.append(
                    f"SECRET [{finding.rule}] at {finding.path} ({finding.preview})"
                )

        if p == ent_file:
            entities = loaded
            counts["entities"] = len(loaded)
        elif p == fact_file:
            facts = loaded
            counts["facts"] = len(loaded)
        elif p == link_file:
            links = loaded
            counts["links"] = len(loaded)

    entity_slugs = set()
    for line_no, obj in entities:
        raw_ent = obj.get("entity")
        if not isinstance(raw_ent, str) or not raw_ent.strip():
            problems.append(f"entities.jsonl:{line_no}: missing/empty 'entity'")
            continue
        slug = normalize_slug(raw_ent)
        if slug in entity_slugs:
            problems.append(f"entities.jsonl:{line_no}: duplicate entity slug '{slug}'")
        entity_slugs.add(slug)

        etype = str(obj.get("entity_type") or "project").strip().lower()
        if etype not in _VALID_ENTITY_TYPES:
            problems.append(f"entities.jsonl:{line_no}: invalid entity_type '{etype}'")

    has_entities_file = ent_file.is_file()
    seen_fact_keys = set()
    for line_no, obj in facts:
        raw_ent = obj.get("entity")
        raw_key = obj.get("key")
        raw_content = obj.get("content")
        if not isinstance(raw_ent, str) or not raw_ent.strip():
            problems.append(f"facts.jsonl:{line_no}: missing/empty 'entity'")
            continue
        if not isinstance(raw_key, str) or not raw_key.strip():
            problems.append(f"facts.jsonl:{line_no}: missing/empty 'key'")
            continue
        if not isinstance(raw_content, str) or not raw_content.strip():
            problems.append(f"facts.jsonl:{line_no}: missing/empty 'content'")
            continue

        slug = normalize_slug(raw_ent)
        key = normalize_key(raw_key)
        if has_entities_file and slug not in entity_slugs:
            problems.append(f"facts.jsonl:{line_no}: entity '{slug}' missing from entities.jsonl")

        ek = (slug, key)
        if ek in seen_fact_keys:
            problems.append(f"facts.jsonl:{line_no}: duplicate fact ({slug}.{key})")
        seen_fact_keys.add(ek)

        cat = str(obj.get("category") or "fact").strip().lower()
        if cat not in _VALID_CATEGORIES:
            problems.append(f"facts.jsonl:{line_no}: invalid category '{cat}'")

        tier = str(obj.get("trust_tier") or "verified").strip().lower()
        if tier not in _VALID_TRUST_TIERS:
            problems.append(f"facts.jsonl:{line_no}: invalid trust_tier '{tier}'")

    for line_no, obj in links:
        raw_src = obj.get("source_entity")
        raw_tgt = obj.get("target_entity")
        raw_rel = obj.get("relationship")
        if not isinstance(raw_src, str) or not raw_src.strip():
            problems.append(f"links.jsonl:{line_no}: missing/empty 'source_entity'")
            continue
        if not isinstance(raw_tgt, str) or not raw_tgt.strip():
            problems.append(f"links.jsonl:{line_no}: missing/empty 'target_entity'")
            continue
        if not isinstance(raw_rel, str) or not raw_rel.strip():
            problems.append(f"links.jsonl:{line_no}: missing/empty 'relationship'")
            continue
        src = normalize_slug(raw_src)
        tgt = normalize_slug(raw_tgt)
        if has_entities_file and src not in entity_slugs:
            problems.append(f"links.jsonl:{line_no}: source_entity '{src}' missing from entities.jsonl")
        if has_entities_file and tgt not in entity_slugs:
            problems.append(f"links.jsonl:{line_no}: target_entity '{tgt}' missing from entities.jsonl")

    return {
        "ok": len(problems) == 0,
        "canon_dir": str(root),
        "counts": counts,
        "problems": problems,
    }


def import_canon(
    gbrain: GBrainStore,
    canon_dir: Path,
    *,
    validate: bool = True,
    dry_run: bool = False,
    deny_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate and idempotently import a JSONL canon directory into ``GBrainStore``."""
    root = Path(canon_dir).expanduser()
    effective_deny = deny_file or gbrain.cfg.effective_secret_deny_file
    validation: Optional[Dict[str, Any]] = None

    if validate:
        validation = validate_canon(root, deny_file=effective_deny)
        if not validation["ok"]:
            return {
                "status": "validation_failed",
                "canon_dir": str(root),
                "validation": validation,
            }

    entities = _read_jsonl(root / "entities.jsonl")
    facts = _read_jsonl(root / "facts.jsonl")
    links = _read_jsonl(root / "links.jsonl")

    if dry_run:
        return {
            "status": "dry_run_ok",
            "canon_dir": str(root),
            "counts": {"entities": len(entities), "facts": len(facts), "links": len(links)},
            "validation": validation,
        }

    stats = {
        "entities_created": 0,
        "entities_updated": 0,
        "facts_recorded": 0,
        "facts_superseded": 0,
        "facts_unchanged": 0,
        "links_upserted": 0,
    }

    for _, obj in entities:
        res = gbrain.upsert_entity(
            str(obj["entity"]),
            display_name=obj.get("display_name"),
            entity_type=str(obj.get("entity_type") or "project"),
            summary=obj.get("summary"),
            status=obj.get("status"),
            allow_secrets=not validate,
        )
        if res["status"] == "created":
            stats["entities_created"] += 1
        else:
            stats["entities_updated"] += 1

    for _, obj in facts:
        res = gbrain.remember(
            entity=str(obj["entity"]),
            key=str(obj["key"]),
            content=str(obj["content"]),
            category=str(obj.get("category") or "fact"),
            provenance=str(obj.get("provenance") or "canon-import"),
            trust_tier=str(obj.get("trust_tier") or "verified"),
            allow_secrets=not validate,
        )
        st = res.get("status")
        if st == "recorded":
            stats["facts_recorded"] += 1
        elif st == "superseded":
            stats["facts_superseded"] += 1
        elif st == "unchanged":
            stats["facts_unchanged"] += 1

    for _, obj in links:
        gbrain.link(
            source_entity=str(obj["source_entity"]),
            target_entity=str(obj["target_entity"]),
            relationship=str(obj["relationship"]),
            note=str(obj.get("note") or ""),
            allow_secrets=not validate,
        )
        stats["links_upserted"] += 1

    return {
        "status": "imported",
        "canon_dir": str(root),
        "stats": stats,
        "validation": validation,
    }

"""Self-healing chart payload normalization for local-LLM ``render_chart`` outputs."""

from __future__ import annotations

from typing import Any

_DEFAULT_CHART_PALETTE: tuple[str, ...] = (
    "#10a37f",
    "#6366f1",
    "#f59e0b",
    "#ec4899",
    "#06b6d4",
    "#8b5cf6",
)


def coerce_finite_number(value: Any) -> int | float | None:
    """Parse finite ints/floats and numeric strings while rejecting bools and NaN/Inf."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
        if parsed != parsed or parsed in (float("inf"), float("-inf")):
            return None
        return int(parsed) if parsed.is_integer() else parsed
    return None


def _extract_row_category(row: dict[str, Any], x_key: str) -> Any:
    """Resolve a row's X-axis category value across common LLM schema-key drifts."""
    for key in (x_key, "x_key", "label", "name", "category", "metric"):
        val = row.get(key)
        if isinstance(val, (str, int, float)) and not isinstance(val, bool):
            if not isinstance(val, str) or val.strip():
                return val
    return None


def _unpack_nested_series_rows(
    raw_data: list[Any],
    x_key: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Convert nested ``{x_key, series: [...], data: [...]}`` rows into flat records."""
    series_labels: dict[str, list[str]] = {}
    series_colors: dict[str, str] = {}
    flat_rows: list[dict[str, Any]] = []

    for idx, item in enumerate(raw_data):
        if not isinstance(item, dict):
            return None
        nested_series = item.get("series")
        nested_values = item.get("data")
        if not isinstance(nested_series, list) or not isinstance(nested_values, list):
            return None

        category = _extract_row_category(item, x_key) or f"Item {idx + 1}"
        flat_row: dict[str, Any] = {x_key: category}
        for s_idx, raw_s in enumerate(nested_series):
            if not isinstance(raw_s, dict) or s_idx >= len(nested_values):
                continue
            s_key = str(raw_s.get("key") or raw_s.get("label") or f"series_{s_idx + 1}").strip()
            if not s_key:
                continue
            s_label = str(raw_s.get("label") or s_key).strip() or s_key
            series_labels.setdefault(s_key, []).append(s_label)
            if isinstance(raw_s.get("color"), str) and raw_s["color"].strip():
                series_colors.setdefault(s_key, raw_s["color"].strip())
            num = coerce_finite_number(nested_values[s_idx])
            if num is not None:
                flat_row[s_key] = num

        flat_rows.append(flat_row)

    if not series_labels or not flat_rows:
        return None

    inferred_series: list[dict[str, Any]] = []
    for s_idx, (s_key, labels) in enumerate(series_labels.items()):
        # WHY: Small models sometimes vary nested `label` per metric row (e.g.
        # "Fast" in row 1 and "Low" in row 2) while keeping `key` consistent;
        # use the shared key as legend label whenever labels differ across rows.
        unique_labels = {lbl for lbl in labels if lbl}
        legend_label = next(iter(unique_labels)) if len(unique_labels) == 1 else s_key
        inferred_series.append(
            {
                "key": s_key,
                "label": legend_label,
                "color": series_colors.get(
                    s_key,
                    _DEFAULT_CHART_PALETTE[s_idx % len(_DEFAULT_CHART_PALETTE)],
                ),
            }
        )
    return inferred_series, flat_rows


def normalize_chart_arguments(raw_arguments: dict[str, Any]) -> dict[str, Any]:
    """Repair common local-LLM schema-shape drifts in ``render_chart`` payloads.

    Supports nested per-metric ``{x_key, series: [...], data: [...]}`` arrays,
    scalar ``{x_key: ..., data: <number>}`` row drift, and flat numeric objects
    missing top-level ``series``.
    """
    normalized = dict(raw_arguments)
    raw_x_key = normalized.get("x_key")
    x_key = raw_x_key.strip() if isinstance(raw_x_key, str) and raw_x_key.strip() else "category"
    normalized["x_key"] = x_key

    raw_data = normalized.get("data")
    raw_series = normalized.get("series")
    if isinstance(raw_data, list) and raw_data:
        if not raw_series:
            unpacked = _unpack_nested_series_rows(raw_data, x_key)
            if unpacked is not None:
                inferred_series, flat_rows = unpacked
                normalized["series"] = inferred_series
                normalized["data"] = flat_rows
                return normalized

        if isinstance(raw_series, list) and raw_series:
            series_keys = [
                str(s.get("key")).strip()
                for s in raw_series
                if isinstance(s, dict) and s.get("key")
            ]
            primary_key = series_keys[0] if series_keys else None
            cleaned_rows: list[Any] = []
            for row in raw_data:
                if not isinstance(row, dict):
                    cleaned_rows.append(row)
                    continue
                next_row = dict(row)
                if next_row.get(x_key) is None:
                    category = _extract_row_category(row, x_key)
                    if category is not None:
                        next_row[x_key] = category
                has_series_num = False
                for s_key in series_keys:
                    coerced = coerce_finite_number(next_row.get(s_key))
                    if coerced is not None:
                        next_row[s_key] = coerced
                        has_series_num = True
                if not has_series_num and primary_key:
                    fallback = coerce_finite_number(
                        row.get("data") if "data" in row else (row.get("value") or row.get("y"))
                    )
                    if fallback is not None:
                        next_row[primary_key] = fallback
                cleaned_rows.append(next_row)
            normalized["data"] = cleaned_rows
        elif not raw_series:
            inferred_keys: list[str] = []
            for row in raw_data:
                if isinstance(row, dict):
                    for key, value in row.items():
                        if key != x_key and coerce_finite_number(value) is not None:
                            if key not in inferred_keys:
                                inferred_keys.append(key)
            if inferred_keys:
                normalized["series"] = [
                    {
                        "key": key,
                        "label": key.replace("_", " ").title(),
                        "color": _DEFAULT_CHART_PALETTE[idx % len(_DEFAULT_CHART_PALETTE)],
                    }
                    for idx, key in enumerate(inferred_keys)
                ]

    return normalized

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATTERN = r"^(?P<prefix>\d{3})"


@dataclass(slots=True, frozen=True)
class MatchedVideoPair:
    prefix: str
    raw_video_path: Path
    crop_video_path: Path


def match_video_pairs(
    raw_dir: str | Path,
    crop_dir: str | Path,
    pattern: str = DEFAULT_PATTERN,
) -> list[MatchedVideoPair]:
    matcher = re.compile(pattern)
    raw_matches = _collect_prefixed_files(raw_dir, matcher)
    crop_matches = _collect_prefixed_files(crop_dir, matcher)
    shared_prefixes = sorted(set(raw_matches) & set(crop_matches))
    return [
        MatchedVideoPair(
            prefix=prefix,
            raw_video_path=raw_matches[prefix][0],
            crop_video_path=crop_matches[prefix][0],
        )
        for prefix in shared_prefixes
    ]


def _collect_prefixed_files(directory: str | Path, matcher: re.Pattern[str]) -> dict[str, list[Path]]:
    files_by_prefix: dict[str, list[Path]] = {}
    for path in sorted(Path(directory).iterdir()):
        if not path.is_file():
            continue
        match = matcher.search(path.stem)
        if match is None:
            continue
        prefix = _extract_prefix(match)
        files_by_prefix.setdefault(prefix, []).append(path)

    duplicates = {prefix: paths for prefix, paths in files_by_prefix.items() if len(paths) > 1}
    if duplicates:
        duplicate_message = ", ".join(
            f"{prefix}: {[path.name for path in paths]}"
            for prefix, paths in sorted(duplicates.items())
        )
        raise ValueError(f"Multiple files matched the same prefix: {duplicate_message}")
    return files_by_prefix


def _extract_prefix(match: re.Match[str]) -> str:
    if "prefix" in match.re.groupindex:
        return match.group("prefix")
    if match.lastindex:
        return match.group(1)
    return match.group(0)

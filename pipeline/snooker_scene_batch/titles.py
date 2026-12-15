"""WST video-title grouping, extracted from the workspace downloader (wst_downloader.dataset_audit)."""
import re
from dataclasses import dataclass

CATEGORY_ORDER = {
    "Qualifying": 0,
    "Main Draw": 1,
    "Judgement Day": 2,
    "Winning Interviews": 3,
    "Historical": 4,
    "Unclassified": 5,
}
STAGE_ORDER = {
    **{f"Qualifying Round {number}": number for number in range(1, 5)},
    "Round 1": 10,
    "Round 2": 11,
    "Quarter-Final": 12,
    "Semi-Final": 13,
    "Final": 14,
    "Interview": 20,
}


@dataclass(frozen=True)
class VideoGrouping:
    category: str
    stage: str
    matchup_key: str
    display_matchup: str
    players: tuple[str, ...]
    session: int | None
    part: int | None


def _players_from_title(title: str) -> tuple[str, ...]:
    prefix = re.sub(r"^\s*WINNING INTERVIEW\s*-\s*", "", title, flags=re.I)
    prefix = re.split(r"\s+-\s+(?:20\d{2}|2013)\b", prefix, maxsplit=1)[0].strip()
    parts = re.split(r"\s+v(?:s)?\.?\s+", prefix, maxsplit=1, flags=re.I)
    if len(parts) != 2:
        return ()
    # WST occasionally inserts a highest-break score after the first player's
    # name (for example, "Oliver Sykes 146 vs Lyu Haotian").  Keep it in the
    # original leaf title, but exclude it from the matchup identity key.
    cleaned = [re.sub(r"\s+(?:1\d{2})$", "", part.strip()) for part in parts]
    return tuple(part for part in cleaned if part)


def parse_video_title(title: str) -> VideoGrouping:
    clean = re.sub(r"\s+", " ", title).strip()
    session_match = re.search(r"\bSession\s+(\d+)\b", clean, re.I)
    part_match = re.search(r"\bPart\s+(\d+)\b", clean, re.I)
    session = int(session_match.group(1)) if session_match else None
    part = int(part_match.group(1)) if part_match else None
    players = _players_from_title(clean)
    display = " vs ".join(players) if players else clean
    key = " vs ".join(sorted((player.casefold() for player in players))) if players else clean.casefold()

    if re.search(r"\bWINNING INTERVIEW\b", clean, re.I):
        category, stage = "Winning Interviews", "Interview"
    elif re.search(r"\bJUDGEMENT DAY\b", clean, re.I):
        category = "Judgement Day"
        day = re.search(r"\bDay\s+(\d+)\b", clean, re.I)
        stage = f"Day {day.group(1)}" if day else "Judgement Day"
    elif re.search(r"\b2013\b", clean):
        category = "Historical"
        round_match = re.search(r"World Championship\s+(Round\s+\d+)", clean, re.I)
        stage = f"2013 {round_match.group(1).title()}" if round_match else "2013"
    elif re.search(r"\bQualif(?:ying|iers)\b", clean, re.I):
        category = "Qualifying"
        round_match = re.search(r"Qualifying\s+Round\s+(\d+)", clean, re.I)
        stage = f"Qualifying Round {round_match.group(1)}" if round_match else "Qualifying"
    else:
        stages = [
            ("Quarter-Final", r"\bQuarter[- ]Final\b"),
            ("Semi-Final", r"\bSemi[- ]Final\b"),
            ("Round 2", r"\bRound\s+2\b"),
            ("Round 1", r"\bRound\s+1\b"),
            ("Final", r"\bFinal\b"),
        ]
        stage = next((name for name, pattern in stages if re.search(pattern, clean, re.I)), "")
        if stage and players:
            category = "Main Draw"
        else:
            category, stage = "Unclassified", "Unclassified"
    return VideoGrouping(category, stage, key, display, players, session, part)

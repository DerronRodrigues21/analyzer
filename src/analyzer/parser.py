"""Parsers for timestamped .txt transcripts, HTML chat exports, and .csv logs."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable

import emoji
import pandas as pd

TXT_MSG_RE = re.compile(
    r"^\[([A-Z][a-z]{2} \d{2}, \d{4} \d{1,2}:\d{2} [ap]m)\] (.+?): (.*)$"
)
MEDIA_TAG_RE = re.compile(r"^\[(Photo|Video|Audio):\s*([^\]]+)\]$")
REACTIONS_RE = re.compile(r"^\[Reactions:\s*(.*)\]$")
ATTACHMENT_RE = re.compile(r"^.+? sent an attachment\.$")
REACTED_SYS_RE = re.compile(r"^Reacted .+ to your message")
URL_RE = re.compile(r"https?://\S+")
HEADER_SEP_RE = re.compile(r"^={10,}\s*$")

REQUIRED_COLUMNS = [
    "timestamp",
    "sender",
    "text",
    "msg_type",
    "media_type",
    "has_link",
    "reactions",
    "reaction_count",
    "word_count",
    "char_count",
    "emoji_count",
]


def _split_reactions(raw: str) -> list[str]:
    """Split comma-separated reactions without breaking commas inside parentheses."""
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            part = "".join(buf).strip()
            if part:
                items.append(part)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _count_emojis(text: str) -> int:
    if not text:
        return 0
    return int(emoji.emoji_count(text))


def _finalize_record(rec: dict) -> dict:
    raw_text = rec["text"].strip()
    has_link = bool(rec["has_link"])
    media_type = rec["media_type"]
    reactions = list(rec["reactions"])

    media_match = MEDIA_TAG_RE.match(raw_text)
    if raw_text == "[Unavailable / Empty message]":
        msg_type = "empty"
        text = ""
    elif media_match:
        msg_type = "media"
        media_type = media_match.group(1).lower()
        text = ""
    elif (
        raw_text == "Liked a message"
        or ATTACHMENT_RE.match(raw_text)
        or REACTED_SYS_RE.match(raw_text)
    ):
        msg_type = "shared_link" if has_link else "system"
        text = ""
    elif not raw_text and media_type is not None:
        msg_type = "media"
        text = ""
    elif not raw_text and has_link:
        msg_type = "shared_link"
        text = ""
    elif not raw_text:
        msg_type = "empty"
        text = ""
    else:
        msg_type = "text"
        text = raw_text
        if URL_RE.search(text):
            has_link = True

    word_count = len(text.split()) if text else 0
    char_count = len(text)
    emoji_count = _count_emojis(text)

    return {
        "timestamp": rec["timestamp"],
        "sender": rec["sender"],
        "text": text,
        "msg_type": msg_type,
        "media_type": media_type,
        "has_link": has_link,
        "reactions": reactions,
        "reaction_count": len(reactions),
        "word_count": word_count,
        "char_count": char_count,
        "emoji_count": emoji_count,
    }


def _records_to_df(records: list[dict]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    df = pd.DataFrame(records, columns=REQUIRED_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return df


def parse_txt(path: Path | str) -> pd.DataFrame:
    """Parse a chronological .txt chat transcript into a normalized DataFrame."""
    file_path = Path(path)
    lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()

    start_idx = 0
    # Skip optional metadata header block up to the ==== separator
    for i, line in enumerate(lines[:30]):
        if HEADER_SEP_RE.match(line):
            start_idx = i + 1
            break

    records: list[dict] = []
    current: dict | None = None
    in_attachment_block = False

    for line in lines[start_idx:]:
        m = TXT_MSG_RE.match(line)
        if m:
            if current is not None:
                records.append(_finalize_record(current))
            ts_str, sender, body = m.groups()
            current = {
                "timestamp": pd.to_datetime(ts_str, format="%b %d, %Y %I:%M %p"),
                "sender": sender.strip(),
                "text": body,
                "media_type": None,
                "has_link": False,
                "reactions": [],
            }
            in_attachment_block = False
            continue

        if current is None:
            continue

        if line.startswith("  "):
            stripped = line[2:]
            trimmed = stripped.strip()

            r_match = REACTIONS_RE.match(trimmed)
            if r_match:
                current["reactions"].extend(_split_reactions(r_match.group(1)))
                in_attachment_block = False
                continue

            media_match = MEDIA_TAG_RE.match(trimmed)
            if media_match:
                if current["media_type"] is None:
                    current["media_type"] = media_match.group(1).lower()
                in_attachment_block = False
                continue

            if trimmed.startswith(("Link:", "Creator:", "Caption:", "Shared:")):
                if trimmed.startswith("Link:"):
                    current["has_link"] = True
                in_attachment_block = True
                continue

            if in_attachment_block:
                # Continuation of a shared attachment caption; do not pollute message text
                continue

            # Regular multi-line continuation of message text
            current["text"] = f"{current['text']}\n{stripped}"
        elif line == "":
            if not in_attachment_block and current["text"]:
                current["text"] = f"{current['text']}\n"
        else:
            if not in_attachment_block:
                current["text"] = f"{current['text']}\n{line}"

    if current is not None:
        records.append(_finalize_record(current))

    return _records_to_df(records)


# ---------------------------------------------------------------------------
# HTML Export Parsing & Conversion (self-contained, stdlib HTMLParser)
# ---------------------------------------------------------------------------


class _Node:
    __slots__ = ("tag", "attrs", "children")

    def __init__(self, tag: str, attrs: list[tuple[str, str | None]] | None = None):
        self.tag = tag
        self.attrs = dict(attrs or [])
        self.children: list[_Node | str] = []

    def text(self) -> str:
        out: list[str] = []
        for c in self.children:
            if isinstance(c, str):
                out.append(c)
            elif c.tag == "br":
                out.append("\n")
            else:
                out.append(c.text())
        return "".join(out)

    def find_all(self, tag: str) -> list[_Node]:
        res: list[_Node] = []
        if self.tag == tag:
            res.append(self)
        for c in self.children:
            if isinstance(c, _Node):
                res.extend(c.find_all(tag))
        return res


class _TreeParser(HTMLParser):
    VOID = {"img", "br", "meta", "base", "hr", "input", "link", "source"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Node("root")
        self.stack: list[_Node] = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = _Node(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_endtag(self, tag: str) -> None:
        if tag in self.VOID:
            return
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break

    def handle_data(self, data: str) -> None:
        self.stack[-1].children.append(data)


def _shorten_media_path(src: str, folder_name: str) -> str:
    marker = f"{folder_name}/"
    idx = src.find(marker)
    if idx != -1:
        return src[idx + len(marker) :]
    return src


def _parse_slot2(slot2: _Node, main_text: str) -> tuple[list[str], bool]:
    """Extract formatted lines and link flag from shared attachment blocks."""
    inner_nodes = [c for c in slot2.children if isinstance(c, _Node)]
    if not inner_nodes:
        raw = slot2.text().strip()
        has_link = bool(URL_RE.search(raw))
        return ([f"Attachment: {raw}"] if raw and raw != main_text else []), has_link

    if len(inner_nodes) == 1 and inner_nodes[0].tag == "div":
        raw_parts = [
            c.text().strip() for c in inner_nodes[0].children if isinstance(c, _Node)
        ]
    else:
        raw_parts = [c.text().strip() for c in inner_nodes]

    non_empty: list[str] = []
    for p in raw_parts:
        if p and p not in non_empty:
            non_empty.append(p)

    if not non_empty:
        return [], False

    if len(non_empty) == 1 and non_empty[0] == main_text:
        return [], bool(URL_RE.search(main_text))

    lines: list[str] = []
    has_link = False
    if len(raw_parts) == 3:
        caption, creator, link = raw_parts
        if link:
            lines.append(f"Link: {link}")
            has_link = True
        if creator:
            lines.append(f"Creator: @{creator}")
        if caption and caption != main_text:
            label = "Caption" if creator else "Shared"
            cap_lines = [ln.rstrip() for ln in caption.splitlines()]
            lines.append(f"{label}: {cap_lines[0]}")
            for extra in cap_lines[1:]:
                lines.append(f"  {extra}" if extra else "")
    elif len(raw_parts) == 2:
        first, second = raw_parts
        if first == second:
            if first != main_text:
                lines.append(f"Link: {first}")
                has_link = True
        else:
            if second.startswith(("http://", "https://")):
                lines.append(f"Link: {second}")
                has_link = True
                if first and first != main_text:
                    if "\n" not in first and " " not in first:
                        lines.append(f"Creator: @{first}")
                    else:
                        lines.append(f"Shared: {first}")
            else:
                for p in non_empty:
                    if p != main_text:
                        lines.append(f"Shared: {p}")
    else:
        for p in non_empty:
            if p == main_text:
                continue
            if p.startswith(("http://", "https://")):
                lines.append(f"Link: {p}")
                has_link = True
            else:
                lines.append(f"Shared: {p}")

    return lines, has_link


def _message_file_sort_key(path: Path) -> tuple[int, str]:
    m = re.search(r"(\d+)$", path.stem)
    return (int(m.group(1)) if m else 0, path.name)


def _parse_single_html(path: Path, folder_name: str) -> tuple[str, list[dict]]:
    html = path.read_text(encoding="utf-8", errors="replace")

    h1_m = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S)
    title_parser = _TreeParser()
    if h1_m:
        title_parser.feed(h1_m.group(1))
    chat_title = title_parser.root.text().strip() or folder_name

    main_m = re.search(r"<main[^>]*>(.*)</main>", html, re.S)
    if not main_m:
        return chat_title, []

    tp = _TreeParser()
    tp.feed(main_m.group(1))

    messages: list[dict] = []
    for card in tp.root.children:
        if not isinstance(card, _Node) or card.tag != "div":
            continue
        el_children = [c for c in card.children if isinstance(c, _Node)]
        if len(el_children) < 3:
            continue

        sender = el_children[0].text().strip()
        body_div = el_children[1]
        timestamp = el_children[2].text().strip()

        inner_divs = [c for c in body_div.children if isinstance(c, _Node)]
        slots = (
            [c for c in inner_divs[0].children if isinstance(c, _Node)]
            if inner_divs
            else []
        )

        main_text = ""
        extra_lines: list[str] = []
        has_link = False
        media_items: list[str] = []
        media_type: str | None = None
        reactions: list[str] = []

        if len(slots) > 1:
            main_text = slots[1].text().strip()

        if len(slots) > 2:
            extra_lines, has_link = _parse_slot2(slots[2], main_text)

        for slot in slots[3:]:
            for img in slot.find_all("img"):
                src = img.attrs.get("src") or ""
                if src:
                    media_items.append(f"[Photo: {_shorten_media_path(src, folder_name)}]")
                    if media_type is None:
                        media_type = "photo"
            for vid in slot.find_all("video"):
                src = vid.attrs.get("src") or ""
                if src:
                    media_items.append(f"[Video: {_shorten_media_path(src, folder_name)}]")
                    if media_type is None:
                        media_type = "video"
            for aud in slot.find_all("audio"):
                src = aud.attrs.get("src") or ""
                if src:
                    media_items.append(f"[Audio: {_shorten_media_path(src, folder_name)}]")
                    if media_type is None:
                        media_type = "audio"
            for ul in slot.find_all("ul"):
                for li in ul.find_all("li"):
                    r_txt = li.text().strip()
                    if r_txt:
                        reactions.append(r_txt)

        messages.append(
            {
                "sender": sender,
                "timestamp": timestamp,
                "text": main_text,
                "media": media_items,
                "media_type": media_type,
                "extra": extra_lines,
                "has_link": has_link,
                "reactions": reactions,
            }
        )

    return chat_title, messages


def _format_html_message(msg: dict) -> str:
    prefix = f"[{msg['timestamp']}] {msg['sender']}:"
    lines: list[str] = []

    text = msg["text"]
    media = msg["media"]
    extra = msg["extra"]
    reactions = msg["reactions"]

    if text:
        text_lines = text.splitlines()
        lines.append(f"{prefix} {text_lines[0]}")
        for tl in text_lines[1:]:
            lines.append(f"  {tl.lstrip()}" if tl.strip() else "")
        for m in media:
            lines.append(f"  {m}")
    elif media:
        lines.append(f"{prefix} {media[0]}")
        for m in media[1:]:
            lines.append(f"  {m}")
    elif extra:
        lines.append(f"{prefix} {extra[0]}")
        extra = extra[1:]
    else:
        lines.append(f"{prefix} [Unavailable / Empty message]")

    for ex in extra:
        lines.append(f"  {ex}" if ex else "")

    if reactions:
        lines.append(f"  [Reactions: {', '.join(reactions)}]")

    return "\n".join(lines)


def _collect_html_files(target: Path) -> tuple[str, list[Path]]:
    if target.is_file():
        return target.parent.name, [target]
    files = sorted(target.glob("*.html"), key=_message_file_sort_key)
    return target.name, files


def parse_html(path: Path | str) -> pd.DataFrame:
    """Parse a single HTML export file or a folder of message_*.html files."""
    target = Path(path).expanduser()
    label, html_files = _collect_html_files(target)
    if not html_files:
        raise FileNotFoundError(f"No .html files found in {target}")

    all_messages: list[dict] = []
    for hf in html_files:
        _, msgs = _parse_single_html(hf, label)
        all_messages.extend(msgs)

    # Reverse newest-first HTML order to oldest-first chronological order
    all_messages.reverse()

    records: list[dict] = []
    for m in all_messages:
        records.append(
            _finalize_record(
                {
                    "timestamp": pd.to_datetime(m["timestamp"], format="%b %d, %Y %I:%M %p"),
                    "sender": m["sender"],
                    "text": m["text"],
                    "media_type": m["media_type"],
                    "has_link": m["has_link"],
                    "reactions": m["reactions"],
                }
            )
        )
    return _records_to_df(records)


def _write_transcript(html_files: Iterable[Path], label: str, out_path: Path) -> dict:
    file_list = list(html_files)
    chat_title = label
    all_messages: list[dict] = []
    for idx, hf in enumerate(file_list):
        title, msgs = _parse_single_html(hf, label)
        if idx == 0 and title:
            chat_title = title
        all_messages.extend(msgs)

    all_messages.reverse()
    date_range = (
        f"{all_messages[0]['timestamp']} -> {all_messages[-1]['timestamp']}"
        if all_messages
        else "N/A"
    )

    header = [
        f"Chat: {chat_title}",
        f"Folder: {label}",
        f"Source files: {', '.join(f.name for f in file_list)}",
        f"Messages: {len(all_messages):,}",
        f"Date range: {date_range}",
        "=" * 80,
        "",
    ]
    body = [_format_html_message(m) for m in all_messages]
    out_path.write_text("\n".join(header + body) + "\n", encoding="utf-8")

    return {
        "chat_title": chat_title,
        "label": label,
        "message_count": len(all_messages),
        "date_range": date_range,
        "output": str(out_path),
        "bytes": out_path.stat().st_size,
    }


def convert_html_to_txt(target: Path | str) -> list[dict]:
    """Convert an HTML file, a chat folder, or a parent folder of chats to .txt."""
    tgt = Path(target).expanduser()
    results: list[dict] = []

    if tgt.is_file() and tgt.suffix.lower() == ".html":
        out_path = tgt.with_suffix(".txt")
        results.append(_write_transcript([tgt], tgt.parent.name, out_path))
        return results

    if not tgt.is_dir():
        raise FileNotFoundError(f"Path not found: {tgt}")

    direct_html = sorted(tgt.glob("*.html"), key=_message_file_sort_key)
    if direct_html:
        out_path = tgt.parent / f"{tgt.name}.txt"
        results.append(_write_transcript(direct_html, tgt.name, out_path))
        return results

    for entry in sorted(tgt.iterdir()):
        if entry.is_dir() and not entry.name.startswith("."):
            html_files = sorted(entry.glob("*.html"), key=_message_file_sort_key)
            if html_files:
                out_path = tgt / f"{entry.name}.txt"
                results.append(_write_transcript(html_files, entry.name, out_path))

    return results


def parse_csv(path: Path | str) -> pd.DataFrame:
    """Parse a CSV chat log with timestamp, sender, and text columns."""
    raw = pd.read_csv(Path(path))
    missing = {"timestamp", "sender", "text"} - set(raw.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    records: list[dict] = []
    for row in raw.itertuples(index=False):
        text_val = "" if pd.isna(row.text) else str(row.text)
        records.append(
            _finalize_record(
                {
                    "timestamp": pd.to_datetime(row.timestamp),
                    "sender": str(row.sender).strip(),
                    "text": text_val,
                    "media_type": None,
                    "has_link": bool(URL_RE.search(text_val)),
                    "reactions": [],
                }
            )
        )
    return _records_to_df(records)


def load_chat(path: Path | str) -> pd.DataFrame:
    """Load a chat log from a .txt transcript, .csv file, .html file, or HTML folder."""
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"Input path does not exist: {target}")

    if target.is_dir():
        return parse_html(target)

    suffix = target.suffix.lower()
    if suffix == ".txt":
        return parse_txt(target)
    if suffix == ".csv":
        return parse_csv(target)
    if suffix in (".html", ".htm"):
        return parse_html(target)

    raise ValueError(
        f"Unsupported input format '{target.suffix}'. Expected .txt, .html, .csv, or folder."
    )

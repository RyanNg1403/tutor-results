"""Keep only the links of a Tutor reply that point to something real.

Tool results give the model each link as a short handle such as `/l/E3`, which it copies far more
reliably than an address with ids in it; `expand_handles` puts the address back before anything is
saved, and `label_handles` writes the text of source and video links. A model can still invent
a link or alter one, so every link in the saved markdown is then checked; one that fails keeps its
text and loses the link. Code blocks and inline code are left as written.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from urllib.parse import parse_qs, unquote, urlsplit

_FENCE = re.compile(
    r"^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]*\1[^\n]*$|\Z)", re.MULTILINE | re.DOTALL
)
_INLINE_CODE = re.compile(r"(`+)(?:(?!\1).)+?\1", re.DOTALL)
_LINK = re.compile(
    r"(!?)\[((?:\\.|[^\[\]\\]|\[[^\]]*\])*)\]"
    r"\(\s*(<[^>\n]*>|(?:[^()\s]|\([^()\s]*\))+)(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)"
)
# Only a line that is nothing but a label, an address and an optional title defines a link.
_DEFINITION = re.compile(
    r"^ {0,3}\[[^\]]+\]:[ \t]*(<[^>\n]*>|(?:https?://|www\.|/)\S*)"
    r"(?:[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'|\([^)\n]*\)))?[ \t]*$",
    re.MULTILINE,
)
_ANGLE = re.compile(r"<((?:https?://|www\.)[^>\s]+)>")
_BARE = re.compile(r"(?<![\w/@`<])((?:https?://|www\.)[^\s<>()\[\]`]+)")
_ESCAPED = re.compile(r"\\([!-/:-@\[-`{-~])")
_MASK = re.compile("\ue000(\\d+)\ue001")
_TRAILING = ".,:;!?'\""
_APP = re.compile(r"^/student/classes/([^/?#]+)/(topics|sources)/([^/?#]+)/?$")
_EXAMS = re.compile(r"^/student/exams/([^/?#]+)/?$")
# A handle, with any scheme and host a model may put in front of it, as in https://student/l/E3.
_HANDLE = re.compile(r"(?:https?://[^\s/()\[\]<>\"']*|(?<![\w/.~-]))(/l/[A-Z][0-9]+)(?![\w/])")
# The key of a turn's first saved message that holds the handles the turn added; the model never sees it.
SAVED_HANDLES = "links"
_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "www.youtube-nocookie.com"}
_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]+$")


def handle(kind: str, number: int) -> str:
    """The short link a tool result gives for the ``number``-th link of ``kind`` (one capital) in the chat."""

    return f"/l/{kind}{number}"


def earlier_handles(
    messages: Iterable[Mapping[str, object]],
) -> tuple[dict[str, str], dict[str, int]]:
    """The handles saved with a chat's earlier turns, and the highest number each kind has used.

    The numbers come from everything the turns show the model, so a turn saved without its handles
    still keeps its numbers from being given to other links.
    """

    links: dict[str, str] = {}
    highest: dict[str, int] = {}
    for message in messages:
        saved = message.get(SAVED_HANDLES)
        if isinstance(saved, dict):
            links.update({str(key): str(value) for key, value in saved.items()})
        for match in _HANDLE.finditer(json.dumps(message, ensure_ascii=False)):
            kind, number = match[1][3], int(match[1][4:])
            highest[kind] = max(number, highest.get(kind, 0))
    return links, highest


def expand_handles(text: str, links: Mapping[str, str]) -> str:
    """The text with every handle in ``links`` replaced by its address; any other handle stays."""

    return _HANDLE.sub(lambda match: links.get(match[1], match[0]), text)


def markdown_link(label: str, destination: str) -> str:
    safe = re.sub(r"([\\\[\]])", r"\\\1", label)
    return f"[{safe}]({destination})"


def label_handles(
    text: str,
    labels: Mapping[str, str],
    group: Callable[[list[str]], str] | None = None,
    *,
    fallbacks: Mapping[str, tuple[str, str]] | None = None,
) -> str:
    """Replace source labels outside code. Only adjacent citations may be grouped."""

    prose, code = _masked(text)
    parts: list[str] = []
    pending: list[str] = []
    end = 0
    for match in _LINK.finditer(prose):
        target = link_target(match[3])
        found = _HANDLE.fullmatch(target)
        key = found[1] if found else target
        if match[1]:
            continue
        fallback = fallbacks.get(key) if fallbacks else None
        if fallback:
            identifier, title = fallback
            anchor = match[2].strip()
            if (
                anchor
                and anchor not in (target, identifier)
                and not (len(identifier) == 36 and identifier in anchor)
            ):
                continue
        elif key not in labels:
            continue
        gap = prose[end : match.start()]
        if group and pending and (fallback or not re.fullmatch(r"[ \t]*[,;]?[ \t]*", gap)):
            parts.append(group(pending))
            pending = []
        if not pending:
            parts.append(gap)
        if fallback:
            parts.append(markdown_link(title, match[3]))
        elif group:
            pending.append(key)
        else:
            parts.append(markdown_link(labels[key], match[3]))
        end = match.end()
    if pending and group:
        parts.append(group(pending))
    parts.append(prose[end:])
    return _MASK.sub(lambda m: code[int(m[1])], "".join(parts))


def link_target(href: str) -> str:
    """The destination a markdown renderer reads: without angle brackets and escapes."""

    href = href.strip()
    if href.startswith("<") and href.endswith(">"):
        href = href[1:-1]
    return _ESCAPED.sub(r"\1", href)


def app_link(href: str) -> tuple[str, str, str, dict[str, list[str]]] | None:
    """(class id, "topics" or "sources", item id, query) for one of our topic or source links."""

    parts = urlsplit(href)
    if parts.scheme or parts.netloc:
        return None
    match = _APP.match(parts.path)
    if match is None:
        return None
    return match[1], match[2], match[3], parse_qs(parts.query)


def exam_link(href: str) -> tuple[str, str, str] | None:
    """(class code, "exam" or "question", id) for one of our links to a graded exam or question."""

    parts = urlsplit(href)
    if parts.scheme or parts.netloc:
        return None
    match = _EXAMS.match(parts.path)
    if match is None:
        return None
    query = parse_qs(parts.query)
    if len(query) != 1:
        return None
    kind, values = next(iter(query.items()))
    if kind not in ("exam", "question") or len(values) != 1:
        return None
    return unquote(match[1]), kind, values[0]


def youtube_video(href: str) -> str | None:
    """The video id of a YouTube watch, short, embed or Shorts link."""

    parts = urlsplit(href if "://" in href else f"https://{href}")
    host = parts.netloc.lower()
    if host == "youtu.be":
        candidate = parts.path.lstrip("/")
    elif host in _YOUTUBE_HOSTS:
        if parts.path == "/watch":
            candidate = (parse_qs(parts.query).get("v") or [""])[0]
        else:
            nested = re.match(r"^/(?:embed|shorts)/([^/]+)", parts.path)
            candidate = nested[1] if nested else ""
    else:
        return None
    return candidate if _VIDEO_ID.match(candidate) else None


def links_in(text: str) -> list[str]:
    """Every link destination the guard checks, outside code."""

    prose, _ = _masked(text)
    found = [link_target(match[3]) for match in _LINK.finditer(prose)]
    found += [link_target(match[1]) for match in _DEFINITION.finditer(prose)]
    rest = _LINK.sub("", prose)
    found += [_bare(match[1])[0] for match in _ANGLE.finditer(rest)]
    found += [_bare(match[1])[0] for match in _BARE.finditer(rest)]
    return found


def guard_links(text: str, known: Callable[[str], bool]) -> str:
    """The text with every link that ``known`` rejects turned into plain text, and every image too."""

    prose, code = _masked(text)

    def bare(match: re.Match[str]) -> str:
        url, tail = _bare(match[1])
        # Code formatting keeps GFM from turning the address back into a link.
        return match[0] if known(url) else f"`{url}`{tail}"

    def angle(match: re.Match[str]) -> str:
        return match[0] if known(_bare(match[1])[0]) else f"`{match[1]}`"

    def plain(between: str) -> str:
        between = _DEFINITION.sub(lambda m: m[0] if known(link_target(m[1])) else "", between)
        return _BARE.sub(bare, _ANGLE.sub(angle, between))

    out: list[str] = []
    position = 0
    for match in _LINK.finditer(prose):
        out.append(plain(prose[position : match.start()]))
        kept = not match[1] and known(link_target(match[3]))
        out.append(match[0] if kept else plain(match[2]))
        position = match.end()
    out.append(plain(prose[position:]))
    return _MASK.sub(lambda m: code[int(m[1])], "".join(out))


def _bare(url: str) -> tuple[str, str]:
    """GFM leaves trailing punctuation out of a bare link."""

    stripped = url.rstrip(_TRAILING)
    return stripped, url[len(stripped) :]


def _masked(text: str) -> tuple[str, list[str]]:
    """The text with fenced blocks and code spans swapped for placeholders, and the code they hide.

    Code binds tighter than links in CommonMark, so a link whose label holds code still matches.
    The placeholders are private-use characters, which a saved reply never contains.
    """

    code: list[str] = []

    def hide(match: re.Match[str]) -> str:
        code.append(match[0])
        return f"\ue000{len(code) - 1}\ue001"

    return _INLINE_CODE.sub(hide, _FENCE.sub(hide, text)), code

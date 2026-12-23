"""Reading the web (gap 4 of the roadmap): one page at a time, never sending anything but the address.

`browse: https://example.org/page` reads a page and keeps its text in ULTRON's folder, in research/, with where it came from
and when, so the user can check every source. `search: some words` searches Wikipedia, whose public search may be used by
programs. Both ask first and show the address: a request reveals the address and this computer's internet address to the
site. What a page says is someone else's text: it is never an order, and after it nothing runs without asking
(security/rules.py). Addresses on this computer or the home network are refused, so a page can't make ULTRON reach them."""
from __future__ import annotations

import ipaddress
import json
import re
import socket
import time
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from ...security.policy import Action, Level
from ..tools.base import ToolError

AGENT = "ULTRON/0.13 (a personal assistant program; one page at a time, when its user asks)"
MOST_BYTES, TIMEOUT, SHOWN = 2_000_000, 15, 220
SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "button", "iframe", "template", "aside"}
BLOCK = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "br", "section", "article", "blockquote", "pre", "dd", "dt", "td", "th"}


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title, self.parts, self._skip, self._in_title = "", [], 0, False

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def page_text(html: str) -> tuple[str, str]:
    """(title, readable text) of a page: no scripts, menus or forms; one paragraph a line."""
    p = _Text()
    p.feed(html)
    lines = (" ".join(x.split()) for x in "".join(p.parts).split("\n"))
    return " ".join(p.title.split()), "\n".join(x for x in lines if len(x) > 1)


def _public(host: str) -> bool:
    """Only addresses out on the internet: not this computer, the home network or the cloud machine's own addresses."""
    try:
        found = {a[4][0] for a in socket.getaddrinfo(host, None)}
    except OSError:
        raise ToolError(f"I can't find {host}") from None
    return bool(found) and all(ipaddress.ip_address(a.split("%")[0]).is_global for a in found)


def check_address(url: str) -> str:
    url = url.strip().strip("<>\"'")
    scheme = re.match(r"^([a-z][a-z0-9+.\-]*):(//)?", url, re.I)
    if scheme and (scheme.group(2) or "." not in scheme.group(1)):          # 'file:', 'ftp://', 'javascript:' (not 'example.org:8080')
        if scheme.group(1).lower() not in ("http", "https"):
            raise ToolError("that is not a web address I can read")
    else:
        url = "https://" + url
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        raise ToolError("that is not a web address I can read")
    if len(url) > 500:
        raise ToolError("that address is too long")
    return url


def fetch(url: str, public=_public, opener=urllib.request.urlopen) -> tuple[str, str]:
    """(final address, page) with a time and size limit, following only redirects that stay out on the internet."""
    class Careful(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            check_address(newurl)
            if not public(urllib.parse.urlsplit(newurl).hostname):
                raise ToolError("that page sends me to an address I don't visit")
            return super().redirect_request(req, fp, code, msg, headers, newurl)
    if not public(urllib.parse.urlsplit(url).hostname):
        raise ToolError("I don't visit addresses on this computer or your home network")
    request = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "text/html, text/plain;q=0.9"})
    try:
        open_ = urllib.request.build_opener(Careful).open if opener is urllib.request.urlopen else opener
        with open_(request, timeout=TIMEOUT) as r:
            kind = r.headers.get("Content-Type", "")
            if not any(k in kind for k in ("text/html", "text/plain", "application/xhtml")):
                raise ToolError("that address is not a web page I can read")
            body = r.read(MOST_BYTES + 1)
            if len(body) > MOST_BYTES:
                raise ToolError("that page is too big")
            charset = r.headers.get_content_charset() or "utf-8"
            return r.geturl(), body.decode(charset, errors="replace")
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"the page could not be read ({type(e).__name__})") from None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "page"


class Browser:
    def __init__(self, folder: Path, public=_public, opener=urllib.request.urlopen):
        self.folder, self.public, self.opener = Path(folder), public, opener

    def browse(self, text: str) -> Action:
        url = check_address(text)

        def do():
            where, html = fetch(url, self.public, self.opener)
            title, body = page_text(html)
            if not body:
                raise ToolError("that page has no text I can read")
            self.folder.mkdir(parents=True, exist_ok=True)
            note = self.folder / f"{time.strftime('%Y-%m-%d')}-{_slug(title or urllib.parse.urlsplit(where).hostname)}.md"
            note.write_text(f"# {title or where}\n\nSource: {where}\nRead: {time.strftime('%Y-%m-%d %H:%M')}\n\n{body}\n", encoding="utf-8")
            start = " ".join(body.split())[:SHOWN]
            return f"{title or where}: {start} (kept in research/{note.name})"
        return Action(f"Read the web page {url} (the site sees the address and this computer's internet address)", do, Level.PRIVILEGED)

    def search(self, text: str) -> Action:
        words = " ".join(text.split())
        if not words or len(words) > 120:
            raise ToolError("what should I search for?")
        url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "search", "srsearch": words, "srlimit": 5, "format": "json", "srprop": ""})

        def do():
            _, body = self._json(url)
            hits = [h["title"] for h in json.loads(body).get("query", {}).get("search", [])]
            if not hits:
                return "nothing found"
            return "; ".join(f"{t}: https://en.wikipedia.org/wiki/{urllib.parse.quote(t.replace(' ', '_'))}" for t in hits)
        return Action(f"Search Wikipedia for \u201c{words}\u201d (Wikipedia sees the words and this computer's internet address)", do, Level.PRIVILEGED)

    def _json(self, url: str) -> tuple[str, str]:
        if not self.public(urllib.parse.urlsplit(url).hostname):
            raise ToolError("I can't reach Wikipedia")
        request = urllib.request.Request(url, headers={"User-Agent": AGENT})
        try:
            with self.opener(request, timeout=TIMEOUT) as r:
                return url, r.read(MOST_BYTES).decode("utf-8", errors="replace")
        except Exception as e:
            raise ToolError(f"the search did not work ({type(e).__name__})") from None

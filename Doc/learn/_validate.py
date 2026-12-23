"""Check one learning chapter: self-contained, well-formed, has diagrams. Exit 1 on problems."""

import re
import sys
from html.parser import HTMLParser
from pathlib import Path

VOID = {
    "meta",
    "link",
    "br",
    "hr",
    "img",
    "input",
    "path",
    "rect",
    "circle",
    "line",
    "polygon",
    "ellipse",
    "polyline",
    "stop",
    "use",
}


class Checker(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.problems: list[str] = []
        self.svgs = 0
        self.h2 = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "script":
            self.problems.append("script tag not allowed")
        if tag == "svg":
            self.svgs += 1
        if tag == "h2":
            self.h2 += 1
        for key in ("src", "href"):
            v = a.get(key) or ""
            if v.startswith(("http://", "https://", "//")):
                self.problems.append(f"external resource: {v}")
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass  # self-closing svg shapes such as <path .../>

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.problems.append(f"mismatched </{tag}> (open: {self.stack[-3:]})")
        else:
            self.stack.pop()


def main(path: str) -> int:
    text = Path(path).read_text(encoding="utf-8")
    c = Checker()
    c.feed(text)
    problems = list(c.problems)
    if c.stack:
        problems.append(f"unclosed tags: {c.stack}")
    if c.svgs < 2:
        problems.append(f"need at least 2 svg diagrams, found {c.svgs}")
    if c.h2 < 3:
        problems.append(f"need at least 3 h2 sections, found {c.h2}")
    if "CHAPTER TITLE" in text or "PREV.html" in text or "NEXT.html" in text:
        problems.append("template placeholders left in file")
    if "Check yourself" not in text:
        problems.append("missing 'Check yourself' questions")
    if re.search(r"url\(\s*['\"]?https?:", text):
        problems.append("external url() in css")
    words = len(re.sub(r"<[^>]+>", " ", text).split())
    print(f"{path}: {words} words, {c.svgs} svgs, {c.h2} sections")
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

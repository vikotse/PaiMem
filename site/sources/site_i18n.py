"""Merge matching localized documents into one HTML page (standard library only).

Chinese remains readable without JavaScript. English text and attributes are
embedded as JSON; language.js updates existing nodes to preserve interactions.
"""
from __future__ import annotations

import html
import json
import re
from html.parser import HTMLParser

VOID = set("area base br col embed hr img input link meta param source track wbr".split())


class Element:
    def __init__(self, tag, attrs=()):
        self.tag = tag
        self.attrs = dict(attrs)
        self.children = []

    def text(self, value):
        if self.children and isinstance(self.children[-1], str):
            self.children[-1] += value
        else:
            self.children.append(value)

    def elements(self):
        return [child for child in self.children if isinstance(child, Element)]

    def slots(self):
        values = [""]
        for child in self.children:
            if isinstance(child, str):
                values[-1] += child
            else:
                values.append("")
        return values

    def inner(self):
        return "".join(child if isinstance(child, str) else child.serialize() for child in self.children)

    def serialize(self):
        attrs = "".join(" " + key + ("" if value is None else '="' + html.escape(value, quote=True) + '"') for key, value in self.attrs.items())
        start = "<" + self.tag + attrs + ">"
        return start if self.tag in VOID else start + self.inner() + "</" + self.tag + ">"


class Document(HTMLParser):
    def __init__(self, source):
        super().__init__(convert_charrefs=False)
        self.root = Element("document")
        self.stack = [self.root]
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        node = Element(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                self.stack = self.stack[:index]
                break

    def handle_data(self, data):
        self.stack[-1].text(data)

    def handle_entityref(self, name):
        self.handle_data("&" + name + ";")

    def handle_charref(self, name):
        self.handle_data("&#" + name + ";")


def merge_locales(chinese, english):
    zh = Document(chinese).root.elements()[0]
    en = Document(english).root.elements()[0]
    translations = {}

    def normalize(node):
        if "href" in node.attrs:
            node.attrs["href"] = re.sub(r"(index|article)\.en\.html", r"\1.html", node.attrs["href"])
        if node.tag == "link" and node.attrs.get("rel") == "alternate":
            language = node.attrs.get("hreflang")
            base = node.attrs["href"].split("?")[0]
            node.attrs["href"] = base + ("?lang=en" if language == "en" else "?lang=zh" if language == "zh-CN" else "")
        for child in node.elements():
            normalize(child)

    normalize(zh)
    normalize(en)

    def merge(left, right):
        if left.tag != right.tag:
            raise ValueError(f"Cannot merge {left.tag} with {right.tag}")
        if left.tag in {"script", "style"}:
            return
        entry = {}
        attrs = {}
        for key in sorted(left.attrs.keys() | right.attrs.keys()):
            if left.tag == "html" and key == "lang":
                continue
            if key == "aria-current" and "data-language" in left.attrs:
                continue
            if left.attrs.get("rel") == "canonical" or left.attrs.get("property") == "og:url":
                continue
            if left.attrs.get(key) != right.attrs.get(key):
                attrs[key] = right.attrs.get(key)
        if attrs:
            entry["attrs"] = attrs
        a, b = left.elements(), right.elements()
        if [child.tag for child in a] != [child.tag for child in b]:
            entry["html"] = right.inner()
        else:
            text = {str(i): html.unescape(y) for i, (x, y) in enumerate(zip(left.slots(), right.slots())) if x != y and (x.strip() or y.strip())}
            if text:
                entry["text"] = text
        if entry:
            key = "t" + str(len(translations) + 1)
            left.attrs["data-i18n"] = key
            translations[key] = entry
        if "html" not in entry:
            for x, y in zip(a, b):
                merge(x, y)

    merge(zh, en)
    zh.attrs["lang"] = "zh-CN"
    body = next(node for node in zh.elements() if node.tag == "body")
    data = Element("script", [("type", "application/json"), ("id", "page-translations")])
    data.text(json.dumps(translations, ensure_ascii=False, indent=2).replace("<", "\\u003c"))
    body.children.extend(["\n", data, "\n"])
    return "<!doctype html>\n" + zh.serialize() + "\n"

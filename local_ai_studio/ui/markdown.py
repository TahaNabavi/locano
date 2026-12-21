"""Markdown → Qt rich-text renderer for chat and playground output.

* CommonMark + tables + strikethrough via markdown-it-py (raw HTML disabled,
  so model output can never inject markup or scripts into the document).
* Fenced code blocks are highlighted with Pygments (inline styles, no external
  stylesheet) and get a Copy link (``copycode:N``) handled by the chat widget.
* Display math (``$$ … $$``) is presented as a clearly labelled source block in
  monospace. It is *not* typeset mathematics; the README documents this limit.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name
from pygments.util import ClassNotFound

from .theme import active_palette

_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)


@dataclass
class RenderedMarkdown:
    html: str
    code_blocks: list[str] = field(default_factory=list)


def _escape(text: str) -> str:
    return html.escape(text, quote=False)


def _highlight(code: str, language: str) -> str:
    lang = (language or "").strip().lower()
    lexer: Any
    try:
        lexer = get_lexer_by_name(lang) if lang else TextLexer()
    except ClassNotFound:
        lexer = TextLexer()
    try:
        formatter = HtmlFormatter(nowrap=True, noclasses=True, style="monokai")
        return highlight(code, lexer, formatter).rstrip("\n")
    except Exception:
        return _escape(code)


def _md(env: dict[str, Any]) -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": False, "breaks": True, "linkify": False, "typographer": False})
    try:
        md.enable(["table", "strikethrough"])
    except Exception:
        pass

    def fence(tokens: list[Any], idx: int, options: Any, _env: dict[str, Any]) -> str:
        token = tokens[idx]
        info = (token.info or "").strip()
        lang = info.split()[0] if info else ""
        lang = re.sub(r"[^A-Za-z0-9_+#.-]", "", lang)[:24]
        code = token.content or ""
        index = len(env["code_blocks"])
        env["code_blocks"].append(code.rstrip("\n"))
        p = active_palette()
        label = lang.lower() if lang else "text"
        highlighted = _highlight(code.rstrip("\n"), lang)
        return (
            f'<table width="100%" cellspacing="0" cellpadding="0" bgcolor="{p.bg}" '
            f'style="margin-top: 6px; margin-bottom: 10px;">'
            f'<tr><td style="padding: 7px 12px 0px 12px; color: {p.text3}; font-family: \'Consolas\', monospace; '
            f'font-size: 8.5pt;">{_escape(label)}</td>'
            f'<td align="right" style="padding: 7px 12px 0px 12px;"><a href="copycode:{index}" '
            f'style="color: {p.accent_hover}; text-decoration: none; font-size: 8.5pt;">Copy</a></td></tr>'
            f'<tr><td colspan="2" style="padding: 6px 12px 11px 12px;">'
            f'<pre style="margin: 0px; font-family: \'Consolas\', monospace; font-size: 9.2pt; '
            f'color: {p.text};">{highlighted}</pre></td></tr></table>'
        )

    def code_inline(tokens: list[Any], idx: int, options: Any, _env: dict[str, Any]) -> str:
        p = active_palette()
        content = _escape(tokens[idx].content)
        return (
            f'<code style="background-color: {p.elevated}; color: {p.text}; '
            f'font-family: \'Consolas\', monospace; font-size: 9pt;">&nbsp;{content}&nbsp;</code>'
        )

    def blockquote_open(tokens: list[Any], idx: int, options: Any, _env: dict[str, Any]) -> str:
        p = active_palette()
        return (
            f'<table width="100%" cellspacing="0" cellpadding="0" style="margin-top: 5px; margin-bottom: 5px;">'
            f'<tr><td width="3" bgcolor="{p.accent_border}"></td>'
            f'<td style="padding-left: 10px; color: {p.text2};">'
        )

    def blockquote_close(tokens: list[Any], idx: int, options: Any, _env: dict[str, Any]) -> str:
        return "</td></tr></table>"

    def table_open(tokens: list[Any], idx: int, options: Any, _env: dict[str, Any]) -> str:
        return '<table width="100%" cellspacing="0" cellpadding="5" style="margin-top: 6px; margin-bottom: 8px;">'

    def th_open(tokens: list[Any], idx: int, options: Any, _env: dict[str, Any]) -> str:
        p = active_palette()
        align = tokens[idx].attrGet("style") or ""
        return (
            f'<th style="text-align: left; {align} background-color: {p.elevated}; color: {p.text}; '
            f'padding: 6px 8px; border-bottom: 1px solid {p.border};">'
        )

    def td_open(tokens: list[Any], idx: int, options: Any, _env: dict[str, Any]) -> str:
        p = active_palette()
        align = tokens[idx].attrGet("style") or ""
        return (
            f'<td style="{align} padding: 5px 8px; border-bottom: 1px solid {p.border_soft};">'
        )

    def link_open(tokens: list[Any], idx: int, options: Any, _env: dict[str, Any]) -> str:
        p = active_palette()
        href = tokens[idx].attrGet("href") or "#"
        safe = _safe_href(href)
        return f'<a href="{html.escape(safe, quote=True)}" style="color: {p.accent_hover}; text-decoration: none;">'

    def image(tokens: list[Any], idx: int, options: Any, _env: dict[str, Any]) -> str:
        # Images are not fetched (privacy + offline); show alt text instead.
        alt = tokens[idx].content or "image"
        return f'<span style="color: {active_palette().text3};">[image: {_escape(alt)}]</span>'

    md.renderer.rules.update({
        "fence": fence,
        "code_inline": code_inline,
        "blockquote_open": blockquote_open,
        "blockquote_close": blockquote_close,
        "table_open": table_open,
        "th_open": th_open,
        "td_open": td_open,
        "link_open": link_open,
        "image": image,
    })
    return md


def _safe_href(href: str) -> str:
    low = href.strip().lower()
    if low.startswith(("http://", "https://", "mailto:", "copycode:")):
        return href.strip()
    return "#"


def markdown_css() -> str:
    p = active_palette()
    return f"""
p {{ margin-top: 4px; margin-bottom: 8px; line-height: 140%; }}
h1 {{ font-size: 16pt; font-weight: 700; margin-top: 10px; margin-bottom: 6px; color: {p.text}; }}
h2 {{ font-size: 13.5pt; font-weight: 700; margin-top: 10px; margin-bottom: 5px; color: {p.text}; }}
h3 {{ font-size: 11.5pt; font-weight: 600; margin-top: 8px; margin-bottom: 4px; color: {p.text}; }}
h4, h5, h6 {{ font-size: 10.5pt; font-weight: 600; margin-top: 6px; margin-bottom: 3px; color: {p.text}; }}
ul, ol {{ margin-top: 2px; margin-bottom: 6px; }}
li {{ margin-top: 2px; margin-bottom: 2px; }}
hr {{ color: {p.border}; background-color: {p.border}; }}
a {{ color: {p.accent_hover}; text-decoration: none; }}
strong {{ color: {p.text}; font-weight: 700; }}
em {{ color: {p.text}; }}
"""


def render_markdown(text: str, *, enabled: bool = True) -> RenderedMarkdown:
    if not text:
        return RenderedMarkdown("")
    if not enabled:
        plain = html.escape(text).replace("\n", "<br>")
        return RenderedMarkdown(f'<div style="line-height: 140%;">{plain}</div>')

    math_blocks: list[str] = []

    def replace_math(match: re.Match[str]) -> str:
        source = match.group(1).strip()
        index = len(math_blocks)
        math_blocks.append(source)
        return f"\n\nMATHBLOCK{index}TOKEN\n\n"

    body = _MATH_RE.sub(replace_math, text)
    env: dict[str, Any] = {"code_blocks": []}
    md = _md(env)
    try:
        rendered = md.render(body, env)
    except Exception:
        return RenderedMarkdown(
            '<div style="line-height: 140%;">' + html.escape(text).replace("\n", "<br>") + "</div>"
        )
    if math_blocks:
        p = active_palette()
        for index, source in enumerate(math_blocks):
            block = (
                f'<table width="100%" cellspacing="0" cellpadding="0" bgcolor="{p.bg}" '
                f'style="margin-top: 6px; margin-bottom: 10px;">'
                f'<tr><td style="padding: 7px 12px 0px 12px; color: {p.text3}; font-size: 8.5pt;">'
                f'Math · source</td></tr>'
                f'<tr><td style="padding: 5px 12px 11px 12px; color: {p.text}; '
                f'font-family: \'Consolas\', monospace; font-size: 9.6pt;">'
                + html.escape(source).replace("\n", "<br>")
                + "</td></tr></table>"
            )
            token = f"MATHBLOCK{index}TOKEN"
            rendered = rendered.replace(f"<p>{token}</p>\n", block)
            rendered = rendered.replace(f"<p>{token}</p>", block)
            rendered = rendered.replace(token, block)
    return RenderedMarkdown(rendered, list(env["code_blocks"]))

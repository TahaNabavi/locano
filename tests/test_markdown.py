"""Markdown → rich text rendering: code, tables, math fallback and XSS safety."""

from __future__ import annotations

from local_ai_studio.ui.markdown import RenderedMarkdown, markdown_css, render_markdown


def test_empty_input():
    rendered = render_markdown("")
    assert rendered.html == ""
    assert rendered.code_blocks == []


def test_basic_blocks_and_inline_formatting():
    rendered = render_markdown(
        "# Title\n\nSome **bold** and *italic* and ~~gone~~ text.\n\n- one\n- two\n\n> quoted"
    )
    html = rendered.html
    assert "Title" in html
    assert "<strong>bold</strong>" in html
    assert "<em>italic</em>" in html
    assert "<s>gone</s>" in html
    assert html.count("<li>") == 2
    assert "quoted" in html


def test_fenced_code_block_gets_language_label_highlight_and_copy_link():
    text = "Example:\n\n```python\ndef add(a, b):\n    return a + b\n```\n\nAnd `inline`."
    rendered = render_markdown(text)
    assert rendered.code_blocks == ["def add(a, b):\n    return a + b"]
    assert "python" in rendered.html
    assert 'href="copycode:0"' in rendered.html
    assert "Copy" in rendered.html
    # Pygments emits inline-styled spans for keywords.
    assert "style=" in rendered.html
    assert "return" in rendered.html
    assert "inline" in rendered.html


def test_multiple_code_blocks_are_numbered():
    rendered = render_markdown("```\nfirst\n```\n\n```json\n{\"a\": 1}\n```")
    assert rendered.code_blocks == ["first", '{"a": 1}']
    assert 'href="copycode:0"' in rendered.html
    assert 'href="copycode:1"' in rendered.html


def test_unknown_language_falls_back_gracefully():
    rendered = render_markdown("```not-a-real-lexer\nplain text\n```")
    assert rendered.code_blocks == ["plain text"]
    assert 'href="copycode:0"' in rendered.html
    assert "plain text" in rendered.html


def test_code_content_is_escaped():
    rendered = render_markdown('```html\n<script>alert("x")</script>\n```')
    assert rendered.code_blocks == ['<script>alert("x")</script>']
    assert "<script>" not in rendered.html
    assert "&lt;" in rendered.html
    assert "script" in rendered.html


def test_raw_html_is_not_rendered():
    rendered = render_markdown("Hello <script>alert(1)</script> <img src=x onerror=alert(2)> world")
    assert "<script>" not in rendered.html
    assert "<img" not in rendered.html
    assert "&lt;script&gt;" in rendered.html


def test_dangerous_links_are_neutralised():
    from local_ai_studio.ui.markdown import _safe_href

    rendered = render_markdown("[ok](https://example.com/a)")
    assert 'href="https://example.com/a"' in rendered.html

    rendered = render_markdown("[bad](javascript:alert(1))")
    assert 'href="javascript:' not in rendered.html
    assert "<a " not in rendered.html

    assert _safe_href("javascript:alert(1)") == "#"
    assert _safe_href("data:text/html,<b>") == "#"
    assert _safe_href("  https://example.com ") == "https://example.com"
    assert _safe_href("mailto:a@b.c") == "mailto:a@b.c"
    assert _safe_href("copycode:2") == "copycode:2"


def test_images_show_alt_text_instead_of_fetching():
    rendered = render_markdown("![a tiny cat](https://example.com/cat.png)")
    assert "<img" not in rendered.html
    assert "[image: a tiny cat]" in rendered.html


def test_tables_render():
    text = "| Name | Value |\n| --- | --- |\n| alpha | 1 |\n| beta | 2 |"
    rendered = render_markdown(text)
    assert "<table" in rendered.html
    assert "<th" in rendered.html
    assert "alpha" in rendered.html
    assert "<td" in rendered.html


def test_display_math_is_labelled_source_and_escaped():
    rendered = render_markdown("Euler:\n\n$$\ne^{i\\pi} + 1 = 0 < 2\n$$\n\nDone.")
    assert "Math · source" in rendered.html
    assert "e^{i\\pi} + 1 = 0 &lt; 2" in rendered.html
    assert "Euler" in rendered.html and "Done" in rendered.html
    assert "$$" not in rendered.html


def test_single_dollar_math_is_left_as_text():
    rendered = render_markdown("It costs $5 and $7 total.")
    assert "Math · source" not in rendered.html
    assert "$5" in rendered.html


def test_markdown_disabled_escapes_and_keeps_line_breaks():
    rendered = render_markdown("# Title\n\n<b>raw</b> & **stars**", enabled=False)
    assert "<h1>" not in rendered.html
    assert "<strong>" not in rendered.html
    assert "&lt;b&gt;raw&lt;/b&gt; &amp; **stars**" in rendered.html
    assert "<br>" in rendered.html
    assert rendered.code_blocks == []


def test_markdown_css_uses_active_palette():
    css = markdown_css()
    assert "p {" in css
    assert "color:" in css


def test_rendered_markdown_dataclass_defaults():
    rendered = RenderedMarkdown("x")
    assert rendered.code_blocks == []

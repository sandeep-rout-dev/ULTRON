"""Browser pages for the check: the same contents as the windows, and short pages as they look today (settings, editor, mail,
article, shop, chat, search, document)."""
from __future__ import annotations

import random
import re
from html import escape as E

from . import texts as T
from .contents import Maker


def shell(css: str, body: str, w: int, back: str, ink: str, font: str, size: str) -> str:
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>page</title><style>*{{box-sizing:border-box}}html,body{{margin:0;background:{back}}}'
            f'body{{width:{w}px;color:{ink};font:{size} {font};overflow:hidden}}{css}</style></head><body>{body}</body></html>')


def core_page(w: dict) -> tuple[str, int, int]:
    """One of the windows (contents.py) as a page: same places, same fonts and sizes."""
    c, out = w["colours"], []
    pt = w["font"][1]
    for it in w["items"]:
        at = f'left:{it.get("x", 0):.1f}px;top:{it.get("y", 0):.1f}px;'
        if it["t"] == "menu":
            out.append('<div class="a" style="left:0;top:4px;display:flex">' + "".join(f'<div data-t="menu" style="padding:2px 8px">{E(t)}</div>' for t in it["words"]) + "</div>")
        elif it["t"] == "label":
            more = (f'font-size:{it["size"]}pt;' if it.get("size") else "") + ("font-weight:bold;" if it.get("bold") else "") + (f'color:{c["grey"]};' if it.get("grey") else "")
            out.append(f'<div class="a" data-t="label" style="{at}{more}">{E(it["text"])}</div>')
        elif it["t"] == "para":
            out.append(f'<div class="a" style="{at}">' + "".join(f'<div data-t="para">{E(t)}</div>' for t in it["lines"]) + "</div>")
        elif it["t"] == "list":
            out.append(f'<div class="a f" style="{at}width:{it["w"]:.0f}px">' + "".join(f'<div data-t="list" style="padding:0 3px;{"background:#0078D7;color:#fff" if i == it["on"] else ""}">{E(t)}</div>' for i, t in enumerate(it["lines"])) + "</div>")
        elif it["t"] == "edit":
            out.append(f'<div class="a f" style="{at}width:{it["w"]:.0f}px;padding:2px 3px">' + "".join(f'<div data-t="edit">{E(t)}</div>' for t in it["lines"]) + "</div>")
        elif it["t"] == "check":
            out.append(f'<div class="a" style="{at}"><input type="checkbox" {"checked" if it["on"] else ""} style="vertical-align:middle;margin:0 6px 0 0"><span data-t="check">{E(it["text"])}</span></div>')
        elif it["t"] == "button":
            out.append(f'<div class="a f" data-t="button" style="{at}width:{it["w"]:.0f}px;height:{it["h"]:.0f}px;text-align:center;padding-top:5px">{E(it["text"])}</div>')
    back = c["back"] if w["layout"] in ("text", "table") else c["panel"]
    css = f'.a{{position:absolute;white-space:pre}}.f{{background:{c["field"]};border:1px solid {c["line"]}}}'
    return shell(css, "".join(out), round(w["w"]), back, c["ink"], f'"{w["font"][0]}"', f"{pt}pt"), round(w["w"]), round(w["h"] + 14)


# ---------------------------------------------------------------- pages as they look today
WORDS = {"py": r"\b(import|from|def|return|class|for|in|if|or|and|not|with|as|yield|assert|None|str|int|list|dict|len|sum|print|open|all|enumerate)\b",
         "js": r"\b(const|let|function|return|if|require|process|module|exports|Date|console)\b"}


def coloured(line: str, kind: str, dark: bool) -> str:
    key, text, note, num = ("#569CD6", "#CE9178", "#6A9955", "#B5CEA8") if dark else ("#0000FF", "#A31515", "#008000", "#098658")
    if re.match(r"\s*(#|//)", line):
        return f'<span style="color:{note}">{E(line)}</span>'
    out, last = [], 0
    for m in re.finditer(r"(\"\"\".*?\"\"\"|f?\"[^\"]*\"|'[^']*'|`[^`]*`)|" + WORDS[kind] + r"|\b(\d[\d.]*)\b", line):
        out.append(E(line[last:m.start()]))
        out.append(f'<span style="color:{text if m[1] else key if m[2] else num}">{E(m[0])}</span>')
        last = m.end()
    return "".join(out) + E(line[last:])


NAV = ["System", "Bluetooth & devices", "Network & internet", "Personalisation", "Apps", "Accounts", "Time & language", "Gaming", "Accessibility", "Privacy & security", "Windows Update"]


def settings(m, dark, n=9):
    back, card, ink, grey, line, on = ("#202020", "#2B2B2B", "#FFFFFF", "#C5C5C5", "#1D1D1D", "#2D2D2D") if dark else ("#F3F3F3", "#FBFBFB", "#1A1A1A", "#5C5C5C", "#E5E5E5", "#EAEAEA")
    nav = m.r.sample(NAV, n + 2) if n < 9 else ["System", "Bluetooth & devices", "Network & internet", "Personalisation", "Apps", "Accounts", "Time & language", "Gaming", "Accessibility", "Privacy & security", "Windows Update"]
    rows = "".join(f'<div class="c"><div><div>{E(a)}</div><div class="s">{E(b)}</div></div><div class="v">{E(c)}</div></div>' for a, b, c in m.r.sample(T.SETTINGS, n))
    css = (f'.n{{position:absolute;left:12px;top:60px;width:230px}}.n div{{padding:8px 12px;border-radius:4px}}.n div:first-child{{background:{on}}}.m{{position:absolute;left:270px;top:20px;width:700px}}'
           f'h1{{font-size:28px;font-weight:600;margin:0 0 16px}}.c{{display:flex;justify-content:space-between;align-items:center;background:{card};border:1px solid {line};border-radius:4px;margin:3px 0;padding:11px 16px}}'
           f'.s{{font-size:12px;color:{grey};margin-top:1px}}.v{{color:{grey}}}')
    return shell(css, f'<div style="padding:16px 24px;font-size:12px">Settings</div><div class="n">{"".join(f"<div>{E(a)}</div>" for a in nav)}</div><div class="m"><h1>System</h1>{rows}</div>', 1000, back, ink,
                 '"Segoe UI Variable","Segoe UI"', "14px"), 1000, max(690 if n == 9 else 0, 90 + n * 66)


def editor(m, dark, kind="py", n=27):
    back, side, ink, num, bar, tab = ("#1E1E1E", "#252526", "#D4D4D4", "#858585", "#007ACC", "#2D2D2D") if dark else ("#FFFFFF", "#F3F3F3", "#000000", "#237893", "#007ACC", "#ECECEC")
    code = {"py": T.CODE_PY, "js": T.CODE_JS}[kind]
    first = 0 if n >= 26 else m.r.randrange(len(code) - n)
    code = code[first:first + n]
    lines = "".join(f'<div class="l"><div class="g">{i + first}</div><div class="k">{coloured(t, kind, dark) or " "}</div></div>' for i, t in enumerate(code, 1))
    tree = "".join(f"<div>{E(t)}</div>" for t in m.r.sample(T.FILES, 14 if n > 14 else n - 2))
    css = (f'.side{{position:absolute;left:0;top:35px;width:230px;height:{560 if n > 14 else n * 19 + 24}px;background:{side};font-size:13px;color:{"#CCCCCC" if dark else "#3B3B3B"};padding:8px 0 0 20px;line-height:22px}}'
           f'.tabs{{position:absolute;left:230px;top:0;height:35px;font-size:13px;display:flex;background:{side}}}.tabs div{{padding:9px 22px}}.tabs div:first-child{{background:{back}}}'
           f'.code{{position:absolute;left:230px;top:43px;font:14px/19px Consolas}}.l{{display:flex;height:19px}}.g{{width:52px;text-align:right;color:{num};padding-right:22px}}.k{{white-space:pre}}'
           f'.bar{{position:absolute;left:0;top:{595 if n > 14 else n * 19 + 59}px;width:1000px;height:24px;background:{bar};color:#fff;font-size:12px;display:flex;gap:26px;padding:4px 12px}}')
    bar_text = "".join(f"<div>{E(t)}</div>" for t in ["main*", "0 errors, 3 warnings", "Ln 14, Col 27", "Spaces: 4", "UTF-8", "CRLF", "Python 3.12.8" if kind == "py" else "JavaScript"])
    return shell(css, f'<div style="position:absolute;left:20px;top:10px;font-size:11px">EXPLORER</div><div class="side">{tree}</div><div class="tabs"><div>report.{kind}</div><div>README.md</div><div>test_report.{kind}</div></div>'
                 f'<div class="code">{lines}</div><div class="bar">{bar_text}</div>', 1000, back, ink, '"Segoe UI"', "13px"), 1000, 619 if n > 14 else n * 19 + 83


def mail(m, dark, n=12):
    back, ink, grey, line, read = ("#111111", "#E8EAED", "#9AA0A6", "#2C2C2C", "#1B1B1B") if dark else ("#FFFFFF", "#202124", "#5F6368", "#ECEFF1", "#F2F6FC")
    rows = "".join(f'<div class="r" style="{"background:" + read if i % 3 else "font-weight:bold"}"><div class="w">{E(a)}</div><div class="b">{E(b)}<span style="color:{grey};font-weight:normal"> - {E(c)}</span></div><div class="d">{E(d)}</div></div>'
                   for i, (a, b, c, d) in enumerate(m.r.sample(T.MAILS, n)))
    css = f'.r{{display:flex;height:40px;align-items:center;border-bottom:1px solid {line};padding:0 16px}}.w{{width:170px}}.b{{width:690px;white-space:nowrap;overflow:hidden}}.d{{font-size:12px;width:90px;text-align:right}}'
    head = "".join(f'<div style="padding:12px 18px">{t}</div>' for t in ["Inbox", "Starred", "Sent", "Drafts (2)", "All Mail", "Spam"])
    return shell(css, f'<div style="display:flex;font-size:14px">{head}<div style="padding:12px 18px;color:{grey}">1-12 of 3,481</div></div>{rows}', 1000, back, ink, "Arial", "14px"), 1000, 60 + n * 40


def article(m, dark, n=5):
    back, ink, link, grey = ("#101418", "#EAECF0", "#88A3E8", "#A2A9B1") if dark else ("#FFFFFF", "#202122", "#3366CC", "#54595D")
    paras = []
    for _ in range(n):
        words = " ".join(m.sentence(60, 200) for _ in range(3)).split()
        for i in m.r.sample(range(len(words)), 4):
            words[i] = f'<span style="color:{link}">{E(words[i])}</span>' if words[i].isalpha() else E(words[i])
        paras.append("<p>" + " ".join(w if w.startswith("<span") else w for w in words) + "</p>")
    css = 'h1{font:28px Georgia;margin:18px 0 4px;border-bottom:1px solid #A2A9B1}p{margin:8px 0;line-height:22px}'
    return shell(css, f'<div style="position:absolute;left:40px;width:880px"><h1>{E(m.take("head", T.HEADINGS))}</h1><div style="font-size:12px;color:{grey}">Last edited on 3 December 2026, at 17:20 (UTC)</div>{"".join(paras)}</div>',
                 1000, back, ink, "Arial", "14px"), 1000, 640 if n == 5 else 90 + n * 110


def shop(m, dark, n=8):
    back, card, ink, grey, green = ("#0F1111", "#1C1F20", "#F0F2F2", "#A5ABAB", "#5CC48D") if dark else ("#FFFFFF", "#F7F8F8", "#0F1111", "#565959", "#007600")
    cards = "".join(f'<div class="c"><div style="font-size:15px;height:42px">{E(a)}</div><div style="font-size:12px;color:{grey}">{E(c)}</div><div style="font-size:21px;margin:6px 0">{E(b)}</div><div style="font-size:13px;color:{green}">{E(d)}</div>'
                    f'<div style="background:#C45500;color:#fff;border-radius:14px;padding:5px 14px;margin-top:9px;display:inline-block;font-size:13px">Add to cart</div></div>' for a, b, c, d in (T.SHOP if n == 8 else m.r.sample(T.SHOP, n)))
    css = f'.c{{width:225px;background:{card};padding:14px;margin:0 16px 16px 0;height:190px}}'
    return shell(css, f'<div style="padding:14px 20px;font-size:13px;color:{grey}">1-8 of over 2,000 results for "desk"</div><div style="display:flex;flex-wrap:wrap;margin-left:20px;width:980px">{cards}</div>', 1000, back, ink, "Arial", "14px"), 1000, 470 if n > 4 else 260


def chat(m, dark, n=12):
    back, mine, theirs, ink, ink2, grey = ("#0B141A", "#005C4B", "#202C33", "#E9EDEF", "#E9EDEF", "#8696A0") if dark else ("#EFEAE2", "#0A6CFF", "#FFFFFF", "#111B21", "#FFFFFF", "#667781")
    out = []
    start = 0 if n == 12 else m.r.randrange(len(T.CHAT) - n + 1)
    for who, text, when in T.CHAT[start:start + n]:
        me = who == "me"
        out.append(f'<div style="display:flex;justify-content:{"flex-end" if me else "flex-start"};margin:5px 24px"><div style="background:{mine if me else theirs};color:{ink2 if me else ink};border-radius:8px;padding:6px 10px">'
                   f'{"" if me else f"<div style=font-size:12.8px;color:#E542A3>{E(who)}</div>"}<div>{E(text)}</div><div style="font-size:11px;color:{"#D5E3FF" if me and not dark else grey};text-align:right">{when}</div></div></div>')
    return shell("", "".join(out), 760, back, ink, '"Segoe UI"', "14.2px"), 760, 790 if n == 12 else 76 * n


def search(m, dark, n=6):
    back, ink, grey, link, green = ("#202124", "#E8EAED", "#BDC1C6", "#8AB4F8", "#BDC1C6") if dark else ("#FFFFFF", "#202124", "#4D5156", "#1A0DAB", "#4D5156")
    out = []
    for i in range(n):
        t = m.sentence(40, 75)
        site = m.r.choice(["docs.example.net", "www.example.org", "forum.example.com", "help.example.in"]) + " > " + m.r.choice(["guide", "wiki", "questions", "how-to"]) + " > " + m.r.choice(["install", "2026", "tips-11", "faq"])
        out.append(f'<div style="margin:0 0 26px"><div style="font-size:12px;color:{green}">{E(site)}</div><div style="font-size:20px;color:{link};margin:4px 0">{E(t[:62].rsplit(" ", 1)[0])}</div>'
                   f'<div style="color:{grey};line-height:22px;width:652px">{m.r.randint(1, 28)} {m.r.choice(["Nov", "Oct", "Jan"])} 2026 - {E(m.sentence(90, 200))}</div></div>')
    return shell("", f'<div style="position:absolute;left:60px;top:20px;width:700px"><div style="font-size:14px;color:{grey};margin-bottom:20px">About 1,18,00,000 results (0.41 seconds)</div>{"".join(out)}</div>', 900, back, ink, "Arial", "14px"), 900, 740 if n == 6 else 60 + n * 130


def document(m, dark, n=6):
    back, ink, head, grey = ("#262626", "#FFFFFF", "#8FAADC", "#BFBFBF") if dark else ("#FFFFFF", "#000000", "#2F5496", "#595959")
    rows = "".join(f"<tr><td>{E(m.take('people', T.PEOPLE))}</td><td>{m.date()[:10]}</td><td style='text-align:right'>{m.r.uniform(100, 99999):,.2f}</td><td>{m.r.choice(['paid', 'open', 'late', 'sent'])}</td></tr>" for _ in range(n))
    paras = "".join(f"<p>{E(m.sentence(120, 220))} {E(m.sentence(60, 160))}</p>" for _ in range((n + 1) // 2))
    css = f'h1{{font:16pt "Calibri Light",Calibri;color:{head};margin:14px 0 4px}}h2{{font:13pt "Calibri Light",Calibri;color:{head};margin:12px 0 2px}}p{{margin:0 0 9px;line-height:1.08}}td,th{{border:1px solid {grey};padding:3px 9px;text-align:left}}table{{border-collapse:collapse}}'
    return shell(css, f'<div style="position:absolute;left:70px;top:16px;width:640px"><h1>{E(m.take("head", T.HEADINGS))}</h1>{paras}<h2>{E(m.take("head", T.HEADINGS))}</h2><table><tr><th>Name</th><th>Date</th><th>Amount (Rs)</th><th>State</th></tr>{rows}</table>'
                 f'<p style="margin-top:12px;font-style:italic;color:{grey}">Prepared by {E(m.take("people", T.PEOPLE))}, page 1 of 4</p></div>', 800, back, ink, "Calibri", "11pt"), 800, 610 if n == 6 else 190 + 95 * ((n + 1) // 2) + 26 * n


def small(n: int = 12, seed: int = 41):
    """Short pages as they look today, each with its own text; every second one dark."""
    kinds = [("settings", settings, 3), ("editor-py", editor, 9), ("mail", mail, 4), ("article", article, 1), ("shop", shop, 3), ("chat", chat, 5), ("search", search, 2), ("document", document, 2),
             ("editor-js", lambda m, d, k: editor(m, d, "js", k), 9), ("chat", chat, 5), ("mail", mail, 4), ("settings", settings, 3)]
    out, themes = [], random.Random(f"{seed} pages").sample([bool(i % 2) for i in range(n)], n)
    for i in range(n):
        layout, make, k = kinds[i % len(kinds)]
        page, w, h = make(Maker(f"{seed} page {i}"), themes[i], n=k) if layout != "editor-js" else make(Maker(f"{seed} page {i}"), themes[i], k)
        out.append({"name": f"P{i:02d}", "layout": layout, "dark": themes[i], "font": None, "html": page, "w": w, "h": h})
    return out

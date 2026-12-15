import bz2

import pytest

from ultron.agents.tools.base import ToolError
from ultron.knowledge import Encyclopedia, build, lookup_tool
from ultron.knowledge.wikitext import lead, sentences

JAPAN = """{{Infobox country|name=Japan|capital=[[Tokyo]]}}
'''Japan''' ({{lang|ja|日本}}) is an [[island]] [[country]] in [[East Asia]].<ref>{{cite web|url=x}}</ref> \
Its [[capital city|capital]] is [[Tokyo]]. About 125 million people live there.
[[File:Flag of Japan.svg|thumb|The [[flag]] of Japan]]
== History ==
Japan has a long history. Tokyo is not mentioned in the lead here by accident."""

PAGES = {
    "Japan": JAPAN,
    "Capital city": "A '''capital city''' is the city where a country's government is. For example, [[Paris]] is the capital of [[France]].",
    "France": "'''France''' is a country in [[Western Europe]]. Its capital is [[Paris]]. People there speak French.",
    "Jupiter": "'''Jupiter''' is the largest [[planet]] in the [[Solar System]]. It is the fifth planet from the [[Sun]].",
    "William Shakespeare": "'''William Shakespeare''' (1564-1616) was an English writer. He wrote ''[[Romeo and Juliet]]'' and many other plays.",
    "Mercury": "'''Mercury''' may refer to: a planet, a metal, or a god.",
    "Shakespeare": "#REDIRECT [[William Shakespeare]]",
    "Talk:Japan": "not an article",
}


def page(title, text):
    ns = "1" if ":" in title else "0"
    red = '<redirect title="William Shakespeare" />' if text.startswith("#REDIRECT") else ""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"<page><title>{title}</title><ns>{ns}</ns>{red}<revision><text>{text}</text></revision></page>"


@pytest.fixture(scope="module")
def book(tmp_path_factory):
    d = tmp_path_factory.mktemp("wiki")
    xml = '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">' + "".join(page(t, x) for t, x in PAGES.items()) + "</mediawiki>"
    (d / "dump.xml.bz2").write_bytes(bz2.compress(xml.encode("utf-8")))
    counts = build(d / "dump.xml.bz2", d / "wiki.db", report=lambda s: None)
    assert counts == {"articles": 5, "redirects": 1, "skipped": 1}      # Mercury only lists meanings
    return Encyclopedia(d / "wiki.db")


def test_markup_is_removed():
    text = lead(JAPAN)
    assert text.startswith("Japan is an island country in East Asia. Its capital is Tokyo.")
    assert not any(c in text for c in "{}[]<>|'") and "History" not in text and "flag" not in text


def test_sentences_keep_abbreviations_together():
    assert sentences("Dr. Smith lives in Pune. He is a doctor. Hi.") == ["Dr. Smith lives in Pune.", "He is a doctor."]


@pytest.mark.parametrize("query, expect", [
    ("capital of Japan", "Japan: The capital of Japan is Tokyo."),
    ("Japan", "Japan: Japan is an island country in East Asia."),
    ("what is the capital of France", "France: Its capital is Paris."),
    ("largest planet", "Jupiter: Jupiter is the largest planet in the Solar System."),
    ("who wrote Romeo and Juliet", "William Shakespeare: He wrote Romeo and Juliet and many other plays."),
    ("Shakespeare", "William Shakespeare: William Shakespeare (1564-1616) was an English writer."),
    ("capital city", "Capital city: A capital city is the city where a country's government is."),
])
def test_lookup(book, query, expect):
    assert book.lookup(query) == expect


def test_nothing_found(book):
    with pytest.raises(ToolError, match="nothing about"):
        book.lookup("quantum zebra pancakes")
    with pytest.raises(ToolError, match="what to look up"):
        book.lookup("what is the")


def test_tool_needs_no_yes_and_changes_nothing(book):
    from ultron.security.policy import Level
    action = lookup_tool(book)("capital of Japan")
    assert action.level is Level.NORMAL and action.do() == "Japan: The capital of Japan is Tokyo."
    with pytest.raises(Exception):
        book.con.execute("DELETE FROM articles")                         # opened read-only


def test_infobox_fields_become_sentences():
    from ultron.knowledge.wikitext import infobox
    text = ("{{Infobox country\n| name = Chile\n| capital = [[Santiago, Chile|Santiago]]<ref>x</ref>\n"
            "| currency = [[Chilean peso|Peso]] ({{CLP}})\n| population_estimate = 19000000\n| official_languages = [[Spanish language|Spanish]]\n}}\n"
            "'''Chile''' is a country.")
    assert infobox(text, "Chile") == ["The capital of Chile is Santiago.", "The currency of Chile is Peso.",
                                      "The official language of Chile is Spanish."]
    assert infobox("No box here.", "X") == []


def test_practice_keeps_away_from_test_subjects():
    from ultron.training.instruction_tuning.knowledge_tasks import blocked, restate
    for title in ["Japan", "Tokyo", "Jupiter", "Romeo and Juliet", "William Shakespeare", "World War II", "Sun", "Mona Lisa",
                  "Volga", "Hamlet", "Lake Victoria", "Beijing"]:              # test v1, then test v2
        assert blocked(title), title
    for title in ["Uganda", "Danube", "Macbeth", "Cheetah", "Lake Tanganyika"]:
        assert not blocked(title), title
    assert restate("Japan: Its capital is Tokyo.") == "Japan's capital is Tokyo."
    assert restate("Kai Lee: He was a poet.") == "Kai Lee was a poet."


def test_practice_for_nothing_found(book):
    import random

    from ultron.training.instruction_tuning.knowledge_tasks import nothing
    ex = nothing(book, random.Random(1))
    assert ex.calls[0].startswith("lookup: ") and ex.results[0].startswith("error: I found nothing")
    assert any(p in ex.answer for p in ("couldn't find", "nothing about", "found nothing"))


def test_largest_city_that_is_the_capital():
    from ultron.knowledge.wikitext import infobox
    assert infobox("{{Infobox country|capital = [[Paris]]|largest_city = capital}}", "France") == [
        "The capital of France is Paris.", "The largest city of France is Paris."]
    assert infobox("{{Infobox country|largest_city = capital}}", "X") == []


def test_possessives_name_the_thing():
    from ultron.knowledge.encyclopedia import _words
    assert _words("What's Germany's capital?") == ["what", "germany", "capital"]
    assert _words("Germany’s capital") == ["germany", "capital"]


@pytest.mark.parametrize("wiki, plain", [
    ("It covers {{convert|50|km2|sqmi|abbr=on}}.", "It covers 50 square km."),
    ("Adults are {{convert|3|to|12|m}} long.", "Adults are 3 to 12 m long."),
    ("He is {{convert|5|ft|11|in|m}} tall.", "He is 5 feet 11 inches tall."),
    ("Most live at a depth of less than {{cvt|200|m|ft}}.", "Most live at a depth of less than 200 m."),
    ("It boils at {{convert|100|C|F}}.", "It boils at 100 \u00b0C."),
    ("A billion is 10<sup>9</sup>, a trillion 10<sup>12</sup>.", "A billion is 10^9, a trillion 10^12."),
    ("The area is in km<sup>2</sup>.", "The area is in km2."),
    ("Built {{circa|1200}}, called {{lang|fr|La Tour}}.", "Built around 1200, called La Tour."),
    ("{{Infobox|area={{convert|5|km2}}}}\nA {{nowrap|big {{small|red}}}} town.{{citation needed|date=May 2020}}", "A big red town."),
    ("Broken {{convert|5 text", "Broken"),
])
def test_numbers_and_words_inside_templates_are_kept(wiki, plain):
    from ultron.knowledge.wikitext import lead
    assert lead(wiki) == plain


def test_whole_article_text_for_pretraining():
    from ultron.knowledge.wikitext import article
    w = ("{{Infobox|x=1}}\nThe '''cat''' is a [[mammal|small mammal]].<ref>x</ref>\n\n== Body ==\nCats [[purr]].\n\n"
         "=== Sound ===\nThey meow.\n\n== Other websites ==\n* [http://a.b link]\n")
    assert article(w) == "The cat is a small mammal.\n\nCats purr.\n\nThey meow."
    assert article("Just text.") == "Just text."

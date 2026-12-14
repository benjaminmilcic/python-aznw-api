"""Tests for parsing the knowledge base and fixing links – no network."""

from app.links import LinkFixer, Routes
from app.rag.documents import load_documents, parse_markdown, portfolio_chunks

PAGE = """---
id: weather
title_de: Wetter
title_en: Weather
title_hr: Vrijeme
route: /gimmicks/weather
category: gimmick
summary: Weather forecast.
aliases: [forecast, Wetter]
subroutes:
  - { path: /gimmicks/recipes/recipe/:id, title_en: Single recipe }
source:
  - https://github.com/benjaminmilcic/aznw-routes/tree/new/src/app/pages/gimmicks/weather
---

# Weather (Gimmick)

## What is the Weather gimmick?
It shows the weather.

## How is it built?
Open-Meteo.
"""


def test_markdown_becomes_page_and_one_chunk_per_section():
    page, chunks = parse_markdown(PAGE)
    assert page.id == "weather" and page.titles["de"] == "Wetter"
    assert page.subroutes == ["/gimmicks/recipes/recipe/:id"]
    assert len(chunks) == 2
    first = chunks[0].text
    assert "Link: /gimmicks/weather" in first
    assert "Source code: https://github.com/benjaminmilcic/aznw-routes/tree/new/src/app/pages/gimmicks/weather" in first
    assert "## What is the Weather gimmick?" in first and "Open-Meteo" not in first


def test_portfolio_skips_hidden_projects_and_resolves_texts():
    projects = [
        {"id": "a", "title": "Webaro", "descKey": "p.desc", "stack": ["Angular"], "dialog": [
            {"type": "text", "parts": [{"key": "p.t1"}, {"text": "Codext GmbH", "href": "x"}, {"text": ".", "glue": True}]},
        ]},
        {"id": "b", "title": "Hidden", "descKey": "p.desc", "hidden": True},
    ]
    chunks = portfolio_chunks(projects, {"p": {"desc": "Dashboard", "t1": "Built for"}})
    assert [c.title for c in chunks] == ["Portfolio: Webaro", "Portfolio overview"]
    assert "Built for Codext GmbH." in chunks[0].text
    # The overview lists every visible project with its description, so general questions find them
    assert "- Webaro (/?project=a#portfolio): Dashboard" in chunks[1].text and "Codext GmbH" in chunks[1].text
    assert "Hidden" not in chunks[1].text
    # The link opens the portfolio section with the project's dialog
    assert "Link: /?project=a#portfolio" in chunks[0].text


def test_cv_links_for_every_language():
    from app.rag.documents import cv_links

    links = cv_links(["ai-chat-knowledge-base/a.md", "src/assets/cv/benjamin_milcic_cv_en.pdf"])
    assert links == {
        "de": "/assets/cv/benjamin_milcic_cv_de.pdf",
        "en": "/assets/cv/benjamin_milcic_cv_en.pdf",
        "hr": "/assets/cv/benjamin_milcic_cv_hr.pdf",
    }
    assert cv_links(["ai-chat-knowledge-base/a.md"]) == {}


def test_load_documents_ignores_files_without_frontmatter():
    pages, chunks = load_documents({"ai-chat-knowledge-base/a.md": PAGE.encode(), "ai-chat-knowledge-base/b.md": b"# no frontmatter"})
    assert [p.id for p in pages] == ["weather"]


ROUTES = Routes(
    ["/", "/gimmicks/weather", "/gimmicks/recipes/recipe/:id", "/#about"],
    {"weather": "/gimmicks/weather", "wetter": "/gimmicks/weather"},
)


def test_project_and_cv_links_stay():
    routes = Routes(["/", "/assets/cv/benjamin_milcic_cv_de.pdf"], {})
    assert routes.fix("/?project=webaro#portfolio") == "/?project=webaro#portfolio"
    assert routes.fix("/assets/cv/benjamin_milcic_cv_de.pdf") == "/assets/cv/benjamin_milcic_cv_de.pdf"


def test_valid_links_stay():
    assert ROUTES.fix("/gimmicks/weather") == "/gimmicks/weather"
    assert ROUTES.fix("/gimmicks/recipes/recipe/7") == "/gimmicks/recipes/recipe/7"
    assert ROUTES.fix("/#contact") == "/#contact"
    assert ROUTES.fix("https://github.com/x") == "https://github.com/x"


def test_invented_links_are_repaired():
    assert ROUTES.fix("https://benjamin-milcic.dev/gimmicks/weather") == "/gimmicks/weather"
    assert ROUTES.fix("/gimmicks/wetter") == "/gimmicks/weather"
    assert ROUTES.fix("/#kontakt") == "/#contact"
    assert ROUTES.fix("/ueber-mich") == "/#about"
    # nothing fits: no link at all instead of the home page
    assert ROUTES.fix("/nonsense") == ""


def test_link_fixer_handles_links_split_over_tokens():
    fixer = LinkFixer(ROUTES)
    tokens = ["Siehe [Kontakt", "formular](/", "#kon", "takt) und [Wetter](/gimmicks/", "wetter).", " Ende"]
    text = "".join(fixer.feed(t) for t in tokens) + fixer.flush()
    assert text == "Siehe [Kontaktformular](/#contact) und [Wetter](/gimmicks/weather). Ende"


def test_language_fallback_is_the_website_language():
    from app.chat import language_reminder

    assert "answer in German" in language_reminder("de")
    assert "answer in Croatian" in language_reminder("hr")
    assert "no recognizable language" not in language_reminder(None)


async def test_files_without_any_page_are_reported_instead_of_a_silent_empty_index():
    import pytest

    from app.rag.index import KnowledgeIndex

    class OldBranch:
        """Like branch new before the knowledge base: files, but none with frontmatter"""

        def describe(self):
            return "github:test@old"

        async def list_files(self):
            return {"ai-chat-knowledge-base/about.md": "v1"}

        async def read(self, path):
            return b"# no frontmatter"

    index = KnowledgeIndex("../aznw-routes")
    index.source = OldBranch()
    with pytest.raises(ValueError, match="no page"):
        await index.refresh()
    # Not stored, so the next check reads the files again
    assert index.versions == {}


def test_link_buttons_without_an_image_are_in_the_project_chunk():
    projects = [
        {"id": "solakon", "title": "Solakon", "descKey": "p.desc", "stack": ["Ionic"], "dialog": [
            {"type": "links", "links": [{"href": "https://app.solakon.de/", "labelKey": "p.webApp"}]},
        ]},
    ]
    chunk = portfolio_chunks(projects, {"p": {"desc": "Solar app", "webApp": "Open web app"}})[0]
    assert "Open web app: https://app.solakon.de/" in chunk.text
    assert chunk.route == "/?project=solakon#portfolio"


def test_photo_from_the_knowledge_keeps_its_path(monkeypatch):
    from app import chat
    from app.rag.documents import Chunk

    monkeypatch.setattr(chat.knowledge, "pages", [])
    monkeypatch.setattr(chat.knowledge, "chunks", [Chunk("Photo: /assets/benjamin_milcic_photo.jpg", "About", "/#about")])
    monkeypatch.setattr(chat.knowledge, "files", {})
    fixer = LinkFixer(chat.site_routes())
    text = fixer.feed("![Benjamin](/assets/benjamin_milcic_photo.jpg) and [x](/assets/invented.jpg)") + fixer.flush()
    assert "![Benjamin](/assets/benjamin_milcic_photo.jpg)" in text
    assert "/assets/invented.jpg" not in text
    # escaped like JSON by the model
    assert "](/assets/benjamin_milcic_photo.jpg)" in fixer.feed(r"![B](\/assets/benjamin_milcic_photo.jpg)") + fixer.flush()


def test_knowledge_without_a_page_gets_no_link():
    page, chunks = parse_markdown(PAGE.replace("route: /gimmicks/weather", "route: none"))
    assert page.route == "none"
    assert "Link:" not in chunks[0].text


async def test_health_commit_follows_the_last_successful_check(monkeypatch):
    import pytest

    from app.rag.index import KnowledgeIndex

    class Repo:
        commit = "aaa"
        version = "v1"
        content = b"---\nid: a\ntitle_en: A\nroute: /\n---\n# A\n\n## What is A?\nText.\n"

        def describe(self):
            return "github:test@new"

        async def list_files(self):
            return {"ai-chat-knowledge-base/a.md": self.version}

        async def read(self, path):
            return self.content

    async def no_embeddings(texts):
        return [[1.0] for _ in texts]

    monkeypatch.setattr("app.rag.index.embed", no_embeddings)
    monkeypatch.setattr(KnowledgeIndex, "save_cache", lambda self, keys: None)
    index = KnowledgeIndex("../aznw-routes")
    index.cache = {}
    index.source = Repo()
    assert index.commit is None

    await index.refresh()
    assert index.commit == "aaa"

    # A newer commit without changes to the knowledge: the index still matches it
    index.source.commit = "bbb"
    await index.refresh()
    assert index.commit == "bbb"

    # A failed reload keeps the old commit, so a stale index cannot look up to date
    index.source.commit, index.source.version, index.source.content = "ccc", "v2", b"# no frontmatter"
    with pytest.raises(ValueError):
        await index.refresh()
    assert index.commit == "bbb"


SECOND_PAGE = PAGE.replace("id: weather", "id: campfire").replace("route: /gimmicks/weather", "route: /gimmicks/campfire").replace(
    "It shows the weather.", "It shows a campfire video."
)


class TwoVersions:
    """A knowledge base whose second version adds a page"""

    commit = "abc"

    def __init__(self):
        self.files = {"ai-chat-knowledge-base/weather.md": PAGE.encode()}

    def describe(self):
        return "test"

    async def list_files(self):
        return {path: str(hash(content)) for path, content in self.files.items()}

    async def read(self, path):
        return self.files[path]


def index_with_fake_embeddings(monkeypatch, tmp_path):
    from app.rag import index as index_module

    monkeypatch.setattr(index_module, "CACHE_FILE", tmp_path / "embeddings.json")
    index = index_module.KnowledgeIndex("../aznw-routes")
    index.source = TwoVersions()
    index.cache = {}
    return index_module, index


async def test_failing_embeddings_keep_the_cached_chunks(monkeypatch, tmp_path):
    """Like a used up Workers AI allocation after a restart: the knowledge base must not end up empty."""
    import pytest

    index_module, index = index_with_fake_embeddings(monkeypatch, tmp_path)

    async def working(texts):
        return [[1.0, 0.0] for _ in texts]

    async def failing(texts):
        raise RuntimeError("4006: daily free allocation used up")

    monkeypatch.setattr(index_module, "embed", working)
    await index.refresh()
    old_chunks = len(index.chunks)

    index.source.files["ai-chat-knowledge-base/campfire.md"] = SECOND_PAGE.encode()
    monkeypatch.setattr(index_module, "embed", failing)
    with pytest.raises(RuntimeError, match="not embedded"):
        await index.refresh()
    # The new page is known, the chunks with cached embeddings stay searchable
    assert {p.id for p in index.pages} == {"weather", "campfire"}
    assert len(index.chunks) == old_chunks == len(index.vectors)

    # Versions not stored: the next check embeds the new chunks
    monkeypatch.setattr(index_module, "embed", working)
    assert await index.refresh()
    assert len(index.chunks) > old_chunks


async def test_search_falls_back_to_keywords_without_embeddings(monkeypatch, tmp_path):
    index_module, index = index_with_fake_embeddings(monkeypatch, tmp_path)
    index.source.files["ai-chat-knowledge-base/campfire.md"] = SECOND_PAGE.encode()

    async def working(texts):
        return [[1.0, 0.0] for _ in texts]

    async def failing(texts):
        raise RuntimeError("worker down")

    monkeypatch.setattr(index_module, "embed", working)
    await index.refresh()
    monkeypatch.setattr(index_module, "embed", failing)
    [best] = await index.search("Is there a campfire video?", 1)
    assert "campfire video" in best.text
    assert await index.search("xyzzy", 3) == []

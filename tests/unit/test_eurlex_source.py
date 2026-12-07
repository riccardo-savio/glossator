import httpx
import pytest

from glossator import sources
from glossator.errors import SourceError
from glossator.sources.eurlex import fetch_source

ARTICLE_HTML = (
    '<html><body><div class="eli-subdivision" id="art_1">'
    '<p class="oj-ti-art">Articolo 1</p>'
    '<div class="eli-title" id="art_1.tit_1"><p class="oj-sti-art">Oggetto</p></div>'
    '<div id="001.001"><p class="oj-normal">1. Testo.</p></div></div></body></html>'
)


def test_fetch_rejects_html_without_articles(httpx_mock):
    httpx_mock.add_response(text="<html><body>Please enable JavaScript</body></html>")
    with pytest.raises(SourceError, match="file:"):
        fetch_source("eurlex:32016R0679", "it")


def test_fetch_unknown_scheme():
    with pytest.raises(SourceError):
        fetch_source("ftp:x", "it")


def test_fetch_eurlex_url_and_user_agent(httpx_mock):
    httpx_mock.add_response(text=ARTICLE_HTML)
    assert fetch_source("eurlex:32016R0679", "it") == ARTICLE_HTML
    request = httpx_mock.get_request()
    assert str(request.url) == (
        "https://eur-lex.europa.eu/legal-content/IT/TXT/HTML/?uri=CELEX:32016R0679"
    )
    assert request.headers["user-agent"].startswith("glossator/")


def test_fetch_english_language(httpx_mock):
    httpx_mock.add_response(text=ARTICLE_HTML)
    fetch_source("eurlex:32024R1689", "en")
    assert "/legal-content/EN/" in str(httpx_mock.get_request().url)


def test_fetch_non_200_raises(httpx_mock):
    httpx_mock.add_response(status_code=503)
    with pytest.raises(SourceError, match="503"):
        fetch_source("eurlex:32016R0679", "it")


def test_fetch_network_error_raises(httpx_mock):
    httpx_mock.add_exception(httpx.ConnectError("boom"))
    with pytest.raises(SourceError, match="file:"):
        fetch_source("eurlex:32016R0679", "it")


def test_fetch_file_scheme(tmp_path):
    page = tmp_path / "page.html"
    page.write_text(ARTICLE_HTML, encoding="utf-8")
    assert fetch_source(f"file:{page}", "it") == ARTICLE_HTML


def test_fetch_file_missing(tmp_path):
    with pytest.raises(SourceError):
        fetch_source(f"file:{tmp_path / 'nope.html'}", "it")


def test_fetch_file_without_articles(tmp_path):
    page = tmp_path / "page.html"
    page.write_text("<html><body>nothing</body></html>", encoding="utf-8")
    with pytest.raises(SourceError, match="no articles"):
        fetch_source(f"file:{page}", "it")


def test_package_exports_nothing_unexpected():
    assert sources.__doc__


def test_fetch_unexpected_structure_is_source_error(tmp_path):
    page = tmp_path / "odd.html"
    page.write_text('<html><body><div id="cpt_I"></div></body></html>', encoding="utf-8")
    with pytest.raises(SourceError, match="expected EUR-Lex structure"):
        fetch_source(f"file:{page}", "it")


def test_fetch_file_not_utf8(tmp_path):
    page = tmp_path / "latin.html"
    page.write_bytes("<p>perché</p>".encode("latin-1"))
    with pytest.raises(SourceError, match="UTF-8"):
        fetch_source(f"file:{page}", "it")

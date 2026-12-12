"""资讯安全传输的 URL、DNS 和配置契约。"""
from __future__ import annotations

import hashlib
import io
import json
import socket
import subprocess

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import quant.services.evidence_transport as evidence_transport
from quant.data.allowed_sources import ALLOWED_DATA_SOURCES
from quant.services.evidence_transport import (
    EvidenceContentError,
    EvidenceText,
    EvidenceTransportConfig,
    EvidenceTransportError,
    FetchedEvidence,
    PDFSafetyError,
    ResponseLimitError,
    SafeEvidenceTransport,
    UpstreamResponseError,
    URLSecurityError,
    _pinned_connection,
    extract_pdf_text,
    sanitize_html,
)

_PUBLIC_IP = "93.184.216.34"


def _transport(
    addresses: list[str] | None = None,
    *,
    config: EvidenceTransportConfig | None = None,
    connection_factory=None,
) -> tuple[SafeEvidenceTransport, list[tuple[str, int]]]:
    calls: list[tuple[str, int]] = []

    def resolver(host: str, port: int) -> list[str]:
        calls.append((host, port))
        return list(addresses if addresses is not None else [_PUBLIC_IP])

    transport = SafeEvidenceTransport(
        config or EvidenceTransportConfig(allowed_domains=("news.example",)),
        resolver=resolver,
        connection_factory=connection_factory,
    )
    return transport, calls


class _FakeResponse:
    def __init__(
        self,
        body: bytes = b"<p>ok</p>",
        *,
        status: int = 200,
        content_type: str = "text/html",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self.body = body
        self.headers = {
            key.lower(): value
            for key, value in {
                "content-type": content_type,
                **(headers or {}),
            }.items()
        }
        self.read_called = False

    def getheader(self, name: str) -> str | None:
        return self.headers.get(name.lower())

    def read(self, size: int = -1) -> bytes:
        self.read_called = True
        return self.body if size < 0 else self.body[:size]


class _FakeConnection:
    def __init__(self, response: _FakeResponse) -> None:
        self.response = response
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.closed = False

    def request(self, method: str, target: str, *, headers: dict[str, str]):
        self.requests.append((method, target, headers))

    def getresponse(self) -> _FakeResponse:
        return self.response

    def close(self):
        self.closed = True


class _FakeConnectionFactory:
    def __init__(self, *responses: _FakeResponse) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str, int, float]] = []
        self.connections: list[_FakeConnection] = []

    def __call__(
        self, host: str, address: str, port: int, timeout: float,
    ) -> _FakeConnection:
        self.calls.append((host, address, port, timeout))
        connection = _FakeConnection(self.responses.pop(0))
        self.connections.append(connection)
        return connection


def _network_transport(
    *responses: _FakeResponse,
    config: EvidenceTransportConfig | None = None,
    resolver=None,
) -> tuple[SafeEvidenceTransport, _FakeConnectionFactory]:
    factory = _FakeConnectionFactory(*responses)
    transport = SafeEvidenceTransport(
        config or EvidenceTransportConfig(allowed_domains=("news.example",)),
        resolver=resolver or (lambda _host, _port: [_PUBLIC_IP]),
        connection_factory=factory,
    )
    return transport, factory


@pytest.mark.parametrize(
    "url",
    [
        "http://news.example/report",
        "https://unknown.example/report",
        "https://news.example.evil.test/report",
        "https://evilnews.example/report",
        "https://user:secret@news.example/report",
        "https://news.example:8443/report",
        "https://news.example/report\nHost: 127.0.0.1",
        "https://news.example\\@evil.test/report",
    ],
)
def test_unsafe_url_is_rejected_before_dns(url):
    transport, calls = _transport()

    with pytest.raises(URLSecurityError):
        transport.validate_url(url)

    assert calls == []


def test_url_normalization_accepts_real_subdomains():
    transport, calls = _transport()

    normalized = transport.validate_url(
        "HTTPS://WWW.NEWS.EXAMPLE./report?id=7#ignored",
    )

    assert normalized == "https://www.news.example/report?id=7"
    assert calls == [("www.news.example", 443)]


@pytest.mark.parametrize(
    "address",
    [
        "0.0.0.0",
        "10.0.0.8",
        "127.0.0.1",
        "169.254.1.1",
        "224.0.0.1",
        "240.0.0.1",
        "::",
        "::1",
        "fe80::1",
        "2001:db8::1",
    ],
)
def test_non_public_dns_address_is_rejected(address):
    transport, _ = _transport([address])

    with pytest.raises(URLSecurityError):
        transport.validate_url("https://news.example/report")


def test_mixed_public_and_private_dns_addresses_are_rejected():
    transport, _ = _transport([_PUBLIC_IP, "192.168.1.8"])

    with pytest.raises(URLSecurityError):
        transport.validate_url("https://news.example/report")


def test_empty_dns_response_is_rejected():
    transport, _ = _transport([])

    with pytest.raises(URLSecurityError):
        transport.validate_url("https://news.example/report")


def test_dns_resolution_failure_is_explicit():
    def failing_resolver(_host: str, _port: int) -> list[str]:
        raise socket.gaierror("resolution failed")

    transport = SafeEvidenceTransport(
        EvidenceTransportConfig(allowed_domains=("news.example",)),
        resolver=failing_resolver,
    )

    with pytest.raises(URLSecurityError, match="dns_resolution_failed"):
        transport.validate_url("https://news.example/report")


@pytest.mark.parametrize(
    ("address", "error"),
    [
        ("fe80::1%eth0", "scoped_address_forbidden"),
        ("not-an-ip", "invalid_dns_address"),
    ],
)
def test_invalid_dns_answers_are_rejected(address, error):
    transport, _ = _transport([address])

    with pytest.raises(URLSecurityError, match=error):
        transport.validate_url("https://news.example/report")


@pytest.mark.parametrize(
    ("url", "error"),
    [
        ("", "missing_url"),
        ("https://news.example:invalid/report", "invalid_url"),
        ("https:///report", "missing_hostname"),
    ],
)
def test_malformed_urls_fail_closed(url, error):
    transport, calls = _transport()

    with pytest.raises(URLSecurityError, match=error):
        transport.validate_url(url)

    assert calls == []


def test_default_resolver_is_used_without_a_custom_resolver(monkeypatch):
    calls = []

    def getaddrinfo(host, port, *, family, type):
        calls.append((host, port, family, type))
        return [(
            socket.AF_INET,
            socket.SOCK_STREAM,
            6,
            "",
            (_PUBLIC_IP, 443),
        )]

    monkeypatch.setattr(evidence_transport.socket, "getaddrinfo", getaddrinfo)
    transport = SafeEvidenceTransport(
        EvidenceTransportConfig(allowed_domains=("news.example",)),
    )

    assert transport.validate_url("https://news.example/report") == (
        "https://news.example/report"
    )
    assert calls == [("news.example", 443, socket.AF_UNSPEC, socket.SOCK_STREAM)]


class _FakeSocket:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeTLSContext:
    check_hostname = True

    def __init__(self, wrapped_socket=None, error: Exception | None = None) -> None:
        self.wrapped_socket = wrapped_socket
        self.error = error
        self.calls = []

    def wrap_socket(self, raw_socket, *, server_hostname: str):
        self.calls.append((raw_socket, server_hostname))
        if self.error is not None:
            raise self.error
        return self.wrapped_socket


def test_pinned_connection_uses_address_and_original_tls_hostname(monkeypatch):
    raw_socket = _FakeSocket()
    wrapped_socket = _FakeSocket()
    context = _FakeTLSContext(wrapped_socket=wrapped_socket)
    calls = []

    def create_connection(address, timeout):
        calls.append((address, timeout))
        return raw_socket

    monkeypatch.setattr(
        evidence_transport.ssl, "create_default_context", lambda: context,
    )
    monkeypatch.setattr(
        evidence_transport.socket, "create_connection", create_connection,
    )

    connection = _pinned_connection("news.example", _PUBLIC_IP, 443, 2.5)
    connection.connect()

    assert connection.sock is wrapped_socket
    assert calls == [((_PUBLIC_IP, 443), 2.5)]
    assert context.calls == [(raw_socket, "news.example")]


def test_pinned_connection_closes_raw_socket_when_tls_fails(monkeypatch):
    raw_socket = _FakeSocket()
    context = _FakeTLSContext(error=OSError("tls failed"))
    monkeypatch.setattr(
        evidence_transport.ssl, "create_default_context", lambda: context,
    )
    monkeypatch.setattr(
        evidence_transport.socket,
        "create_connection",
        lambda _address, _timeout: raw_socket,
    )

    connection = _pinned_connection("news.example", _PUBLIC_IP, 443, 2.5)
    with pytest.raises(OSError, match="tls failed"):
        connection.connect()

    assert raw_socket.closed


@pytest.mark.parametrize(
    "field",
    [
        "timeout_seconds",
        "max_redirects",
        "max_response_bytes",
        "max_pdf_pages",
        "max_pdf_decompressed_bytes",
        "max_pdf_text_chars",
        "pdf_process_timeout_seconds",
    ],
)
def test_invalid_limits_are_rejected(field):
    values = {"allowed_domains": ("news.example",), field: -1}

    with pytest.raises(ValueError):
        EvidenceTransportConfig(**values)


def test_market_data_source_allowlist_is_unchanged():
    assert frozenset({
        "tencent", "feed", "tdx", "tdx_local",
    }) == ALLOWED_DATA_SOURCES


def test_domain_allowlist_is_detached_from_caller_mutations():
    domains = ["news.example"]
    config = EvidenceTransportConfig(allowed_domains=domains)
    transport = SafeEvidenceTransport(
        config, resolver=lambda _host, _port: [_PUBLIC_IP],
    )

    domains.append("evil.test")

    assert config.allowed_domains == ("news.example",)
    with pytest.raises(URLSecurityError, match="domain_not_allowed"):
        transport.validate_url("https://evil.test/report")


def test_url_policy_fails_closed_before_network_access():
    transport, calls = _transport()

    with pytest.raises(URLSecurityError, match="https_required"):
        transport.validate_url("http://news.example/report")
    with pytest.raises(URLSecurityError, match="domain_not_allowed"):
        transport.validate_url("https://untrusted.invalid/report")

    private, _ = _transport(["127.0.0.1"])
    with pytest.raises(URLSecurityError, match="non_public_address"):
        private.validate_url("https://news.example/report")
    assert calls == []


def test_pinned_https_request_preserves_host_path_and_timeout():
    transport, factory = _network_transport(
        _FakeResponse(b"<p>report</p>"),
        config=EvidenceTransportConfig(
            allowed_domains=("news.example",), timeout_seconds=2.5,
        ),
    )

    result = transport.fetch(
        "https://news.example/reports/a?id=7", expected="html",
    )

    assert isinstance(result, FetchedEvidence)
    assert result.content == b"<p>report</p>"
    assert result.content_hash == hashlib.sha256(b"<p>report</p>").hexdigest()
    assert factory.calls == [("news.example", _PUBLIC_IP, 443, 2.5)]
    connection = factory.connections[0]
    assert connection.requests == [(
        "GET", "/reports/a?id=7",
        {
            "Host": "news.example",
            "Accept": "text/html, application/xhtml+xml",
            "User-Agent": "vibe-evidence-transport/1.0",
        },
    )]
    assert connection.closed


def test_unicode_target_is_percent_encoded_before_http_request():
    transport, factory = _network_transport(_FakeResponse())

    result = transport.fetch(
        "https://news.example/公告/2026?名字=茅台&existing=%20",
        expected="html",
    )

    target = (
        "/%E5%85%AC%E5%91%8A/2026?"
        "%E5%90%8D%E5%AD%97=%E8%8C%85%E5%8F%B0&existing=%20"
    )
    assert result.final_url == f"https://news.example{target}"
    assert factory.connections[0].requests[0][1] == target


def test_redirect_is_revalidated_and_returns_final_url():
    transport, factory = _network_transport(
        _FakeResponse(status=302, headers={
            "Location": "https://cdn.news.example/final",
        }),
        _FakeResponse(b"<p>final</p>"),
    )

    result = transport.fetch("https://news.example/start", expected="html")

    assert result.final_url == "https://cdn.news.example/final"
    assert [call[0] for call in factory.calls] == [
        "news.example", "cdn.news.example",
    ]


def test_redirect_to_unapproved_domain_is_not_followed():
    transport, factory = _network_transport(
        _FakeResponse(status=302, headers={
            "Location": "https://evil.test/private",
        }),
    )

    with pytest.raises(URLSecurityError, match="domain_not_allowed"):
        transport.fetch("https://news.example/start", expected="html")

    assert len(factory.calls) == 1


def test_redirect_to_private_address_is_not_followed():
    def resolver(host: str, _port: int) -> list[str]:
        return ["127.0.0.1"] if host == "private.news.example" else [_PUBLIC_IP]

    transport, factory = _network_transport(
        _FakeResponse(status=302, headers={
            "Location": "https://private.news.example/metadata",
        }),
        resolver=resolver,
    )

    with pytest.raises(URLSecurityError, match="non_public_address"):
        transport.fetch("https://news.example/start", expected="html")

    assert len(factory.calls) == 1


def test_relative_redirect_uses_the_validated_current_url():
    transport, factory = _network_transport(
        _FakeResponse(status=302, headers={"Location": "/next"}),
        _FakeResponse(),
    )

    result = transport.fetch("https://news.example/start", expected="html")

    assert result.final_url == "https://news.example/next"
    assert len(factory.calls) == 2


def test_redirect_limit_is_enforced():
    transport, _ = _network_transport(
        _FakeResponse(status=302, headers={"Location": "/two"}),
        _FakeResponse(status=302, headers={"Location": "/three"}),
        config=EvidenceTransportConfig(
            allowed_domains=("news.example",), max_redirects=1,
        ),
    )

    with pytest.raises(ResponseLimitError, match="redirect_limit_exceeded"):
        transport.fetch("https://news.example/one", expected="html")


def test_redirect_requires_a_location():
    transport, _ = _network_transport(_FakeResponse(status=302))

    with pytest.raises(UpstreamResponseError, match="redirect_location_missing"):
        transport.fetch("https://news.example/start", expected="html")


def test_declared_response_size_is_checked_before_reading():
    response = _FakeResponse(headers={"Content-Length": "5"})
    transport, _ = _network_transport(
        response,
        config=EvidenceTransportConfig(
            allowed_domains=("news.example",), max_response_bytes=4,
        ),
    )

    with pytest.raises(ResponseLimitError, match="response_too_large"):
        transport.fetch("https://news.example/large", expected="html")

    assert not response.read_called


@pytest.mark.parametrize("declared_length", ["invalid", "-1"])
def test_invalid_content_length_is_rejected_before_reading(declared_length):
    response = _FakeResponse(headers={"Content-Length": declared_length})
    transport, factory = _network_transport(response)

    with pytest.raises(ResponseLimitError, match="invalid_content_length"):
        transport.fetch("https://news.example/report", expected="html")

    assert not response.read_called
    assert factory.connections[0].closed


def test_actual_response_size_is_limited_without_content_length():
    transport, _ = _network_transport(
        _FakeResponse(b"12345"),
        config=EvidenceTransportConfig(
            allowed_domains=("news.example",), max_response_bytes=4,
        ),
    )

    with pytest.raises(ResponseLimitError, match="response_too_large"):
        transport.fetch("https://news.example/large", expected="html")


def test_mime_type_must_match_expected_evidence():
    transport, _ = _network_transport(
        _FakeResponse(content_type="application/pdf"),
    )

    with pytest.raises(EvidenceContentError, match="unexpected_media_type"):
        transport.fetch("https://news.example/report", expected="html")


def test_http_content_encoding_is_not_expanded_implicitly():
    transport, _ = _network_transport(
        _FakeResponse(headers={"Content-Encoding": "gzip"}),
    )

    with pytest.raises(EvidenceContentError, match="content_encoding_forbidden"):
        transport.fetch("https://news.example/report", expected="html")


def test_non_success_status_does_not_return_evidence():
    transport, _ = _network_transport(_FakeResponse(status=503))

    with pytest.raises(UpstreamResponseError, match="http_status_503"):
        transport.fetch("https://news.example/report", expected="html")


def test_socket_timeout_is_an_explicit_transport_failure():
    response = _FakeResponse()

    class TimeoutConnection(_FakeConnection):
        def request(self, method, target, *, headers):
            del method, target, headers
            raise TimeoutError

    class TimeoutFactory(_FakeConnectionFactory):
        def __call__(self, host, address, port, timeout):
            self.calls.append((host, address, port, timeout))
            connection = TimeoutConnection(self.responses.pop(0))
            self.connections.append(connection)
            return connection

    timeout_factory = TimeoutFactory(response)
    transport = SafeEvidenceTransport(
        EvidenceTransportConfig(allowed_domains=("news.example",)),
        resolver=lambda _host, _port: [_PUBLIC_IP],
        connection_factory=timeout_factory,
    )

    with pytest.raises(EvidenceTransportError, match="secure_request_failed"):
        transport.fetch("https://news.example/report", expected="html")


def test_html_cleaning_removes_active_content_and_preserves_visible_text():
    raw = b"""
    <html><head><script>alert(1)</script><style>body{display:none}</style>
    <link rel='stylesheet' href='https://evil.test/x'><meta refresh='0'></head>
    <body><!-- hidden comment --><iframe>frame_text</iframe>
    <object>object_text</object><embed src='embed_text'>
    <svg><text>svg_text</text></svg><form>form_text</form>
    <noscript>noscript_text</noscript><template>template_text</template>
    <div onclick='steal()' style='display:none'>Company <span>Announcement</span></div>
    <a href='javascript:alert(2)'>Link text</a></body></html>
    """

    cleaned = sanitize_html(raw)

    assert "Company" in cleaned
    assert "Announcement" in cleaned
    assert "Link text" in cleaned
    for forbidden in (
        "alert", "display:none", "hidden comment", "frame_text",
        "object_text", "embed_text", "svg_text", "form_text",
        "noscript_text", "template_text", "onclick", "javascript:",
    ):
        assert forbidden not in cleaned


def test_fetch_html_returns_untrusted_text_and_original_hash():
    body = b"<html><body><p>Company announcement</p></body></html>"
    transport, _ = _network_transport(_FakeResponse(body))

    result = transport.fetch_html("https://news.example/report")

    assert isinstance(result, EvidenceText)
    assert result.text == "Company announcement"
    assert result.content_hash == hashlib.sha256(body).hexdigest()
    assert result.source_url == "https://news.example/report"
    assert result.trust_level == "untrusted"


def test_html_without_visible_text_is_rejected():
    transport, _ = _network_transport(
        _FakeResponse(b"<script>alert(1)</script><!-- empty -->"),
    )

    with pytest.raises(EvidenceContentError, match="empty_text"):
        transport.fetch_html("https://news.example/report")


def test_html_parser_failure_is_an_explicit_content_error(monkeypatch):
    transport, _ = _network_transport(_FakeResponse(b"<p>text</p>"))

    def fail_parsing(_content):
        raise ValueError("parser failed")

    monkeypatch.setattr(evidence_transport, "sanitize_html", fail_parsing)

    with pytest.raises(EvidenceContentError, match="html_parse_failed"):
        transport.fetch_html("https://news.example/report")


def _pdf_bytes(
    *,
    pages: int = 1,
    stream_data: bytes | None = None,
    encrypted: bool = False,
) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        page = writer.add_blank_page(width=200, height=200)
        if stream_data is None:
            continue
        stream = DecodedStreamObject()
        stream.set_data(stream_data)
        page[NameObject("/Contents")] = stream
        font = DictionaryObject()
        font[NameObject("/Type")] = NameObject("/Font")
        font[NameObject("/Subtype")] = NameObject("/Type1")
        font[NameObject("/BaseFont")] = NameObject("/Helvetica")
        fonts = DictionaryObject()
        fonts[NameObject("/F1")] = font
        resources = DictionaryObject()
        resources[NameObject("/Font")] = fonts
        page[NameObject("/Resources")] = resources
    if encrypted:
        writer.encrypt("secret")
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def _text_pdf() -> bytes:
    return _pdf_bytes(
        stream_data=b"BT /F1 12 Tf 20 100 Td (Hello PDF) Tj ET",
    )


def test_pdf_extracts_text_in_a_real_isolated_process():
    body = _text_pdf()

    result = extract_pdf_text(body)

    assert result.text == "Hello PDF"
    assert result.page_count == 1
    assert result.decompressed_bytes is not None
    assert result.decompressed_bytes > 0
    assert result.content_hash == hashlib.sha256(body).hexdigest()
    assert result.media_type == "application/pdf"
    assert result.trust_level == "untrusted"


def test_fetch_pdf_preserves_final_source_url():
    transport, _ = _network_transport(
        _FakeResponse(_text_pdf(), content_type="application/pdf"),
    )

    result = transport.fetch_pdf("https://news.example/report")

    assert result.text == "Hello PDF"
    assert result.source_url == "https://news.example/report"


def test_pdf_signature_is_checked_before_starting_a_process(monkeypatch):
    def unexpected_run(*_args, **_kwargs):
        raise AssertionError("invalid PDF must not reach the worker")

    monkeypatch.setattr(subprocess, "run", unexpected_run)

    with pytest.raises(PDFSafetyError, match="invalid_pdf_signature"):
        extract_pdf_text(b"not-a-pdf")


def test_pdf_response_limit_is_checked_before_starting_a_process(monkeypatch):
    def unexpected_run(*_args, **_kwargs):
        raise AssertionError("oversized PDF must not reach the worker")

    monkeypatch.setattr(subprocess, "run", unexpected_run)

    with pytest.raises(ResponseLimitError, match="response_too_large"):
        extract_pdf_text(
            _text_pdf(),
            config=EvidenceTransportConfig(max_response_bytes=8),
        )


def test_pdf_page_limit_is_enforced():
    config = EvidenceTransportConfig(max_pdf_pages=1)

    with pytest.raises(PDFSafetyError, match="pdf_page_limit_exceeded"):
        extract_pdf_text(_pdf_bytes(pages=2), config=config)


def test_pdf_decompressed_stream_limit_is_enforced():
    config = EvidenceTransportConfig(max_pdf_decompressed_bytes=10)

    with pytest.raises(PDFSafetyError, match="pdf_decompressed_limit_exceeded"):
        extract_pdf_text(
            _pdf_bytes(stream_data=b"0 0 m " * 100), config=config,
        )


def test_pdf_extracted_text_limit_is_enforced():
    config = EvidenceTransportConfig(max_pdf_text_chars=4)

    with pytest.raises(PDFSafetyError, match="pdf_text_limit_exceeded"):
        extract_pdf_text(_text_pdf(), config=config)


def test_pdf_process_timeout_has_no_in_process_fallback(monkeypatch):
    def timeout_run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired("pdf-worker", 1)

    monkeypatch.setattr(subprocess, "run", timeout_run)

    with pytest.raises(PDFSafetyError, match="pdf_process_timeout"):
        extract_pdf_text(_text_pdf())


def test_pdf_process_start_failure_is_explicit(monkeypatch):
    def failed_run(*_args, **_kwargs):
        raise OSError("process unavailable")

    monkeypatch.setattr(subprocess, "run", failed_run)

    with pytest.raises(PDFSafetyError, match="pdf_process_failed"):
        extract_pdf_text(_text_pdf())


def test_pdf_parser_unavailable_is_an_explicit_failure(monkeypatch):
    completed = subprocess.CompletedProcess(
        args=["python"], returncode=1,
        stdout=json.dumps({"ok": False, "error": "pdf_parser_unavailable"}).encode(),
        stderr=b"",
    )
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: completed)

    with pytest.raises(PDFSafetyError, match="pdf_parser_unavailable"):
        extract_pdf_text(_text_pdf())


@pytest.mark.parametrize("stdout", [b"\xff", b"not-json", b"[]"])
def test_pdf_worker_invalid_envelope_is_rejected(monkeypatch, stdout):
    completed = subprocess.CompletedProcess(
        args=["python"], returncode=0, stdout=stdout, stderr=b"",
    )
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: completed)

    with pytest.raises(PDFSafetyError, match="pdf_worker_failed"):
        extract_pdf_text(_text_pdf())


def test_pdf_worker_success_requires_complete_provenance(monkeypatch):
    completed = subprocess.CompletedProcess(
        args=["python"],
        returncode=0,
        stdout=json.dumps({"ok": True, "text": "incomplete"}).encode(),
        stderr=b"",
    )
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: completed)

    with pytest.raises(PDFSafetyError, match="pdf_worker_invalid_result"):
        extract_pdf_text(_text_pdf())


def test_malformed_pdf_does_not_return_empty_success():
    with pytest.raises(PDFSafetyError, match="invalid_pdf"):
        extract_pdf_text(b"%PDF-broken")


def test_encrypted_pdf_is_rejected_without_a_password():
    with pytest.raises(PDFSafetyError, match="encrypted_pdf"):
        extract_pdf_text(_pdf_bytes(encrypted=True))

import asyncio

from app.middleware import CloudFrontSchemeMiddleware


def _run(scope: dict) -> dict:
    seen: dict = {}

    async def app(inner_scope, receive, send):
        seen.update(inner_scope)

    asyncio.run(CloudFrontSchemeMiddleware(app)(scope, None, None))
    return seen


def test_https_from_cloudfront_header():
    scope = {"type": "http", "scheme": "http", "headers": [(b"cloudfront-forwarded-proto", b"https")]}
    assert _run(scope)["scheme"] == "https"


def test_websocket_becomes_wss():
    scope = {"type": "websocket", "scheme": "ws", "headers": [(b"cloudfront-forwarded-proto", b"https")]}
    assert _run(scope)["scheme"] == "wss"


def test_no_header_keeps_scheme():
    scope = {"type": "http", "scheme": "http", "headers": []}
    assert _run(scope)["scheme"] == "http"


def test_unknown_value_is_ignored():
    scope = {"type": "http", "scheme": "http", "headers": [(b"cloudfront-forwarded-proto", b"ftp")]}
    assert _run(scope)["scheme"] == "http"

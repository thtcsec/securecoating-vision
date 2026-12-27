"""ASGI middleware that bounds request bodies and attaches security headers."""

from starlette.datastructures import MutableHeaders
from fastapi.responses import JSONResponse


class RequestBodyLimitMiddleware:
    """Bound streamed/chunked request bodies before multipart parsing."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = int(max_bytes)

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return
        payload = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            if message.get("type") == "http.request":
                payload.extend(message.get("body", b""))
                if len(payload) > self.max_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={"detail": "Request body exceeds the configured safety limit"},
                    )
                    await response(scope, receive, send)
                    return
                more_body = bool(message.get("more_body", False))
            elif message.get("type") == "http.disconnect":
                return

        replayed = False

        async def replay_receive():
            nonlocal replayed
            if replayed:
                return {"type": "http.request", "body": b"", "more_body": False}
            replayed = True
            return {"type": "http.request", "body": bytes(payload), "more_body": False}

        await self.app(scope, replay_receive, send)


class SecurityHeadersMiddleware:
    """Attach defensive response headers, including to early/error responses."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message):
            if message.get("type") == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                headers["Cache-Control"] = "no-store"
                headers["Content-Security-Policy"] = (
                    "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
                )
                headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
                headers["Cross-Origin-Resource-Policy"] = "same-site"
                headers["X-Permitted-Cross-Domain-Policies"] = "none"
                if scope.get("scheme") == "https":
                    headers["Strict-Transport-Security"] = (
                        "max-age=31536000; includeSubDomains"
                    )
            await send(message)

        await self.app(scope, receive, send_with_security_headers)

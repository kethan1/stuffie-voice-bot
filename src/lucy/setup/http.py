"""The settings page's web server (aiohttp), with Lucy's limits and security headers."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from http import HTTPStatus

from aiohttp import web

log = logging.getLogger(__name__)

MAX_BODY_BYTES = 256 * 1024  # the largest form is the whole config file
MAX_FIELDS = 200
READ_TIMEOUT_S = 15.0  # a stalled phone must not hold a form read open
SHUTDOWN_S = 2.0

# No scripts at all; inline styles only; forms may only post back here.
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
        "form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}

Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


def html(text: str, status: int = HTTPStatus.OK) -> web.Response:
    return web.Response(text=text, status=status, content_type="text/html", charset="utf-8")


def redirect(location: str, status: int = HTTPStatus.SEE_OTHER) -> web.Response:
    return web.Response(status=status, headers={"Location": location})


def empty() -> web.Response:
    """204 leaves the page as it is (the "Try it" buttons)."""
    return web.Response(status=HTTPStatus.NO_CONTENT)


def host(request: web.Request) -> str:
    """The Host header as sent; aiohttp's ``request.host`` falls back to the machine's name."""
    return request.headers.get("Host", "").lower()


async def read_form(request: web.Request) -> dict[str, str]:
    """URL-encoded form fields; anything else (multipart, JSON) is ignored."""
    if request.content_type != "application/x-www-form-urlencoded":
        return {}
    try:
        async with asyncio.timeout(READ_TIMEOUT_S):
            posted = await request.post()
    except TimeoutError as error:
        raise web.HTTPRequestTimeout(text="Too slow.") from error
    except ValueError as error:  # includes UnicodeDecodeError
        raise web.HTTPBadRequest(text="Malformed form.") from error
    return {name: value for name, value in posted.items() if isinstance(value, str)}


@web.middleware
async def _errors(request: web.Request, handler: Handler) -> web.StreamResponse:
    try:
        return await handler(request)
    except web.HTTPException:
        raise
    except Exception:
        log.exception("setup page: %s %s failed", request.method, request.path)
        return web.Response(status=HTTPStatus.INTERNAL_SERVER_ERROR, text="Something went wrong.")


async def _secure(_request: web.Request, response: web.StreamResponse) -> None:
    response.headers.update(SECURITY_HEADERS)  # also HTTP errors; not unparseable requests


async def start_server(handler: Handler, host: str, port: int) -> web.AppRunner:
    """Serve every path with ``handler``; stop with ``runner.cleanup()``."""
    app = web.Application(
        middlewares=[_errors], client_max_size=MAX_BODY_BYTES, client_max_fields=MAX_FIELDS
    )
    app.router.add_route("*", "/{path:.*}", handler)
    app.on_response_prepare.append(_secure)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=SHUTDOWN_S)
    await runner.setup()
    try:
        await web.TCPSite(runner, host, port, reuse_address=True).start()
    except BaseException:
        await runner.cleanup()
        raise
    return runner

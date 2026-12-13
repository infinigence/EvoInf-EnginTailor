"""In-process HTTP transport for catalog and deployment-policy tests."""

import asyncio
from urllib.parse import urlsplit


async def request(app, method, path, *, headers=(), body=b""):
    messages = [{"type": "http.request", "body": body, "more_body": False}]
    sent = []

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    await app(
        {"type": "http", "method": method, "path": path, "headers": list(headers)},
        receive,
        send,
    )
    return sent[0]["status"], dict(sent[0]["headers"]), sent[1]["body"]


class AsgiTransport:
    def __init__(self, app) -> None:
        self.app = app

    def request(self, method, url, headers, body, timeout_seconds):
        del timeout_seconds
        status, _headers, response_body = asyncio.run(
            request(
                self.app,
                method,
                urlsplit(url).path,
                headers=tuple(
                    (name.encode("ascii"), value.encode("utf-8"))
                    for name, value in headers.items()
                ),
                body=body or b"",
            )
        )
        return status, response_body

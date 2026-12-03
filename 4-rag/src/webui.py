import os
from urllib.parse import urlsplit

import gradio as gr
import requests
import uvicorn
from fastapi import FastAPI

# the service url may be reported as host:port
AGENT_URL = os.environ["AGENT_URL"]
AGENT_ENDPOINT = AGENT_URL if AGENT_URL.startswith("http") else f"http://{AGENT_URL}"


def answer(message, history):
    try:
        res = requests.post(AGENT_ENDPOINT, json={"question": message}, timeout=300)
        res.raise_for_status()
        response = res.json()
    except Exception as e:
        print("Error:", e, flush=True)
        return f"Error calling the agent: {e}"

    text = response.get("answer", "No response from agent")
    sources = response.get("sources")
    if sources:
        text += "\n\n**Sources:** " + ", ".join(sources)
    return text


PORT = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))


def default_public_url():
    """Public url of the app when exposed by the platform proxy.

    Set PUBLIC_URL explicitly, or DHCORE_PROXY (the platform proxy, e.g.
    https://proxy.example.com) to derive it from the run id injected by the
    platform: https://s-containerserve-<RUN_ID>--<port>.<proxy host>
    """
    if os.environ.get("PUBLIC_URL"):
        return os.environ["PUBLIC_URL"]
    proxy = urlsplit(os.environ.get("DHCORE_PROXY", ""))
    if proxy.netloc and os.environ.get("RUN_ID"):
        scheme = proxy.scheme or "https"
        return f"{scheme}://s-containerserve-{os.environ['RUN_ID']}--{PORT}.{proxy.netloc}"
    return None


class PublicHostFromBrowser:
    """Tell Gradio the public url the browser is using.

    Gradio sends the browser the absolute url of the app ("root"), used by the
    page for heartbeat and api calls. It derives it from X-Forwarded-Host, or
    from the Host header. When a reverse proxy forwards the internal Host and no
    X-Forwarded-Host, the browser is told to call the internal service name
    (e.g. https://s-containerserve-xxx:7860) and those calls fail (CORS).

    If X-Forwarded-Host is missing:
    - for requests the browser marks as same-origin (Sec-Fetch-Site), the
      Origin/Referer is this app's own public url: use it (works through the
      proxy and through a local port-forward);
    - otherwise (page navigation, e.g. a link from the console, where Referer
      is the *previous* page) fall back to the default public url.
    """

    def __init__(self, app, default_url=None):
        self.app = app
        self.default_url = default_url

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            headers = dict(scope["headers"])
            source = None
            if headers.get(b"sec-fetch-site") == b"same-origin":
                source = headers.get(b"origin") or headers.get(b"referer")
            source = source.decode("latin-1") if source else self.default_url
            if b"x-forwarded-host" not in headers and source:
                url = urlsplit(source)
                if url.netloc:
                    new_headers = [
                        (k, v) for k, v in scope["headers"] if k != b"x-forwarded-proto"
                    ]
                    new_headers.append((b"x-forwarded-host", url.netloc.encode("latin-1")))
                    new_headers.append((b"x-forwarded-proto", url.scheme.encode("latin-1")))
                    scope = dict(scope, headers=new_headers)
        await self.app(scope, receive, send)


chatbot = gr.ChatInterface(
    answer,
    title="DigitalHub RAG agent",
    description="Ask a question about the documents in the knowledge base.",
    examples=["How can I use a personal access token in the DigitalHub console?"],
)

app = gr.mount_gradio_app(FastAPI(), chatbot, path="/")
app.add_middleware(PublicHostFromBrowser, default_url=default_public_url())

if __name__ == "__main__":
    host = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    print(f"Agent endpoint: {AGENT_ENDPOINT}", flush=True)
    print(f"Public url: {default_public_url()}", flush=True)
    print(f"Serving on http://{host}:{PORT}", flush=True)
    uvicorn.run(app, host=host, port=PORT)

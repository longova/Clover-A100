"""Local, single-request server for Clover-A100."""

import argparse
import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from clover_a100.checkpoint import NAME, MODES

MAX_BYTES = 8 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            # A client may time out during a long model response.
            self.close_connection = True

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def send_json(self, data, status=200):
        payload = json.dumps(data, ensure_ascii=True, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def error(self, msg, status=400):
        self.send_json(
            {
                "error": {
                    "type": "server_error" if status >= 500 else "invalid_request_error",
                    "message": msg,
                }
            },
            status,
        )

    def do_GET(self):
        if self.path == "/health":
            self.send_json({"status": "ok", "mode": self.server.backend.mode})
        elif self.path == "/v1/models":
            self.send_json(
                {
                    "object": "list",
                    "data": [{"id": NAME, "object": "model", "created": 0, "owned_by": "local"}],
                }
            )
        else:
            self.error("Unknown endpoint", 404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error("Unknown endpoint", 404)
        if self.headers.get_content_type() != "application/json":
            return self.error("Expected application/json", 415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BYTES:
                return self.error("Expected a JSON body up to 8 MiB", 413)
            data = json.loads(self.rfile.read(size))
            result = self.server.backend(data)
        except (ValueError, RecursionError) as exc:
            return self.error(str(exc))
        except Exception:
            traceback.print_exc()
            return self.error("Generation failed. Check the server log.", 500)
        self.send_json(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="diffusion")
    parser.add_argument("--model-dir", default="models/" + NAME)
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    from clover_a100.backend import Backend

    # Reserve the port before loading weights, but only listen once ready.
    with HTTPServer(("127.0.0.1", args.port), Handler, bind_and_activate=False) as server:
        server.server_bind()
        server.backend = Backend(args.mode, args.model_dir)
        server.server_activate()
        print(f"Serving {args.mode} on http://127.0.0.1:{server.server_port}/v1", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

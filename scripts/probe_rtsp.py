"""Read-only RTSP probe for the car's camera.

Sends only RTSP OPTIONS and DESCRIBE over TCP. It never sends SETUP/PLAY (so it does not
start a stream) and never touches the UDP control port (so it cannot move the car).

    python scripts/probe_rtsp.py [--host 172.16.11.1] [--port 554] [--timeout 3]

Exit code: 0 = a path returned 200 OK, 1 = none did, 2 = TCP connection failed.
"""
from __future__ import annotations

import argparse
import socket
import sys
import time

PATHS = ["", "/", "/live", "/stream", "/stream0", "/stream1", "/video", "/h265", "/cam",
         "/0", "/1", "/live/ch00_0", "/ch0_0.264", "/ch0_0.265", "/av0_0",
         "/livestream/11", "/livestream/12", "/h265/ch1/main/av_stream",
         "/live/ch00_1"]  # the path used by starter/ and src/config.py


def parse_headers(head: str) -> dict:
    pairs = (line.split(":", 1) for line in head.split("\r\n")[1:] if ":" in line)
    return {k.strip().lower(): v.strip() for k, v in pairs}


def request(sock: socket.socket, method: str, url: str, cseq: int) -> tuple:
    """Send one request; return (status line, headers, body)."""
    extra = "Accept: application/sdp\r\n" if method == "DESCRIBE" else ""
    sock.sendall(f"{method} {url} RTSP/1.0\r\nCSeq: {cseq}\r\n"
                 f"User-Agent: rtsp-probe\r\n{extra}\r\n".encode("ascii"))
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError(f"closed by server after {len(data)} bytes")
        data += chunk
    raw_head, body = data.split(b"\r\n\r\n", 1)
    head = raw_head.decode("utf-8", "replace")
    headers = parse_headers(head)
    try:
        length = int(headers.get("content-length", "0"))
    except ValueError:
        length = 0
    while len(body) < length:
        chunk = sock.recv(4096)
        if not chunk:
            break
        body += chunk
    return head.split("\r\n")[0], headers, body.decode("utf-8", "replace")


def probe(host: str, port: int, method: str, url: str, timeout: float) -> tuple:
    """One request on its own connection, closed before the next (the camera allows one client)."""
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            return request(sock, method, url, 1)
    except OSError as exc:
        return f"<{type(exc).__name__}: {exc}>", {}, ""


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only RTSP path probe")
    ap.add_argument("--host", default="172.16.11.1")
    ap.add_argument("--port", type=int, default=554)
    ap.add_argument("--timeout", type=float, default=3.0)
    args = ap.parse_args()

    try:
        t0 = time.perf_counter()
        with socket.create_connection((args.host, args.port), timeout=args.timeout):
            print(f"TCP {args.host}:{args.port} open ({(time.perf_counter() - t0) * 1000:.1f} ms)\n")
    except OSError as exc:
        print(f"TCP {args.host}:{args.port} FAILED: {exc}")
        return 2

    working = []
    for path in PATHS:
        url = f"rtsp://{args.host}:{args.port}{path}"
        print(repr(path))
        for method in ("OPTIONS", "DESCRIBE"):
            status, headers, body = probe(args.host, args.port, method, url, args.timeout)
            note = "".join(f"  [{k}: {headers[k]}]" for k in ("public", "www-authenticate")
                           if k in headers)
            print(f"  {method:8s} {status}{note}")
            time.sleep(0.1)
        if status.split()[1:2] == ["200"]:   # status of the DESCRIBE
            working.append(url)
            if len(working) == 1:
                print(f"\n----- full DESCRIBE response for {url} -----\n{status}")
                print("\n".join(f"{k}: {v}" for k, v in headers.items()))
                print(f"\n{body.strip()}\n----- end -----\n")

    print("\nDESCRIBE 200 OK:", *(working or ["none"]), sep="\n  ")
    return 0 if working else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Agent-managed lightweight local HTTP server for speech_review.html and singing_review.html.

Serves an existing review HTML page, streams its referenced local WAV audio with HTTP Range
support, atomically saves review decisions to a fixed JSON file on every edit, and exits
automatically when the user clicks "完成并关闭" or closes the browser tab (with a short
grace period so F5 refreshes never kill the server).
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import socket
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

DATA_SCRIPT_RE = re.compile(r'(<script[^>]*\bid=["\']data["\'][^>]*>)(.*?)(</script>)', re.S)


def _resolve_audio_url(raw_url: str, page_dir: Path) -> Path | None:
    if not raw_url:
        return None
    if raw_url.startswith("file://"):
        parsed = urlparse(raw_url)
        p = Path(url2pathname(parsed.path))
        return p if p.is_file() else None
    p = (page_dir / unquote(raw_url)).resolve()
    return p if p.is_file() else None


def _prepare_served_html(page_path: Path) -> tuple[bytes, dict[str, Path]]:
    """Rewrite embedded audio URLs in review.html to /media/<idx> and whitelist exact WAV paths."""
    html = page_path.read_text(encoding="utf-8")
    page_dir = page_path.resolve().parent
    media_map: dict[str, Path] = {}

    m = DATA_SCRIPT_RE.search(html)
    if not m:
        return html.encode("utf-8"), media_map

    try:
        payload = json.loads(m.group(2))
    except Exception:
        return html.encode("utf-8"), media_map

    rows = payload["items"] if isinstance(payload, dict) and isinstance(payload.get("items"), list) else (
        payload if isinstance(payload, list) else []
    )

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        raw_url = row.get("url", "")
        resolved = _resolve_audio_url(raw_url, page_dir)
        if resolved is not None:
            key = f"a{idx}{resolved.suffix.lower() or '.wav'}"
            media_map[key] = resolved
            row["url"] = f"/media/{key}"

    rewritten = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    served_html = html[: m.start(2)] + rewritten + html[m.end(2) :]
    return served_html.encode("utf-8"), media_map


def serve_review(
    page_path: Path,
    save_path: Path,
    *,
    port: int = 8781,
    open_browser: bool = True,
    auto_exit: bool = True,
    bye_grace_sec: float = 6.0,
) -> None:
    page_path = page_path.resolve()
    save_path = save_path.resolve()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    served_bytes, media_map = _prepare_served_html(page_path)
    lock = threading.Lock()
    state = {
        "seen_client": False,
        "last_heartbeat": 0.0,
        "bye_at": 0.0,
        "shutdown_requested": False,
    }

    def load_saved():
        if save_path.is_file():
            try:
                return json.loads(save_path.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def write_saved(payload) -> None:
        tmp = save_path.with_suffix(save_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(save_path)

    server_holder: dict[str, ThreadingHTTPServer] = {}

    def trigger_shutdown(reason: str) -> None:
        srv = server_holder.get("server")
        if srv is not None:
            print(f"Review server stopping ({reason}). Saved file: {save_path}", flush=True)
            threading.Thread(target=srv.shutdown, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            pass

        def send_json(self, payload, status=HTTPStatus.OK) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html", "/review.html"):
                with lock:
                    state["seen_client"] = True
                    state["last_heartbeat"] = time.monotonic()
                    state["bye_at"] = 0.0
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(served_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(served_bytes)
                return

            if path == "/api/saved":
                with lock:
                    state["seen_client"] = True
                    state["last_heartbeat"] = time.monotonic()
                    state["bye_at"] = 0.0
                    saved = load_saved()
                self.send_json({"ok": True, "save_path": str(save_path), "saved": saved})
                return

            if path.startswith("/media/"):
                key = unquote(path[len("/media/") :])
                fpath = media_map.get(key)
                if not fpath or not fpath.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                size = fpath.stat().st_size
                ctype = mimetypes.guess_type(str(fpath))[0] or "audio/wav"
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    spec = rng[6:].split(",")[0].strip()
                    s_str, _, e_str = spec.partition("-")
                    start = int(s_str) if s_str else 0
                    end = min(int(e_str) if e_str else size - 1, size - 1)
                    if start > end or start < 0:
                        self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        return
                    with fpath.open("rb") as f:
                        f.seek(start)
                        chunk = f.read(end - start + 1)
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                data = fpath.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""

            if path == "/api/heartbeat":
                with lock:
                    state["seen_client"] = True
                    state["last_heartbeat"] = time.monotonic()
                    state["bye_at"] = 0.0
                self.send_json({"ok": True})
                return

            if path == "/api/bye":
                with lock:
                    if state["seen_client"]:
                        state["bye_at"] = time.monotonic()
                self.send_json({"ok": True})
                return

            if path == "/api/shutdown":
                if raw:
                    try:
                        body = json.loads(raw.decode("utf-8"))
                    except Exception as exc:
                        self.send_json(
                            {"ok": False, "saved": False, "error": f"invalid json: {exc}", "save_path": str(save_path)},
                            HTTPStatus.BAD_REQUEST,
                        )
                        return
                    if "payload" in body:
                        try:
                            with lock:
                                write_saved(body["payload"])
                                state["seen_client"] = True
                                state["last_heartbeat"] = time.monotonic()
                                state["bye_at"] = 0.0
                        except Exception as exc:
                            self.send_json(
                                {"ok": False, "saved": False, "error": str(exc), "save_path": str(save_path)},
                                HTTPStatus.INTERNAL_SERVER_ERROR,
                            )
                            return
                with lock:
                    state["shutdown_requested"] = True
                self.send_json({"ok": True, "saved": True, "save_path": str(save_path)})
                threading.Timer(0.25, lambda: trigger_shutdown("user clicked finish")).start()
                return

            if path == "/api/save":
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self.send_json({"ok": False, "error": f"invalid json: {exc}"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    with lock:
                        state["seen_client"] = True
                        state["last_heartbeat"] = time.monotonic()
                        state["bye_at"] = 0.0
                        write_saved(payload)
                except Exception as exc:
                    self.send_json(
                        {"ok": False, "error": str(exc), "save_path": str(save_path)},
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                    )
                    return
                self.send_json({"ok": True, "save_path": str(save_path)})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    chosen_port = port
    for p in (port, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", p))
                chosen_port = s.getsockname()[1]
                break
        except OSError:
            continue

    server = ThreadingHTTPServer(("127.0.0.1", chosen_port), Handler)
    server_holder["server"] = server

    stop_watch = threading.Event()
    if auto_exit:
        def watchdog() -> None:
            while not stop_watch.wait(1.0):
                with lock:
                    if state["shutdown_requested"]:
                        return
                    now = time.monotonic()
                    if state["seen_client"] and state["bye_at"] > 0 and (now - state["bye_at"]) >= bye_grace_sec:
                        state["shutdown_requested"] = True
                        trigger_shutdown("browser tab closed")
                        return
                    if state["seen_client"] and state["last_heartbeat"] > 0 and (now - state["last_heartbeat"]) >= 25.0:
                        state["shutdown_requested"] = True
                        trigger_shutdown("client heartbeat timeout")
                        return
        threading.Thread(target=watchdog, daemon=True).start()

    url = f"http://127.0.0.1:{chosen_port}/"
    print(f"Review server running at {url}", flush=True)
    print(f"Page: {page_path}", flush=True)
    print(f"Fixed save target: {save_path}", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        stop_watch.set()
        server.server_close()


def _bat_path_expr(target: Path, bat_dir: Path) -> str:
    try:
        rel = target.resolve().relative_to(bat_dir.resolve())
        return "%~dp0" + str(rel).replace("/", "\\")
    except ValueError:
        return str(target.resolve())


def write_launcher_bat(
    launcher_path: Path,
    page_path: Path,
    save_path: Path,
    *,
    port: int = 8781,
    auto_exit: bool = True,
) -> Path:
    """Write a UTF-8 Windows .bat launcher (typically placed at <PROJECT> root)."""
    launcher_path = launcher_path.resolve()
    launcher_path.parent.mkdir(parents=True, exist_ok=True)
    bat_dir = launcher_path.parent
    script_path = Path(__file__).resolve()
    py_exe = Path(sys.executable).resolve()
    page_expr = _bat_path_expr(page_path, bat_dir)
    save_expr = _bat_path_expr(save_path, bat_dir)
    extra = "" if auto_exit else " --no-auto-exit"
    lines = [
        "@echo off",
        "chcp 65001 >nul",
        "setlocal",
        "set PYTHONUTF8=1",
        f'set "PY={py_exe}"',
        f'set "SCRIPT={script_path}"',
        "echo 正在启动本地复核台（关闭浏览器标签页或点右上角「完成并关闭」后本窗口自动退出）...",
        f'"%PY%" -B -u -X utf8 "%SCRIPT%" --page "{page_expr}" --save "{save_expr}" --port {port}{extra}',
        "if errorlevel 1 (",
        "  echo.",
        "  echo 启动失败，请查看上方报错信息。",
        "  pause",
        ")",
        "",
    ]
    launcher_path.write_bytes("\r\n".join(lines).encode("utf-8"))
    return launcher_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--page", type=Path, required=True, help="Path to speech_review or singing_review HTML file")
    ap.add_argument("--save", type=Path, default=None, help="Fixed JSON output path (default: <page_dir>/decisions.json)")
    ap.add_argument("--port", type=int, default=8781)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-auto-exit", action="store_true", help="Keep running even after browser tab closes")
    ap.add_argument("--write-launcher", type=Path, default=None, help="Write a double-clickable Windows .bat launcher (recommended at <PROJECT> root)")
    ap.add_argument("--only-launcher", action="store_true", help="Only write the .bat launcher without starting the server now")
    args = ap.parse_args()

    page = args.page.resolve()
    if not page.is_file():
        raise SystemExit(f"Review HTML not found: {page}")
    save_path = args.save.resolve() if args.save else (page.parent / "decisions.json")
    if args.write_launcher:
        bat = write_launcher_bat(
            args.write_launcher,
            page,
            save_path,
            port=args.port,
            auto_exit=not args.no_auto_exit,
        )
        print(f"Launcher written: {bat}", flush=True)
        if args.only_launcher:
            return
    serve_review(
        page,
        save_path,
        port=args.port,
        open_browser=not args.no_browser,
        auto_exit=not args.no_auto_exit,
    )


if __name__ == "__main__":
    main()

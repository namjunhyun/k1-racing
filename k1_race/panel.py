"""레이스 웹 패널 서버. 표준 라이브러리만 쓴다.

모든 요청에 비밀번호가 필요하고, 바꾸는 요청에는 X-K1-Panel 헤더도 필요하다.
다른 웹사이트는 이 헤더를 붙일 수 없어 몰래 로봇을 움직일 수 없다.
경기 모드의 편집 금지는 화면이 아니라 여기(RaceCore)에서 막는다.
"""
import base64
import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .track import TrackError

PAGE = Path(__file__).with_name("panel.html")
MAX_BODY = 2_000_000


def serve(core, host, port, password):
    """뒤에서 돌아가는 서버를 띄우고 돌려준다."""
    if not password:
        raise ValueError("패널 비밀번호가 비어 있습니다")
    server = ThreadingHTTPServer((host, port), type("Bound", (Handler,), {"core": core, "password": password}))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class Handler(BaseHTTPRequestHandler):
    core = None
    password = ""
    timeout = 10
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    # --- 공통 ---
    def _send(self, code, body, kind="application/json"):
        if kind == "application/json":
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        if code == 401:
            self.send_header("WWW-Authenticate", 'Basic realm="K1", charset="UTF-8"')
        if code >= 400:
            self.close_connection = True
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _allowed(self):
        kind, _, token = self.headers.get("Authorization", "").partition(" ")
        try:
            given = base64.b64decode(token, validate=True).partition(b":")[2] if kind == "Basic" else b""
        except ValueError:
            given = b""
        if hmac.compare_digest(given, self.password.encode()):
            return True
        self._send(401, {"error": "비밀번호가 필요합니다"})
        return False

    def _body(self):
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise TrackError("본문 길이가 없습니다") from None
        if not 0 <= size <= MAX_BODY:
            raise TrackError("본문이 너무 큽니다")

        def reject(token):
            raise TrackError(f"{token} 값은 쓸 수 없습니다")
        try:
            data = json.loads(self.rfile.read(size), parse_constant=reject)
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            raise TrackError("JSON 형식이 아닙니다") from None
        if not isinstance(data, dict):
            raise TrackError("JSON 객체가 필요합니다")
        return data

    # --- 읽기 ---
    def do_GET(self):
        if not self._allowed():
            return
        core = self.core
        if self.path == "/":
            self._send(200, PAGE.read_bytes(), "text/html")
        elif self.path == "/api/state":
            self._send(200, core.status())
        elif self.path == "/api/track":
            with core.lock:
                self._send(200, core.track.to_dict() if core.track else None)
        elif self.path == "/api/bend_sectors":
            try:
                self._send(200, core.bend_sectors())
            except TrackError as exc:
                self._send(400, {"error": str(exc)})
        elif self.path == "/api/backups":
            self._send(200, core.backups())
        else:
            self._send(404, {"error": "없는 주소입니다"})

    # --- 바꾸기 ---
    def do_PUT(self):
        self._change({"/api/track": self._track})

    def do_POST(self):
        self._change({"/api/command": self._command, "/api/record": self._record, "/api/restore": self._restore})

    def _change(self, routes):
        if not self._allowed():
            return
        if self.headers.get("X-K1-Panel") != "1":
            return self._send(403, {"error": "패널 화면에서 보낸 요청이 아닙니다"})
        action = routes.get(self.path)
        if action is None:
            return self._send(404, {"error": "없는 주소입니다"})
        try:
            self._send(200, {"ok": True, **(action(self._body()) or {})})
        except PermissionError as exc:
            self._send(423, {"error": str(exc)})
        except TrackError as exc:
            self._send(400, {"error": str(exc)})

    def _track(self, data):
        self.core.set_track(data)

    def _command(self, data):
        actions = {
            "start": self.core.start, "stop": self.core.stop, "reset": self.core.reset_run,
            "race_on": lambda: self.core.set_race_mode(True), "race_off": lambda: self.core.set_race_mode(False),
        }
        name = data.get("name")
        if not isinstance(name, str) or name not in actions:
            raise TrackError("모르는 명령입니다")
        actions[name]()

    def _record(self, data):
        action = data.get("action")
        if action == "start":
            self.core.record_start()
        elif action == "cancel":
            self.core.record_cancel()
        elif action == "finish":
            return {"dropped": len(self.core.record_finish()), "line": self.core.line_from}
        else:
            raise TrackError("모르는 기록 명령입니다")

    def _restore(self, data):
        self.core.restore(data.get("name"))

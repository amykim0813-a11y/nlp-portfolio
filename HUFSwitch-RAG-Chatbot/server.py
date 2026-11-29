"""
HTML 화면(다른 팀원 UI)을 final_pipeline.py에 연결하는 작은 서버. 추가 설치 없이 실행됨.

실행: python server.py   → 브라우저에서 http://localhost:8502
  GET  /      : web/index.html
  POST /ask   : {"question": "...", "schools": ["선택한 학교", ...]}
             → {"answer", "sources": [{school, term, section, snippet}], "type", "route", "seconds"}
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from final_pipeline import answer

BASE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(BASE, "web", "index.html")
PORT = 8502


def with_schools(question, schools):
    """화면에서 고른 학교가 질문에 없으면 질문 앞에 붙임 (폼 질문 실험과 같은 방식)."""
    missing = [s for s in schools if s.lower() not in question.lower()]
    if not missing:
        return question
    if len(schools) == 1:
        return f"{schools[0]} {question}"
    return f"{'와 '.join(schools)} 중 {question}"


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(PAGE, encoding="utf-8") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path != "/ask":
            return self._send(404, "not found", "text/plain; charset=utf-8")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            r = answer(with_schools(body.get("question", ""), body.get("schools", [])))
            out = {"answer": r["answer"], "type": r["type"], "route": r["route"], "seconds": r["seconds"],
                   "sources": [{"school": s["university"], "term": s["semester"], "section": s["section"],
                                "snippet": s["text"]}  # 화면에서 펼치면 원문 전체를 보여줌
                               for s in r["sources"]]}
            self._send(200, json.dumps(out, ensure_ascii=False), "application/json; charset=utf-8")
        except Exception as e:
            self._send(500, json.dumps({"error": type(e).__name__}), "application/json; charset=utf-8")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"http://localhost:{PORT}")
    ThreadingHTTPServer(("localhost", PORT), Handler).serve_forever()

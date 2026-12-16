"""Run the translation UI and a local llama.cpp inference process."""
import atexit
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen
from translator import LANGUAGES, LOADED_ADAPTERS, MODEL_URL, translate

ROOT = Path(__file__).resolve().parent
STATUS = {"ready": False, "message": "正在加载本地模型…"}
LOCK = threading.Lock()
PROCESS = None


def load_model():
    global PROCESS
    try:
        executable = ROOT / "runtime" / "llama" / "llama-server.exe"
        if not executable.exists():
            executable = ROOT / "runtime" / "llama" / "llama.exe"
        command = [str(executable)]
        if executable.name == "llama.exe":
            command.append("serve")
        command += ["-m", str(ROOT / "models" / "Hy-MT2-1.8B-Q8_0.gguf"),
                    "--host", "127.0.0.1", "--port", "7861", "-c", "8192",
                    "-ngl", "99", "--parallel", "1", "--jinja", "-t", "8"]
        for _, path in LOADED_ADAPTERS:
            command += ["--lora", str(path)]
        if LOADED_ADAPTERS:
            command.append("--lora-init-without-apply")
        (ROOT / "results").mkdir(exist_ok=True)
        with (ROOT / "results" / "engine.log").open("w", encoding="utf-8") as log:
            PROCESS = subprocess.Popen(command, cwd=executable.parent,
                stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        for _ in range(120):
            if PROCESS.poll() is not None:
                raise RuntimeError("推理程序启动失败，请查看 results/engine.log。")
            try:
                with urlopen(MODEL_URL + "/health", timeout=2) as response:
                    if response.status == 200:
                        STATUS.update(ready=True, message="本地模型就绪")
                        return
            except OSError:
                pass
            time.sleep(1)
        raise RuntimeError("模型加载超时，请查看 results/engine.log。")
    except Exception as error:
        STATUS.update(ready=False, message=str(error))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, value, code=200):
        data = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/status":
            available = {mode for mode, _ in LOADED_ADAPTERS}
            self.send_json(dict(**STATUS, languages=LANGUAGES,
                                domain_available="domain" in available, public_available="public" in available))
        elif self.path == "/":
            content = (ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/translate":
            self.send_error(404)
            return
        if not STATUS["ready"]:
            self.send_json({"error": STATUS["message"]}, 503)
            return
        size = int(self.headers.get("Content-Length", 0))
        if size <= 0 or size > 200000:
            self.send_json({"error": "请求为空或内容过长。"}, 400)
            return
        try:
            body = json.loads(self.rfile.read(size))
            mode = body.get("mode", "general")
            if mode in {"domain", "public"} and mode not in {name for name, _ in LOADED_ADAPTERS}:
                raise ValueError("所选自训练模型尚未安装。")
            events = translate(body.get("text", ""), body.get("source", "auto"),
                               body.get("target", "en"), body.get("glossary", ""),
                               body.get("mode", "general"))
            first = next(events)
        except (ValueError, TypeError, AttributeError) as error:
            self.send_json({"error": str(error)}, 400)
            return
        if not LOCK.acquire(blocking=False):
            self.send_json({"error": "已有翻译任务正在处理，请稍后再试。"}, 409)
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.emit(first)
            try:
                for event in events:
                    self.emit(event)
            except Exception as error:
                self.emit(dict(type="error", error=str(error)))
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            LOCK.release()

    def emit(self, event):
        self.wfile.write((json.dumps(event, ensure_ascii=False)+"\n").encode("utf-8"))
        self.wfile.flush()


def stop():
    if PROCESS is not None and PROCESS.poll() is None:
        PROCESS.terminate()


if __name__ == "__main__":
    atexit.register(stop)
    server = ThreadingHTTPServer(("127.0.0.1", 7860), Handler)
    threading.Thread(target=load_model, daemon=True).start()
    print("Local Translator: http://127.0.0.1:7860", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        stop()

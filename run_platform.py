from __future__ import annotations

import subprocess
import sys
import time

import httpx


def main() -> None:
    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.app:app", "--host", "127.0.0.1", "--port", "8000"]
    )
    print("Iniciando backend FastAPI en http://127.0.0.1:8000 ...")

    for _ in range(30):
        try:
            r = httpx.get("http://127.0.0.1:8000/health", timeout=1.5)
            if r.status_code == 200:
                print("FastAPI listo.")
                break
        except Exception:
            time.sleep(0.5)

    ui_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "src/ui/streamlit_app.py",
            "--server.address",
            "127.0.0.1",
            "--server.port",
            "8501",
            "--server.headless",
            "true",
        ]
    )
    print("Streamlit listo en http://127.0.0.1:8501 (Ctrl+C para detener ambos servicios)")

    try:
        ui_proc.wait()
    except KeyboardInterrupt:
        print("\nDeteniendo FastAPI y Streamlit...")
    finally:
        for proc in (ui_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()

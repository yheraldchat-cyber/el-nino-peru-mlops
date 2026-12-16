from __future__ import annotations

import subprocess
import sys


def main() -> None:
    subprocess.run(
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
        ],
        check=True,
    )


if __name__ == "__main__":
    main()

"""Command-line interface for nnviz."""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

from nnviz.server.http_server import serve


def _fmt_float(val: object, spec: str = ".4f") -> str:
    if val is None:
        return "—"
    try:
        return format(float(val), spec)
    except (TypeError, ValueError):
        return str(val)


def _find_app_browser() -> Optional[str]:
    """Locate a Chromium-based browser supporting ``--app=<url>``."""
    if sys.platform == "darwin":
        candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            str(Path.home() / "Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        ]
        for path in candidates:
            if Path(path).is_file():
                return path
        names = ("google-chrome", "chromium", "chromium-browser", "microsoft-edge")
    elif sys.platform == "win32":
        names = ("chrome", "msedge", "chromium")
    else:
        names = ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "brave-browser")

    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def _open_app_window(url: str) -> bool:
    """Open ``url`` in a standalone frameless browser window, falling back to default browser."""
    browser = _find_app_browser()
    if browser:
        try:
            subprocess.Popen(
                [browser, f"--app={url}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except OSError:
            pass
    try:
        return bool(webbrowser.open(url))
    except Exception:
        return False


def _schedule_app_window(host: str, port: int) -> None:
    """Wait briefly until the server accepts TCP connections, then open the app window."""
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{connect_host}:{port}/"

    def _wait_and_open() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((connect_host, port), timeout=0.25):
                    break
            except OSError:
                time.sleep(0.05)
        _open_app_window(url)

    thread = threading.Thread(target=_wait_and_open, daemon=True)
    thread.start()


def _snapshot_py_mtimes(root: Path) -> dict[Path, int]:
    mtimes: dict[Path, int] = {}
    if not root.is_dir():
        return mtimes
    for p in root.rglob("*.py"):
        try:
            mtimes[p] = p.stat().st_mtime_ns
        except OSError:
            continue
    return mtimes


def _run_with_reload(args: argparse.Namespace) -> int:
    """Supervise child server and restart automatically whenever any .py file changes."""
    pkg_root = Path(__file__).resolve().parent
    child_cmd = [sys.executable, "-m", "nnviz", "serve"]
    if args.path_or_dir is not None:
        child_cmd.append(str(args.path_or_dir))
    child_cmd.extend(["--host", str(args.host), "--port", str(args.port), "--no-browser"])

    env = dict(os.environ)
    env["NNVIZ_RELOAD_CHILD"] = "1"

    print("nnviz --reload active (auto-restarts on .py edits, live-refreshes browser on HTML/CSS/JS edits).")
    if not args.no_browser:
        if getattr(args, "app", False):
            _schedule_app_window(args.host, args.port)
        else:
            def _open_tab() -> None:
                connect_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    try:
                        with socket.create_connection((connect_host, args.port), timeout=0.25):
                            break
                    except OSError:
                        time.sleep(0.05)
                try:
                    webbrowser.open(f"http://{connect_host}:{args.port}/")
                except Exception:
                    pass
            threading.Thread(target=_open_tab, daemon=True).start()

    prev = _snapshot_py_mtimes(pkg_root)
    proc = subprocess.Popen(child_cmd, env=env)
    try:
        while True:
            time.sleep(0.5)
            curr = _snapshot_py_mtimes(pkg_root)
            if curr != prev:
                prev = curr
                print("\nDetected Python change — restarting nnviz server...")
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                proc = subprocess.Popen(child_cmd, env=env)
            elif proc.poll() is not None:
                return int(proc.returncode or 0)
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("\nStopped.")
        return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    if bool(getattr(args, "reload", False)) and os.environ.get("NNVIZ_RELOAD_CHILD") != "1":
        return _run_with_reload(args)
    target = args.path_or_dir
    if target is None:
        default_runs = Path.cwd() / "runs"
        target = str(default_runs) if default_runs.is_dir() else str(Path.cwd())
    use_app = bool(getattr(args, "app", False))
    open_browser = not args.no_browser
    if use_app and open_browser:
        _schedule_app_window(args.host, args.port)
        open_browser = False
    serve(
        target,
        host=args.host,
        port=args.port,
        open_browser=open_browser,
        reload=(os.environ.get("NNVIZ_RELOAD_CHILD") == "1"),
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.is_file():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1

    from nnviz.storage.reader import RunReader

    with RunReader(path) as reader:
        meta = reader.meta or {}
        graph = meta.get("graph") or {}
        nodes = graph.get("nodes") or []
        edges = graph.get("edges") or []
        timeline = reader.timeline() if hasattr(reader, "timeline") else []
        index = getattr(reader, "index", None)
        step_count = len(index) if index is not None else len(timeline)

        size_bytes = path.stat().st_size
        total_params = meta.get("total_params", graph.get("total_params", 0))
        final = timeline[-1] if timeline else {}

        print(f"nnviz Run Inspection: {path.name}")
        print("-" * 56)
        rows = [
            ("Run name", meta.get("run_name", path.stem)),
            ("Model name", meta.get("model_name", "—")),
            ("Format version", meta.get("format_version", 1)),
            ("Created at", meta.get("created_at", "—")),
            ("File size", f"{size_bytes:,} bytes ({size_bytes / (1024 * 1024):.2f} MiB)"),
            ("Total params", f"{int(total_params):,}" if total_params is not None else "—"),
            ("Tracer mode", graph.get("tracer_mode", "—")),
            ("Graph nodes", len(nodes)),
            ("Graph edges", len(edges)),
            ("Recorded steps", step_count),
            ("Final step", final.get("step", "—")),
            ("Final epoch", final.get("epoch", "—")),
            ("Final loss", _fmt_float(final.get("loss"))),
            ("Final train acc", _fmt_float(final.get("train_acc"))),
            ("Final val acc", _fmt_float(final.get("val_acc"))),
        ]
        width = max(len(k) for k, _ in rows)
        for k, v in rows:
            print(f"  {k:<{width}}  :  {v}")

        if nodes:
            print("\nLayers:")
            for n in nodes:
                nid = n.get("id", "?")
                name = n.get("name", nid)
                op = n.get("op_kind", n.get("module_type", "?"))
                params = n.get("params", 0)
                print(f"  - {name:<24} ({op:<12})  params={int(params):>9,}")

    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    runs_dir = Path.cwd() / "runs"
    existing = list(runs_dir.glob("*.nnviz")) if runs_dir.is_dir() else []
    if not existing:
        gen_script = Path.cwd() / "scripts" / "generate_demos.py"
        if not gen_script.is_file():
            # Also check relative to package root
            gen_script = Path(__file__).resolve().parent.parent / "scripts" / "generate_demos.py"
        if not gen_script.is_file():
            print("Error: scripts/generate_demos.py not found and no runs/*.nnviz exist.", file=sys.stderr)
            return 1
        print(f"Generating demo recordings via {gen_script}...")
        result = subprocess.run([sys.executable, str(gen_script)], check=False)
        if result.returncode != 0:
            print(f"Error: generate_demos.py exited with status {result.returncode}", file=sys.stderr)
            return result.returncode

    serve(
        runs_dir,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nnviz",
        description="Drafting-table neural network visualizer & recording inspector.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Serve .nnviz recordings and the web UI.")
    p_serve.add_argument("path_or_dir", nargs="?", default=None, help="Path to a .nnviz file or directory of runs.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_serve.add_argument("--no-browser", action="store_true", help="Do not open a browser window automatically.")
    p_serve.add_argument(
        "--app",
        action="store_true",
        help="Open in a standalone frameless browser app window (Chrome/Chromium/Edge), falling back to default browser.",
    )
    p_serve.add_argument(
        "--reload",
        action="store_true",
        help="Auto-reload open browser on HTML/CSS/JS edits and restart server on Python edits.",
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_inspect = sub.add_parser("inspect", help="Print summary table for a .nnviz recording.")
    p_inspect.add_argument("path", help="Path to a .nnviz file.")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_demo = sub.add_parser("demo", help="Generate demo recordings if needed and serve runs/.")
    p_demo.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    p_demo.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_demo.add_argument("--no-browser", action="store_true", help="Do not open a browser window automatically.")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

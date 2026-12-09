from __future__ import annotations

import argparse
import asyncio
import os
import signal
import subprocess
import time
import uuid
from collections.abc import Coroutine
from pathlib import Path
from typing import Any


def _load_env(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


_load_env(Path(__file__).resolve().parent.parent / ".env")

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from miner404.pipeline import run
from miner404.versions import ACTIVE_PLAN

__all__ = ["generate"]


class _Bridge:
    def __init__(self, witness: Any, loop: asyncio.AbstractEventLoop) -> None:
        self._witness = witness
        self._loop = loop

    def _wait(self, call: Coroutine[Any, Any, Any]) -> Any:
        return asyncio.run_coroutine_threadsafe(call, self._loop).result()

    def create(self, *, request_id: int = 0, **params: Any) -> Any:
        return self._wait(self._witness.responses.create(request_id=request_id, **params))

    def render(self, source: str, options: Any) -> bytes:
        return self._wait(self._witness.render(source, options))


async def generate(image: bytes, seed: int, witness: Any) -> str | None:
    bridge = _Bridge(witness, asyncio.get_running_loop())
    return await asyncio.to_thread(run, image, seed, bridge, bridge, ACTIVE_PLAN)


# Live generate() waits this long on witness.render. Local uses the same budget.
_LIVE_RENDER_TIMEOUT = 240.0
_LIVE_RENDERER_URL = "http://127.0.0.1:8000"
# The witness pod listens on 8000 and renders on 8002. Local has no witness on 8000, so the same
# renderer process listens here. The browser, pools, and deadlines match the pod.
_LIVE_RENDERER_PORT = 8000
_LIVE_CHROMIUM = "/usr/bin/chromium"
_LIVE_CHROMIUM_LIBS = "/opt/live-chromium/usr/lib/x86_64-linux-gnu"
_POD_RENDER_ENV = {
    "PUPPETEER_EXECUTABLE_PATH": _LIVE_CHROMIUM,
    "STATIC_PORT": "3000",
    "RENDER_POOL_SIZE": "1",
    "VALIDATION_POOL_SIZE": "1",
    "RENDER_TIMEOUT_MS": "30000",
    "FINAL_RENDER_TIMEOUT_MS": "150000",
    "VALIDATION_TIMEOUT_MS": "5000",
}


def _renderer_ready(url: str) -> bool:
    import httpx

    try:
        response = httpx.get(url.rstrip("/") + "/ping", timeout=2.0)
    except httpx.HTTPError:
        return False
    return response.status_code == 200


def _listener_pid(port: int) -> int | None:
    result = subprocess.run(
        ["ss", "-ltnp", f"sport = :{port}"],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in result.stdout.splitlines():
        marker = "pid="
        start = line.find(marker)
        if start < 0:
            continue
        digits = []
        for char in line[start + len(marker):]:
            if char.isdigit():
                digits.append(char)
            else:
                break
        if digits:
            return int("".join(digits))
    return None


def _process_env(pid: int) -> dict[str, str]:
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return {}
    found: dict[str, str] = {}
    for item in raw.split(b"\0"):
        if b"=" not in item:
            continue
        key, value = item.split(b"=", 1)
        found[key.decode()] = value.decode(errors="replace")
    return found


def _live_renderer_running() -> bool:
    if not _renderer_ready(_LIVE_RENDERER_URL):
        return False
    pid = _listener_pid(_LIVE_RENDERER_PORT)
    if pid is None:
        return False
    env = _process_env(pid)
    return all(env.get(key) == value for key, value in _POD_RENDER_ENV.items())


def _stop_listener(pid: int) -> None:
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if not Path(f"/proc/{pid}").exists():
            return
        time.sleep(0.2)
    os.kill(pid, signal.SIGKILL)


def _start_live_renderer() -> str:
    """Start render-service-js the way the witness pod does."""
    service = Path(__file__).resolve().parents[1] / "render-service-js"
    if not (service / "node_modules").is_dir():
        raise SystemExit(
            "render-service-js is not installed. From the repo: "
            "PUPPETEER_SKIP_DOWNLOAD=true npm ci --omit=dev --prefix render-service-js"
        )
    if not Path(_LIVE_CHROMIUM).is_file() or not Path(_LIVE_CHROMIUM_LIBS).is_dir():
        raise SystemExit(
            "Chromium 155.0.8059.79 is required at /usr/bin/chromium with its libraries in "
            "/opt/live-chromium, matching the witness pod."
        )
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "LANG": "C.UTF-8",
        "HOME": "/tmp/live-renderer-home",
        "LD_LIBRARY_PATH": _LIVE_CHROMIUM_LIBS,
        "PORT": str(_LIVE_RENDERER_PORT),
        **_POD_RENDER_ENV,
    }
    Path(env["HOME"]).mkdir(parents=True, exist_ok=True)
    prepared = subprocess.run(
        ["node", "--import", str(service / "src" / "software-rendering.js"), "-e", ""],
        cwd=service,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if prepared.returncode != 0:
        detail = (prepared.stderr or prepared.stdout or "software-rendering failed").strip()
        raise SystemExit(detail)
    ini = Path("/usr/lib/chromium/SwiftShader.ini")
    if ini.is_file():
        ini.chmod(0o644)
    log_path = service / ".local-renderer.log"
    process = subprocess.Popen(
        ["node", "src/server.js"],
        cwd=service,
        env=env,
        stdout=log_path.open("ab"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"render service exited ({process.returncode}); see {log_path}")
        if _renderer_ready(_LIVE_RENDERER_URL):
            return _LIVE_RENDERER_URL
        time.sleep(0.5)
    raise SystemExit(f"render service did not become ready; see {log_path}")


def _ensure_live_renderer() -> str:
    if _live_renderer_running():
        return _LIVE_RENDERER_URL
    pid = _listener_pid(_LIVE_RENDERER_PORT)
    if pid is not None:
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        except OSError:
            command = ""
        if "src/server.js" not in command:
            raise SystemExit(f"port {_LIVE_RENDERER_PORT} is already used by pid {pid}")
        _stop_listener(pid)
    return _start_live_renderer()


def _local_renderer() -> Any:
    from renderer_client import RendererClient

    return RendererClient(_ensure_live_renderer(), renderer_id="render-service-js", timeout=_LIVE_RENDER_TIMEOUT)


def _stream_failure(body: bytes) -> tuple[str, str, float | None]:
    """The Codex SSE error code, its message, and the seconds the server asked us to wait."""
    import json

    code, message, delay = "", "", None
    for block in body.decode("utf-8", "replace").replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(line[5:].lstrip() for line in block.splitlines() if line.startswith("data:"))
        if not data or data == "[DONE]":
            continue
        try:
            value = json.loads(data)
        except json.JSONDecodeError:
            continue
        err = value.get("error") if isinstance(value, dict) else None
        if not isinstance(err, dict):
            continue
        code = str(err.get("code") or code)
        message = str(err.get("message") or message)
        headers = err.get("headers") if isinstance(err.get("headers"), dict) else {}
        raw = headers.get("retry-after-ms")
        scale = 1000.0
        if raw is None:
            raw, scale = headers.get("retry-after"), 1.0
        if raw is not None:
            try:
                delay = min(600.0, float(raw) / scale)
            except (TypeError, ValueError):
                delay = None
    return code, message, delay


class _LocalCalls:
    """Local Codex CLI session. No OpenAI API key, no witness pod, and no Codex Cloud task."""

    _STREAM_WAITS = (5, 15, 30, 60)
    _SESSION = str(uuid.uuid4())

    def create(self, *, request_id: int = 0, **params: Any) -> Any:
        import httpx
        from witness_client.auth import subscription_credentials
        from witness_client.request import serialize_body
        from witness_client.response import completed_response

        token, account = subscription_credentials()
        url = "https://chatgpt.com/backend-api/codex/responses"
        mode = "codex"
        headers = {
            "Authorization": f"Bearer {token}",
            "ChatGPT-Account-Id": account,
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            "originator": "codex_exec",
            "User-Agent": "codex_exec/0.172.0",
            "session_id": self._SESSION,
        }
        # The local model list offers Fast (priority). "default" is the shared tier that was refusing the photo calls.
        body = serialize_body({**params, "service_tier": "priority", "stream": True}, mode)
        waits = iter(self._STREAM_WAITS)
        while True:
            print(f"local call {request_id} starting via codex local", flush=True)
            try:
                with httpx.Client(timeout=httpx.Timeout(900, connect=30)) as client:
                    response = client.post(url, content=body, headers=headers)
            except (
                httpx.RemoteProtocolError,
                httpx.ReadError,
                httpx.ConnectError,
                httpx.WriteError,
                httpx.TimeoutException,
            ) as error:
                wait = next(waits, None)
                if wait is None:
                    raise
                print(
                    f"local call {request_id} stream dropped ({type(error).__name__}: {error}); "
                    f"retry in {wait}s",
                    flush=True,
                )
                time.sleep(wait)
                continue
            if response.status_code != 200:
                detail = response.text[:400].replace("\n", " ")
                wait = next(waits, None)
                if wait is not None and response.status_code in {429, 500, 502, 503, 504}:
                    print(
                        f"local call {request_id} HTTP {response.status_code}; retry in {wait}s",
                        flush=True,
                    )
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"{mode} HTTP {response.status_code}: {detail}")
            try:
                result = completed_response(response.content, raise_failed=False)[1]
            except Exception as error:  # WitnessError / provider stream failures
                code, detail, delay = _stream_failure(response.content)
                message = detail or getattr(error, "provider_message", None) or str(error)
                wait = next(waits, None)
                if wait is not None and delay is not None:
                    wait = max(wait, delay)
                retryable = wait is not None and any(
                    sign in f"{code} {message}".lower()
                    for sign in (
                        "streaming error",
                        "inference was not retried",
                        "overloaded",
                        "unusable provider",
                        "server_error",
                        "server_is_overloaded",
                        "internal error",
                        "rate limit",
                        "timeout",
                    )
                )
                if not retryable:
                    raise
                print(
                    f"local call {request_id} {code or 'provider'}: {message}; retry in {wait:.0f}s",
                    flush=True,
                )
                time.sleep(wait)
                continue
            print(f"local call {request_id} status={result.status}", flush=True)
            return result


def _save_local(stem: str, source: str) -> Path:
    path = Path(__file__).resolve().parent.parent / "results" / "my" / f"{stem}.js"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return path


async def _local_main(images: list[str], seed: int) -> None:
    try:
        renderer = _local_renderer()
    except Exception as error:  # noqa: BLE001 — local mode cannot score a module without a renderer
        raise SystemExit(f"local renderer unavailable: {error}") from error
    print("local renderer: on", flush=True)
    batch_started = time.perf_counter()
    for source in images:
        if "://" in source:
            raise SystemExit("--local reads a local image file")
        path = Path(source).expanduser().resolve()
        print(f"local generate {path.name}", flush=True)
        started = time.perf_counter()
        module = await asyncio.to_thread(run, path.read_bytes(), seed, _LocalCalls(), renderer, ACTIVE_PLAN)
        elapsed = time.perf_counter() - started
        if not module:
            raise SystemExit(f"local generate produced nothing for {path.name}")
        written = _save_local(path.stem, module)
        print(f"local module {len(module)} chars -> {written} in {elapsed:.1f}s", flush=True)
    print(f"total generation time {time.perf_counter() - batch_started:.1f}s", flush=True)


async def main() -> None:
    from miner_runtime.batch import run as run_batch

    parser = argparse.ArgumentParser(description="Generate Three.js modules for the round's prompt images.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompts", type=Path, help="text file with one image URL per line")
    inputs.add_argument("--image", action="append", help="image file or HTTP(S) URL; repeat for a small batch")
    parser.add_argument("--seed", type=int, required=True, help="published round seed")
    parser.add_argument("--parallel-prompts", type=int, default=12)
    parser.add_argument("--parallel-calls", type=int, default=12)
    parser.add_argument("--attempts", type=int, default=10, help="passes over unfinished prompts; a missing prompt loses")
    parser.add_argument("--wallet-name", default="miner")
    parser.add_argument("--wallet-hotkey", default="default")
    parser.add_argument("--wallet-path", default="~/.bittensor/wallets")
    parser.add_argument("--api", action="store_true", help="bill the live witness run with OPENAI_API_KEY")
    parser.add_argument("--local", action="store_true", help="call Codex on this machine and skip the witness")
    args = parser.parse_args()

    sources = args.image or [line.strip() for line in args.prompts.read_text().splitlines() if line.strip()]
    if args.local:
        if args.api:
            raise SystemExit("--local uses the Codex login. --api is only for a live witness run.")
        await _local_main(sources, args.seed)
        return

    await run_batch(
        generate,
        {Path(source).stem: source for source in sources},
        args.seed,
        witness_config=Path(__file__).resolve().with_name("witness.json"),
        workers=args.parallel_prompts,
        parallel_calls=args.parallel_calls,
        attempts=args.attempts,
        wallet_name=args.wallet_name,
        wallet_hotkey=args.wallet_hotkey,
        wallet_path=args.wallet_path,
        api=args.api,
    )


if __name__ == "__main__":
    asyncio.run(main())

"""FastAPI application: auth, pairing, transfers, clipboard text, diagnostics."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import os
import shutil
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import network
from .config import Config
from .security import CHUNK_SIZE, TransferError
from .store import HOST_ID, Device, Store


@dataclass
class Auth:
    role: str  # host | client_token | none
    device: Device | None = None


def api_error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


class Runtime:
    def __init__(self, config: Config, logger) -> None:
        self.config = config
        self.log = logger
        self.store = Store(config, logger)
        self.loop: asyncio.AbstractEventLoop | None = None
        self.on_shutdown = None
        self.shutdown_requested = False
        self.host_presence_count = 0
        self.host_presence_seen = False
        self.last_presence_drop: float | None = None
        self.started_at = time.time()

    def schedule_shutdown(self, delay: float = 0.25, reason: str = "host closed the app") -> None:
        if self.shutdown_requested:
            return
        if not self.config.enable_shutdown:
            return
        self.shutdown_requested = True
        self.store.log_event("info", f"Shutting down LocalDrop: {reason}", "server")
        callback = self.on_shutdown
        if callback is None:
            return
        if self.loop is not None and self.loop.is_running():
            self.loop.call_later(delay, callback)
        else:
            callback()


def client_ip(request: Request) -> str:
    return request.client.host if request.client else ""


def is_local_request(runtime: Runtime, ip: str) -> bool:
    if runtime.config.testing and ip == "testclient":
        return True
    try:
        addr = ipaddress.ip_address(ip)
        if addr.is_loopback:
            return True
    except ValueError:
        return False
    with runtime.store.lock:
        local_ips = {i["ip"] for i in runtime.store.interfaces}
    return ip in local_ips


def resolve_auth(runtime: Runtime, request: Request) -> Auth:
    cfg = runtime.config
    ip = client_ip(request)
    host_cookie = request.cookies.get("ld_host") or request.headers.get("x-localdrop-host")
    if host_cookie and _safe_compare(host_cookie, cfg.host_secret) and is_local_request(runtime, ip):
        runtime.store.touch_host()
        return Auth(role="host", device=runtime.store.host_device)
    token = request.cookies.get("ld_token") or request.headers.get("x-localdrop-token")
    if token and _safe_compare(token, cfg.token):
        device_id = request.cookies.get("ld_device") or request.headers.get("x-device-id")
        device = runtime.store.get_device(device_id) if device_id else None
        return Auth(role="client_token", device=device)
    return Auth(role="none", device=None)


def _safe_compare(value: str, expected: str) -> bool:
    import hmac

    try:
        return hmac.compare_digest(str(value), str(expected))
    except Exception:
        return False


def require_host(runtime: Runtime, request: Request) -> Device:
    auth = resolve_auth(runtime, request)
    if auth.role != "host":
        raise api_error(403, "host_only", "This action is only available on the LocalDrop host PC.")
    return auth.device  # type: ignore[return-value]


def require_token(runtime: Runtime, request: Request) -> Auth:
    auth = resolve_auth(runtime, request)
    if auth.role == "none":
        raise api_error(401, "pair_required", "Pairing is required. Scan the QR code or enter the pairing token.")
    return auth


def require_client_device(runtime: Runtime, request: Request) -> Device:
    auth = resolve_auth(runtime, request)
    if auth.role == "none":
        raise api_error(401, "pair_required", "Pairing is required. Scan the QR code or enter the pairing token.")
    if auth.role == "host":
        raise api_error(403, "client_only", "This action is only available to connected devices.")
    device = auth.device
    if device is None or device.role != "client":
        raise api_error(401, "device_unknown", "This device needs to request access again.")
    if device.status == "pending":
        raise api_error(403, "approval_pending", "Waiting for the host to approve this device.")
    if device.status == "rejected":
        raise api_error(403, "approval_rejected", "The host declined this device.")
    if device.status != "approved":
        raise api_error(403, "not_approved", "This device is not approved.")
    runtime.store.touch_device(device.id)
    return device


def require_participant(runtime: Runtime, request: Request) -> tuple[str, str]:
    auth = resolve_auth(runtime, request)
    if auth.role == "host":
        return HOST_ID, runtime.store.host_device.name
    if auth.role == "none":
        raise api_error(401, "pair_required", "Pairing is required.")
    device = auth.device
    if device is None or device.role != "client":
        raise api_error(401, "device_unknown", "This device needs to request access again.")
    if device.status == "pending":
        raise api_error(403, "approval_pending", "Waiting for the host to approve this device.")
    if device.status == "rejected":
        raise api_error(403, "approval_rejected", "The host declined this device.")
    if device.status != "approved":
        raise api_error(403, "approval_pending", "This device is not approved yet.")
    runtime.store.touch_device(device.id)
    return device.id, device.name


def make_qr_svg(data: str) -> bytes:
    import qrcode
    import qrcode.image.svg

    qr = qrcode.QRCode(
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=10,
        border=2,
        image_factory=qrcode.image.svg.SvgPathImage,
    )
    qr.add_data(data)
    qr.make(fit=True)
    img = qr.make_image()
    raw = img.to_string()
    return raw if isinstance(raw, bytes) else raw.encode("utf-8")


def content_disposition(filename: str) -> str:
    ascii_name = filename.encode("ascii", "ignore").decode("ascii")
    ascii_name = "".join(ch if ch not in '"\\\r\n' else "_" for ch in ascii_name) or "download"
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}"


def verify_private_client(ip: str, testing: bool) -> bool:
    if testing and ip == "testclient":
        return True
    return network.is_lan_ip(ip)


def _search_path(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def create_app(config: Config, runtime: Runtime | None = None) -> FastAPI:
    logger = __import__("logging").getLogger("localdrop")
    if runtime is None:
        runtime = Runtime(config, logger)
    store = runtime.store

    monitor_task: asyncio.Task | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal monitor_task
        runtime.loop = asyncio.get_running_loop()
        await asyncio.to_thread(store.refresh_network)
        store.log_event(
            "info",
            f"Server started on port {config.port} (v{config.version}) - data folder: {store.data_dir}",
            "server",
        )
        monitor_task = asyncio.create_task(_monitor_loop())
        try:
            yield
        finally:
            if monitor_task is not None:
                monitor_task.cancel()
                try:
                    await monitor_task
                except (asyncio.CancelledError, Exception):
                    pass
            store.log_event("info", "Cleaning temporary files on shutdown", "server")
            await asyncio.to_thread(store.cleanup_all_temp)

    async def _monitor_loop() -> None:
        tick = 0
        while True:
            await asyncio.sleep(1.0)
            try:
                # Presence-based auto shutdown when the host browser page is closed.
                if (
                    config.enable_shutdown
                    and config.presence_shutdown
                    and runtime.host_presence_seen
                    and runtime.host_presence_count <= 0
                    and runtime.last_presence_drop is not None
                    and (time.monotonic() - runtime.last_presence_drop) >= 5.0
                    and not runtime.shutdown_requested
                ):
                    runtime.schedule_shutdown(delay=0.1, reason="host browser page was closed")
                    continue
                tick += 1
                if tick % 5 == 0:
                    await asyncio.to_thread(store.refresh_network)
                if tick % 10 == 0:
                    await asyncio.to_thread(store.janitor)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                store.log.warning("Monitor loop error: %s", exc)

    app = FastAPI(title="LocalDrop", version=config.version, docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.runtime = runtime

    @app.middleware("http")
    async def security_and_local_only(request: Request, call_next):
        if config.restrict_local_only and not verify_private_client(client_ip(request), config.testing):
            return JSONResponse(
                {"detail": {"code": "local_only", "message": "LocalDrop only accepts connections from the local network."}},
                status_code=403,
            )
        try:
            response = await call_next(request)
        except Exception as exc:  # pragma: no cover - last resort logging
            store.log.exception("Unhandled request error on %s: %s", request.url.path, exc)
            raise
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; worker-src 'self'; "
            "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
        )
        path = request.url.path
        if path.startswith("/api") or path == "/" or path.startswith("/static"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    # ------------------------------------------------------------------ pages
    @app.get("/", include_in_schema=False)
    async def index(request: Request):
        # Host launch URL: only accepted from this computer, swaps the secret for a cookie.
        host_param = request.query_params.get("host")
        if host_param is not None:
            if is_local_request(runtime, client_ip(request)) and _safe_compare(host_param, config.host_secret):
                resp = RedirectResponse(url="/", status_code=303)
                resp.set_cookie("ld_host", config.host_secret, httponly=True, samesite="lax", path="/")
                return resp
            return HTMLResponse(
                "<!doctype html><html><head><meta charset=\"utf-8\"><title>LocalDrop</title></head>"
                "<body><h2>LocalDrop host link is invalid</h2>"
                "<p>Launch LocalDrop.exe again from the Windows PC to open the host page.</p>"
                "</body></html>",
                status_code=403,
            )
        token_param = request.query_params.get("token") or request.query_params.get("t")
        if token_param is not None:
            if _safe_compare(token_param, config.token):
                resp = RedirectResponse(url="/", status_code=303)
                resp.set_cookie("ld_token", config.token, httponly=True, samesite="lax", path="/")
                return resp
            return RedirectResponse(url="/?pair=invalid", status_code=303)
        index_path = Path(config.static_dir) / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h2>LocalDrop frontend assets are missing.</h2>", status_code=500)
        return FileResponse(index_path, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})

    static_dir = Path(config.static_dir)
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # ------------------------------------------------------------------ host info
    def host_server_info(temp_status: dict | None = None) -> dict:
        net = store.network_snapshot()
        interfaces = net["interfaces"]
        pair_ips = [
            i["ip"] for i in interfaces
            if not i["is_virtual"] and not i["is_link_local"] and i["is_private"]
        ]
        primary = net["primary_ip"]
        if primary and primary not in pair_ips:
            pair_ips.insert(0, primary)
        primary_url = f"http://{primary}:{config.port}" if primary else None
        warning = None
        if not interfaces:
            warning = "No active network interface detected. Connect to Wi-Fi, Ethernet or a phone hotspot."
        elif not pair_ips:
            warning = "No private LAN address was found. Devices on the same network may not be able to connect."
        try:
            free_bytes = shutil.disk_usage(store.data_dir).free
        except OSError:
            free_bytes = 0
        return {
            "status": "running",
            "version": config.version,
            "started_at": runtime.started_at,
            "uptime": round(time.time() - runtime.started_at, 1),
            "port": config.port,
            "token": config.token,
            "primary_ip": primary,
            "pair_ips": pair_ips,
            "url": primary_url,
            "addresses": interfaces,
            "network_warning": warning,
            "network_changed_at": net["changed_at"],
            "data_dir": str(store.data_dir),
            "temp_dir": str(store.temp_dir),
            "received_dir": str(store.received_dir),
            "log_path": str(config.log_path) if config.log_path else None,
            "free_bytes": free_bytes,
            "temp": temp_status if temp_status is not None else store.cleanup_status(),
            "host_name": store.hostname,
            "peer_count": runtime.host_presence_count,
        }

    def client_server_info() -> dict:
        return {
            "version": config.version,
            "host_name": store.hostname,
            "host_label": store.host_device.name,
        }

    # ------------------------------------------------------------------ pairing / session
    @app.post("/api/pair")
    async def pair(request: Request):
        try:
            data = await request.json()
        except Exception:
            raise api_error(400, "bad_request", "Invalid request.")
        token = data.get("token") if isinstance(data, dict) else None
        if not isinstance(token, str) or not _safe_compare(token.strip(), config.token):
            await asyncio.sleep(0.25)
            raise api_error(401, "invalid_token", "Invalid or expired pairing token. Check the code shown on the Windows PC.")
        resp = JSONResponse({"ok": True})
        resp.set_cookie("ld_token", config.token, httponly=True, samesite="lax", path="/")
        return resp

    @app.post("/api/client/hello")
    async def client_hello(request: Request):
        require_token(runtime, request)
        try:
            data = await request.json()
        except Exception:
            data = {}
        if not isinstance(data, dict):
            data = {}
        device_id = request.headers.get("x-device-id") or data.get("device_id")
        name = data.get("name")
        retry = bool(data.get("retry"))
        ip = client_ip(request)
        ua = request.headers.get("user-agent", "")
        try:
            device = store.register_device(device_id, name, ip, ua, retry=retry)
        except TransferError as exc:
            raise api_error(429, "too_many_pending", str(exc))
        resp = JSONResponse({
            "device_id": device.id,
            "status": device.status,
            "device": store.device_view(device),
            "host_name": store.hostname,
            "host_label": store.host_device.name,
            "version": config.version,
        })
        resp.set_cookie("ld_device", device.id, httponly=True, samesite="lax", path="/")
        return resp

    @app.get("/api/session")
    async def session(request: Request):
        auth = resolve_auth(runtime, request)
        if auth.role == "host":
            return {
                "role": "host",
                "version": config.version,
                "host_name": store.hostname,
                "host_label": store.host_device.name,
            }
        if auth.role == "client_token":
            device = auth.device
            if device is None:
                # Valid pairing token (e.g. from a QR link) but this browser has not registered yet.
                return {
                    "role": "client",
                    "device_status": "unregistered",
                    "device_id": None,
                    "device": None,
                    "version": config.version,
                    "host_name": store.hostname,
                    "host_label": store.host_device.name,
                }
            status = device.status
            return {
                "role": "client",
                "device_status": status,
                "device_id": device.id,
                "device": store.device_view(device),
                "version": config.version,
                "host_name": store.hostname,
                "host_label": store.host_device.name,
            }
        return {"role": "none", "code": "pair_required", "message": "Pairing is required."}

    @app.get("/api/state")
    async def get_state(request: Request):
        auth = resolve_auth(runtime, request)
        if auth.role == "host":
            state = store.host_state(runtime)
            state["server"] = host_server_info(state.get("temp"))
            return state
        if auth.role == "client_token":
            device = auth.device
            if device is None:
                raise api_error(401, "device_unknown", "This device needs to request access again.")
            if device.status != "approved":
                return {
                    "role": "client",
                    "device_status": device.status,
                    "device_id": device.id,
                    "device": store.device_view(device),
                    "host_name": store.hostname,
                    "host_label": store.host_device.name,
                    "version": config.version,
                    "texts_version": store.texts_version,
                    "queue": [],
                    "offers": [],
                    "devices": [],
                    "server": client_server_info(),
                }
            store.touch_device(device.id)
            state = store.client_state(runtime, device)
            state["server"] = client_server_info()
            return state
        raise api_error(401, "pair_required", "Pairing is required. Scan the QR code or enter the pairing token.")

    # ------------------------------------------------------------------ host: devices / QR
    @app.get("/api/host/qr.svg")
    async def host_qr(request: Request, ip: str | None = None):
        require_host(runtime, request)
        net = store.network_snapshot()
        valid_ips = {
            i["ip"] for i in net["interfaces"]
            if not i["is_virtual"] and not i["is_link_local"] and i["is_private"]
        }
        chosen = ip or net["primary_ip"]
        if not chosen or (chosen not in valid_ips and chosen != "127.0.0.1"):
            raise api_error(400, "invalid_ip", "That address is not an active local network address.")
        url = f"http://{chosen}:{config.port}/?token={config.token}"
        try:
            svg = make_qr_svg(url)
        except Exception as exc:
            store.log_event("error", f"QR generation failed: {exc}", "qr")
            raise api_error(500, "qr_failed", "Could not generate the QR code.")
        return Response(content=svg, media_type="image/svg+xml", headers={"Cache-Control": "no-store"})

    @app.post("/api/host/devices/{device_id}/approve")
    async def host_approve_device(device_id: str, request: Request):
        require_host(runtime, request)
        try:
            store.approve_device(device_id)
        except TransferError as exc:
            raise api_error(400, "device_error", str(exc))
        return {"ok": True}

    @app.post("/api/host/devices/{device_id}/reject")
    async def host_reject_device(device_id: str, request: Request):
        require_host(runtime, request)
        try:
            store.reject_device(device_id)
        except TransferError as exc:
            raise api_error(400, "device_error", str(exc))
        return {"ok": True}

    @app.delete("/api/host/devices/{device_id}")
    async def host_remove_device(device_id: str, request: Request):
        require_host(runtime, request)
        try:
            store.remove_device(device_id)
        except TransferError as exc:
            raise api_error(400, "device_error", str(exc))
        return {"ok": True}

    # ------------------------------------------------------------------ host: incoming (client -> host)
    @app.post("/api/host/incoming/{job_id}/accept")
    async def host_accept_incoming(job_id: str, request: Request):
        require_host(runtime, request)
        try:
            store.accept_incoming(job_id)
        except TransferError as exc:
            raise api_error(409, "transfer_error", str(exc))
        return {"ok": True}

    @app.post("/api/host/incoming/{job_id}/decline")
    async def host_decline_incoming(job_id: str, request: Request):
        require_host(runtime, request)
        try:
            store.decline_incoming(job_id)
        except TransferError as exc:
            raise api_error(409, "transfer_error", str(exc))
        return {"ok": True}

    @app.post("/api/host/incoming/{job_id}/cancel")
    async def host_cancel_incoming(job_id: str, request: Request):
        require_host(runtime, request)
        try:
            store.cancel_incoming(job_id, "Cancelled by the host.")
        except TransferError as exc:
            raise api_error(409, "transfer_error", str(exc))
        return {"ok": True}

    @app.post("/api/host/incoming/{job_id}/open-folder")
    async def host_open_folder(job_id: str, request: Request):
        require_host(runtime, request)
        with store.lock:
            job = store.incoming.get(job_id)
            if job is None or job.status != "completed":
                raise api_error(404, "not_found", "Completed transfer not found.")
            target = job.final_dir or (os.path.dirname(job.final_paths[0]) if job.final_paths else None)
        if not target or not os.path.isdir(target) or not _search_path(Path(target), store.received_dir):
            raise api_error(400, "not_found", "The received folder could not be located.")
        try:
            if os.name == "nt":
                os.startfile(target)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", target])
            else:
                subprocess.Popen(["xdg-open", target])
        except Exception as exc:
            store.log_event("warning", f"Could not open received folder: {exc}", "host")
            raise api_error(500, "open_failed", f"Could not open the folder: {exc}")
        return {"ok": True}

    @app.get("/api/host/incoming/{job_id}/files/{idx}")
    async def host_download_received(job_id: str, idx: int, request: Request):
        require_host(runtime, request)
        with store.lock:
            job = store.incoming.get(job_id)
            if job is None or job.status != "completed" or idx < 0 or idx >= len(job.final_paths):
                raise api_error(404, "not_found", "Received file not found.")
            path = Path(job.final_paths[idx])
        if not path.is_file() or not _search_path(path, store.received_dir):
            raise api_error(404, "not_found", "Received file not found.")
        return FileResponse(path, filename=path.name)

    # ------------------------------------------------------------------ host: outgoing (host -> clients)
    @app.post("/api/host/outgoing")
    async def host_create_outgoing(request: Request):
        require_host(runtime, request)
        try:
            data = await request.json()
        except Exception:
            raise api_error(400, "bad_request", "Invalid request.")
        if not isinstance(data, dict):
            raise api_error(400, "bad_request", "Invalid request.")
        try:
            job = store.create_outgoing(
                data.get("recipient_ids"),
                data.get("files"),
                bool(data.get("packaged")),
                data.get("archive_name"),
            )
        except TransferError as exc:
            raise api_error(400, "transfer_error", str(exc))
        with store.lock:
            return {
                "job_id": job.id,
                "packaged": job.packaged,
                "archive_name": job.archive_name,
                "files": [{"id": f.id, "name": f.name, "size": f.size} for f in job.files],
            }

    @app.post("/api/host/outgoing/{job_id}/files/{file_id}")
    async def host_upload_file(job_id: str, file_id: str, request: Request):
        require_host(runtime, request)
        return await _handle_upload(request, job_id, file_id, outgoing=True)

    @app.post("/api/host/outgoing/{job_id}/files/{file_id}/complete")
    async def host_upload_complete(job_id: str, file_id: str, request: Request):
        require_host(runtime, request)
        return await _handle_upload_complete(request, job_id, file_id, outgoing=True)

    @app.post("/api/host/outgoing/{job_id}/cancel")
    async def host_cancel_outgoing(job_id: str, request: Request):
        require_host(runtime, request)
        try:
            store.cancel_outgoing(job_id)
        except TransferError as exc:
            raise api_error(409, "transfer_error", str(exc))
        return {"ok": True}

    # ------------------------------------------------------------------ host: diagnostics / shutdown
    @app.get("/api/host/log")
    async def host_log(request: Request):
        require_host(runtime, request)
        if not config.log_path:
            return {"log": ""}
        try:
            with open(config.log_path, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.readlines()[-250:]
            return {"log": "".join(lines)}
        except OSError:
            return {"log": ""}

    @app.post("/api/host/firewall")
    async def host_firewall(request: Request):
        require_host(runtime, request)
        try:
            data = await request.json()
        except Exception:
            data = {}
        if not isinstance(data, dict) or data.get("confirm") is not True:
            raise api_error(400, "confirmation_required", "Firewall rule creation requires confirmation.")
        if os.name != "nt":
            raise api_error(400, "unsupported", "Firewall rules are only supported on Windows.")
        program = os.path.abspath(sys.executable)
        rule_name = f"LocalDrop ({config.port})"
        args = [
            "advfirewall", "firewall", "add", "rule",
            f"name={rule_name}", "dir=in", "action=allow", f"program={program}",
            "protocol=TCP", f"localport={config.port}", "profile=private",
            "remoteip=localsubnet", "enable=yes",
        ]
        try:
            proc = subprocess.run(
                ["netsh", *args],
                capture_output=True, text=True, timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            raise api_error(500, "firewall_failed", f"Could not run netsh: {exc}")
        if proc.returncode == 0:
            store.log_event("info", f"Created private-network firewall rule '{rule_name}' for {program}", "firewall")
            return {
                "ok": True,
                "elevated": False,
                "message": f"Firewall rule '{rule_name}' created for private networks (port {config.port}).",
            }
        # Not elevated: ask Windows for permission through a normal UAC prompt.
        try:
            import ctypes

            params = subprocess.list2cmdline(args)
            rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", "netsh", params, None, 1)
            if rc > 32:
                store.log_event("info", f"Requested UAC elevation to create firewall rule '{rule_name}'", "firewall")
                return {
                    "ok": True,
                    "elevated": True,
                    "message": "Approve the Windows permission prompt to add the private-network firewall rule. If you cancel it, no firewall changes are made.",
                }
        except Exception:
            pass
        raise api_error(
            500,
            "firewall_failed",
            "Windows did not allow creating the firewall rule. Run LocalDrop as administrator once, or allow it in Windows Security > Firewall.",
        )

    @app.get("/api/host/presence")
    async def host_presence(request: Request):
        require_host(runtime, request)
        import json as _json  # noqa: F401 (kept local; SSE uses comments only)

        async def gen():
            runtime.host_presence_count += 1
            runtime.host_presence_seen = True
            runtime.last_presence_drop = None
            store.touch_host()
            try:
                while not runtime.shutdown_requested:
                    yield ": connected\n\n"
                    for _ in range(8):
                        await asyncio.sleep(0.25)
                        if runtime.shutdown_requested:
                            return
                        if await request.is_disconnected():
                            return
                    store.touch_host()
            except asyncio.CancelledError:
                raise
            finally:
                runtime.host_presence_count = max(0, runtime.host_presence_count - 1)
                if runtime.host_presence_count <= 0:
                    runtime.last_presence_drop = time.monotonic()

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/host/shutdown")
    async def host_shutdown(request: Request):
        require_host(runtime, request)
        runtime.schedule_shutdown(delay=0.35, reason="stop requested from the host page")
        return {"ok": True}

    # ------------------------------------------------------------------ client: outgoing transfer (client -> host)
    @app.post("/api/client/transfers")
    async def client_create_transfer(request: Request):
        device = require_client_device(runtime, request)
        try:
            data = await request.json()
        except Exception:
            raise api_error(400, "bad_request", "Invalid request.")
        if not isinstance(data, dict):
            raise api_error(400, "bad_request", "Invalid request.")
        try:
            job = store.create_incoming(
                device, data.get("files"), bool(data.get("packaged")), data.get("archive_name")
            )
        except TransferError as exc:
            raise api_error(400, "transfer_error", str(exc))
        with store.lock:
            return {
                "job_id": job.id,
                "packaged": job.packaged,
                "archive_name": job.archive_name,
                "files": [{"id": f.id, "name": f.name, "size": f.size} for f in job.files],
            }

    @app.post("/api/client/transfers/{job_id}/files/{file_id}")
    async def client_upload_file(job_id: str, file_id: str, request: Request):
        device = require_client_device(runtime, request)
        return await _handle_upload(request, job_id, file_id, outgoing=False, device_id=device.id)

    @app.post("/api/client/transfers/{job_id}/files/{file_id}/complete")
    async def client_upload_complete(job_id: str, file_id: str, request: Request):
        device = require_client_device(runtime, request)
        return await _handle_upload_complete(request, job_id, file_id, outgoing=False, device_id=device.id)

    @app.post("/api/client/transfers/{job_id}/cancel")
    async def client_cancel_transfer(job_id: str, request: Request):
        device = require_client_device(runtime, request)
        try:
            store.cancel_incoming_for_sender(job_id, device.id)
        except TransferError as exc:
            raise api_error(409, "transfer_error", str(exc))
        return {"ok": True}

    @app.post("/api/client/transfers/{rt_id}/accept")
    async def client_accept_offer(rt_id: str, request: Request):
        device = require_client_device(runtime, request)
        try:
            store.accept_rt(rt_id, device.id)
        except TransferError as exc:
            raise api_error(409, "transfer_error", str(exc))
        return {"ok": True}

    @app.post("/api/client/transfers/{rt_id}/decline")
    async def client_decline_offer(rt_id: str, request: Request):
        device = require_client_device(runtime, request)
        try:
            store.decline_rt(rt_id, device.id)
        except TransferError as exc:
            raise api_error(409, "transfer_error", str(exc))
        return {"ok": True}

    @app.post("/api/client/transfers/{rt_id}/retry")
    async def client_retry_offer(rt_id: str, request: Request):
        device = require_client_device(runtime, request)
        try:
            store.retry_rt(rt_id, device.id)
        except TransferError as exc:
            raise api_error(409, "transfer_error", str(exc))
        return {"ok": True}

    # ------------------------------------------------------------------ text sharing
    @app.get("/api/texts")
    async def get_texts(request: Request):
        require_participant(runtime, request)
        return store.texts_snapshot()

    @app.post("/api/text")
    async def post_text(request: Request):
        sender_id, sender_name = require_participant(runtime, request)
        try:
            data = await request.json()
        except Exception:
            raise api_error(400, "bad_request", "Invalid request.")
        text = data.get("text") if isinstance(data, dict) else None
        try:
            message = store.add_text(sender_id, sender_name, text)
        except TransferError as exc:
            raise api_error(400, "text_error", str(exc))
        return {"ok": True, "message": message}

    # ------------------------------------------------------------------ downloads (host -> client)
    @app.get("/api/download/{rt_id}/{file_id}")
    async def download(rt_id: str, file_id: str, request: Request):
        auth = resolve_auth(runtime, request)
        if auth.role == "host":
            device_id: str | None = None
        elif auth.role == "client_token":
            if auth.device is None or auth.device.role != "client":
                raise api_error(401, "device_unknown", "This device needs to request access again.")
            if auth.device.status == "pending":
                raise api_error(403, "approval_pending", "Waiting for the host to approve this device.")
            if auth.device.status != "approved":
                raise api_error(403, "approval_rejected", "The host declined this device.")
            store.touch_device(auth.device.id)
            device_id = auth.device.id
        else:
            raise api_error(401, "pair_required", "Pairing is required.")
        try:
            _job, _rt, file = store.begin_download(rt_id, file_id, device_id)
        except TransferError as exc:
            raise api_error(409, "download_unavailable", str(exc))

        expected_sha = (file.sha256 or "").lower()
        headers = {
            "Content-Length": str(file.size),
            "Content-Disposition": content_disposition(file.name),
            "X-File-Sha256": expected_sha,
            "X-File-Size": str(file.size),
            "Cache-Control": "no-store",
            "Accept-Ranges": "none",
        }

        async def gen():
            hasher = hashlib.sha256()
            sent = 0
            completed = False
            try:
                with open(file.temp_path, "rb") as fh:
                    while True:
                        chunk = await asyncio.to_thread(fh.read, CHUNK_SIZE)
                        if not chunk:
                            break
                        next_sent = sent + len(chunk)
                        if next_sent > file.size:
                            raise TransferError("Staged file is larger than its recorded size.")
                        if not store.download_progress(rt_id, file_id, next_sent):
                            raise TransferError("Download was cancelled.")
                        hasher.update(chunk)
                        sent = next_sent
                        yield chunk
                if sent != file.size:
                    raise TransferError("Staged file ended early.")
                store.finish_download(rt_id, file_id, sent, hasher.hexdigest())
                completed = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                store.log_event("warning", f"Download interrupted for {file.name}: {exc}", "transfer")
            finally:
                if not completed:
                    store.abort_download(rt_id, file_id)

        return StreamingResponse(gen(), media_type="application/octet-stream", headers=headers)

    # ------------------------------------------------------------------ upload helpers
    async def _handle_upload(request: Request, job_id: str, file_id: str, outgoing: bool, device_id: str | None = None) -> dict:
        if outgoing:
            progress = store.outgoing_upload_progress
            finish = store.finish_outgoing_upload
            abort = store.abort_outgoing_upload
            fail = store.fail_outgoing_job
            what = "outgoing"
        else:
            progress = store.incoming_upload_progress
            finish = store.finish_incoming_upload
            abort = store.abort_incoming_upload
            fail = store.fail_incoming_job
            what = "incoming"

        try:
            if outgoing:
                _job, file = store.begin_outgoing_upload(job_id, file_id)
            else:
                _job, file = store.begin_incoming_upload(job_id, file_id, device_id or "")
        except TransferError as exc:
            raise api_error(409, "upload_unavailable", str(exc))

        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError:
                abort(job_id, file_id)
                raise api_error(400, "bad_request", "Invalid Content-Length.")
            if declared_length != file.size:
                abort(job_id, file_id)
                raise api_error(400, "size_mismatch", "Upload size does not match the declared file size.")

        fh = None
        received = 0
        hasher = hashlib.sha256()
        try:
            fh = open(file.temp_path, "wb")
            async for chunk in request.stream():
                if not chunk:
                    continue
                received += len(chunk)
                if received > file.size:
                    raise TransferError("Uploaded data exceeds the declared file size.")
                hasher.update(chunk)
                fh.write(chunk)
                if not progress(job_id, file_id, received):
                    raise TransferError("Transfer was cancelled or is no longer active.")
            fh.close()
            fh = None
            if received != file.size:
                raise TransferError("Upload ended early: received size does not match the file size.")
            digest = hasher.hexdigest()
            finish(job_id, file_id, digest, received)
            return {"ok": True, "received": received, "sha256": digest}
        except TransferError as exc:
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
            abort(job_id, file_id)
            store.log_event("warning", f"{what} upload of {file.name} failed: {exc}", "transfer")
            raise api_error(400, "upload_failed", str(exc))
        except Exception as exc:
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
            abort(job_id, file_id)
            message = f"Upload failed: {exc.__class__.__name__}: {exc}"
            if isinstance(exc, OSError):
                # Disk write problems (e.g. disk full) are fatal for the transfer.
                fail(job_id, f"Could not store incoming data: {exc}")
            store.log_event("warning", f"{what} upload of {file.name} interrupted: {exc.__class__.__name__}", "transfer")
            raise api_error(400, "upload_failed", message)

    async def _handle_upload_complete(request: Request, job_id: str, file_id: str, outgoing: bool, device_id: str | None = None) -> dict:
        try:
            data = await request.json()
        except Exception:
            raise api_error(400, "bad_request", "Invalid request.")
        if not isinstance(data, dict):
            raise api_error(400, "bad_request", "Invalid request.")
        sha = data.get("sha256")
        size = data.get("size")
        try:
            if outgoing:
                _job, needs_finalize = store.complete_outgoing_file(job_id, file_id, sha, size)
            else:
                _job, needs_finalize = store.complete_incoming_file(job_id, file_id, device_id or "", sha, size)
        except TransferError as exc:
            raise api_error(409, "verification_failed", str(exc))
        if needs_finalize:
            try:
                if outgoing:
                    await asyncio.to_thread(store.finalize_outgoing, job_id)
                else:
                    await asyncio.to_thread(store.finalize_incoming, job_id)
            except Exception as exc:  # finalize methods handle their own errors, this is defensive
                store.log_event("error", f"Finalizing transfer failed: {exc}", "transfer")
        return {"ok": True, "finalized": bool(needs_finalize)}

    return app

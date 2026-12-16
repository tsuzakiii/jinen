from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
from urllib import request as url_request


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = (json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    with tmp.open("wb") as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import psutil  # type: ignore[import-untyped]

        if not psutil.pid_exists(pid):
            return False
        proc = psutil.Process(pid)
        return proc.status() != psutil.STATUS_ZOMBIE
    except Exception:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def query_gpu_util_mean(*, skip: bool = False) -> float | None:
    if skip:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        vals = [float(line.strip()) for line in out.splitlines() if line.strip()]
        return round(sum(vals) / len(vals), 2) if vals else None
    except Exception:
        return None


def resolve_latest_metrics_path(metrics_spec: str) -> tuple[Path | None, bool]:
    """
    Resolves single or comma-separated `--metrics-path` values to the most recently modified
    existing `metrics.jsonl`. Returns `(selected_path, is_final_stage)`.
    """
    paths = [Path(part.strip()) for part in metrics_spec.split(",") if part.strip()]
    if not paths:
        return None, True
    existing: list[tuple[float, int, Path]] = []
    for idx, p in enumerate(paths):
        if p.exists():
            try:
                st = p.stat()
                if st.st_size > 0:
                    existing.append((float(st.st_mtime), idx, p))
            except OSError:
                continue
    if not existing:
        for idx, p in enumerate(paths):
            if p.exists():
                try:
                    existing.append((float(p.stat().st_mtime), idx, p))
                except OSError:
                    continue
    if not existing:
        return paths[0], len(paths) == 1
    existing.sort(key=lambda item: (item[0], item[1]))
    chosen = existing[-1][2]
    is_final = (len(paths) == 1) or (chosen == paths[-1])
    return chosen, is_final


def parse_latest_metrics(metrics_path: Path | None) -> tuple[dict[str, Any], bool]:
    """
    Safely parses `metrics.jsonl` (ignoring half-written trailing lines) and returns
    `(latest_telemetry, clean_completed_flag)`.
    """
    latest: dict[str, Any] = {
        "step": 0,
        "tokens_done": 0,
        "tok_per_sec": 0.0,
        "train_loss": None,
        "val_loss": None,
        "grad_norm": None,
        "loss_nonfinite": False,
    }
    completed = False
    if metrics_path is None or not metrics_path.exists():
        return latest, completed

    try:
        raw_lines = metrics_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return latest, completed

    for line in raw_lines:
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        ev = rec.get("event")
        if ev == "completed":
            completed = True
            continue
        if ev == "nonfinite_grad_abort" or rec.get("loss_nonfinite") is True:
            latest["loss_nonfinite"] = True
        if "step" in rec and rec["step"] is not None:
            latest["step"] = int(rec["step"])
        if "tokens" in rec and rec["tokens"] is not None:
            latest["tokens_done"] = int(rec["tokens"])
        tps = rec.get("window_tokens_per_sec") or rec.get("step_tokens_per_sec")
        if tps is not None:
            fv = float(tps)
            if math.isfinite(fv):
                latest["tok_per_sec"] = round(fv, 1)
        loss_raw = rec.get("loss") if "loss" in rec else rec.get("train_loss")
        if loss_raw is not None:
            fv = float(loss_raw)
            if math.isfinite(fv):
                latest["train_loss"] = round(fv, 5)
                if ev != "nonfinite_grad_abort" and not rec.get("loss_nonfinite"):
                    latest["loss_nonfinite"] = False
            else:
                latest["train_loss"] = None
                latest["loss_nonfinite"] = True
        vloss = rec.get("val_holdout_loss")
        if vloss is not None:
            fv = float(vloss)
            if math.isfinite(fv):
                latest["val_loss"] = round(fv, 5)
            else:
                latest["val_loss"] = None
                latest["loss_nonfinite"] = True
        gn = rec.get("grad_norm")
        if gn is not None:
            fv = float(gn)
            latest["grad_norm"] = round(fv, 5) if math.isfinite(fv) else None
    return latest, completed


def has_saved_checkpoint(ckpt_dir: Path | None, min_bytes: int = 1024) -> bool:
    if ckpt_dir is None or not ckpt_dir.exists():
        return False
    for pat in ("ckpt_*.pt", "ckpt-*.pt", "model-*.pt", "*.safetensors"):
        for p in ckpt_dir.rglob(pat):
            try:
                if p.is_file() and p.stat().st_size >= min_bytes:
                    return True
            except OSError:
                continue
    return False


def build_runpod_graphql_mutation(action: str, pod_id: str) -> str:
    if action == "stop":
        return f'mutation {{ podStop(input: {{ podId: "{pod_id}" }}) {{ id desiredStatus }} }}'
    if action == "terminate":
        return f'mutation {{ podTerminate(input: {{ podId: "{pod_id}" }}) }}'
    raise ValueError(f"Unsupported RunPod action: {action}")


def execute_runpod_action(
    *,
    action: str,
    pod_id: str,
    api_key: str,
    api_url: str = "https://api.runpod.io/graphql",
    dry_run: bool = False,
    retries: int = 5,
) -> dict[str, Any]:
    if not pod_id:
        return {"ok": False, "dry_run": dry_run, "action": action, "error": "missing_pod_id"}
    query = build_runpod_graphql_mutation(action, pod_id)
    payload = {"query": query}
    if dry_run:
        return {"ok": True, "dry_run": True, "action": action, "pod_id": pod_id, "query": query}
    if not api_key:
        return {"ok": False, "dry_run": False, "action": action, "error": "missing_api_key"}

    url = f"{api_url}?api_key={api_key}"
    body = json.dumps(payload).encode("utf-8")
    last_err = ""
    for attempt in range(retries):
        try:
            req = url_request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "diffloop-runpod/1.0",
                },
                method="POST",
            )
            with url_request.urlopen(req, timeout=20.0) as resp:
                resp_obj = json.loads(resp.read().decode("utf-8"))
            if "errors" in resp_obj and resp_obj["errors"]:
                last_err = str(resp_obj["errors"])
            else:
                return {"ok": True, "dry_run": False, "action": action, "pod_id": pod_id, "response": resp_obj}
        except Exception as err:
            last_err = str(err)
        time.sleep(min(16.0, 1.5 ** attempt))
    return {"ok": False, "dry_run": False, "action": action, "pod_id": pod_id, "error": last_err}


def verify_runpod_auth(
    *,
    pod_id: str,
    api_key: str,
    api_url: str = "https://api.runpod.io/graphql",
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    if not api_key:
        return {"ok": False, "error": "missing_api_key", "pod_found": False}
    query = "query { myself { id pods { id desiredStatus } } }"
    url = f"{api_url}?api_key={api_key}"
    body = json.dumps({"query": query}).encode("utf-8")
    try:
        req = url_request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "diffloop-runpod/1.0",
            },
            method="POST",
        )
        with url_request.urlopen(req, timeout=timeout_sec) as resp:
            resp_obj = json.loads(resp.read().decode("utf-8"))
        if "errors" in resp_obj and resp_obj["errors"]:
            return {"ok": False, "error": str(resp_obj["errors"]), "pod_found": False}
        myself = ((resp_obj.get("data") or {}).get("myself")) or {}
        pods = myself.get("pods") or []
        matched = [p for p in pods if p.get("id") == pod_id] if pod_id else []
        return {
            "ok": bool(myself.get("id")),
            "user_id": myself.get("id"),
            "pod_found": bool(matched) if pod_id else True,
            "desired_status": matched[0].get("desiredStatus") if matched else None,
        }
    except Exception as err:
        return {"ok": False, "error": str(err), "pod_found": False}


def resolve_shutdown_action(mode: str, ckpt_present: bool, has_ckpt_action: str) -> str:
    if mode in {"stop", "terminate"}:
        return mode
    # Auto mode: always terminate empty failed pods; after upload/checkpoint follow `has_ckpt_action`
    return has_ckpt_action if ckpt_present else "terminate"


class RunPodWatchdog:
    """
    In-Pod Financial Dead-Man's-Switch + Telemetry Heartbeat Exporter for RunPod 8xH100 training.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        eff_hours = float(args.max_wall_hours)
        if args.max_budget_usd > 0.0 and args.hourly_rate_usd > 0.0:
            eff_hours = min(eff_hours, float(args.max_budget_usd) / float(args.hourly_rate_usd))
        self.max_wall_hours = eff_hours
        self.start_ts = float(args.start_timestamp) if args.start_timestamp > 0.0 else time.time()
        self.pid_seen_alive = False
        self.abnormal_exit_since: float | None = None
        self.clean_exit_since: float | None = None
        self.triggered = False
        self.last_action_error: str | None = None
        self._upload_attempted = False
        self.auth_check: dict[str, Any] | None = None
        if bool(getattr(args, "verify_auth_on_start", False)) and not bool(getattr(args, "dry_run", False)):
            self.auth_check = verify_runpod_auth(
                pod_id=args.pod_id or os.environ.get("RUNPOD_POD_ID", ""),
                api_key=args.api_key or os.environ.get("RUNPOD_API_KEY", ""),
                api_url=args.api_url,
            )

    def _current_watched_pid(self) -> int:
        if self.args.train_pid_file:
            p = Path(self.args.train_pid_file)
            if p.exists():
                try:
                    return int(p.read_text(encoding="utf-8").strip())
                except Exception:
                    return 0
        return int(self.args.train_pid)

    def _read_exit_status(self) -> int | None:
        if not self.args.exit_status_file:
            return None
        p = Path(self.args.exit_status_file)
        if not p.exists():
            return None
        try:
            return int(p.read_text(encoding="utf-8").strip())
        except Exception:
            return None

    def step_once(self, *, now: float | None = None) -> dict[str, Any]:
        cur_ts = time.time() if now is None else float(now)
        elapsed_hr = max(0.0, (cur_ts - self.start_ts) / 3600.0)

        metrics_p, is_final_metrics = resolve_latest_metrics_path(self.args.metrics_path) if self.args.metrics_path else (None, True)
        ckpt_dir = Path(self.args.checkpoint_dir) if self.args.checkpoint_dir else None
        hb_path = Path(self.args.heartbeat_path)

        tele, file_completed = parse_latest_metrics(metrics_p)
        comp_json = bool(metrics_p is not None and (metrics_p.parent / "completed.json").exists())
        metrics_completed = bool((file_completed or comp_json) and is_final_metrics)
        ckpt_present = has_saved_checkpoint(ckpt_dir)
        exit_code = self._read_exit_status()
        clean_exit = bool(metrics_completed or (exit_code is not None and exit_code == 0))

        watched_pid = self._current_watched_pid()
        pid_alive = is_pid_alive(watched_pid) if watched_pid > 0 else False
        if pid_alive:
            self.pid_seen_alive = True
            self.abnormal_exit_since = None

        target_tok = float(self.args.target_total_tokens)
        tok_done = float(tele["tokens_done"])
        tok_s = float(tele["tok_per_sec"])
        if target_tok > 0.0 and tok_s > 0.0 and tok_done < target_tok:
            eta_hr: float | None = round((target_tok - tok_done) / (tok_s * 3600.0), 3)
        elif clean_exit:
            eta_hr = 0.0
        else:
            eta_hr = None

        gpu_util_mean = query_gpu_util_mean(skip=self.args.skip_nvidia_smi)
        trigger_reason: str | None = None
        action_result: dict[str, Any] | None = None
        status = "running"

        if elapsed_hr >= self.max_wall_hours:
            trigger_reason = f"wall_clock_cap_reached ({elapsed_hr:.3f}h >= {self.max_wall_hours:.3f}h)"
        elif bool(tele.get("loss_nonfinite", False)):
            trigger_reason = "nan_inf_loss_detected"
        elif clean_exit:
            if self.args.on_clean_exit in {"stop", "terminate"}:
                clean_grace_min = max(0.0, float(getattr(self.args, "clean_exit_grace_min", 20.0)))
                if clean_grace_min > 0.0:
                    if self.clean_exit_since is None:
                        self.clean_exit_since = cur_ts
                    cg_min = (cur_ts - self.clean_exit_since) / 60.0
                    status = "completed_grace"
                    if cg_min >= clean_grace_min:
                        trigger_reason = (
                            f"clean_training_completion_grace ({cg_min:.2f}m >= {clean_grace_min:.2f}m, "
                            f"{self.args.on_clean_exit})"
                        )
                else:
                    status = "completed"
                    trigger_reason = f"clean_training_completion ({self.args.on_clean_exit})"
            else:
                status = "completed"
        elif self.pid_seen_alive and not pid_alive:
            if self.abnormal_exit_since is None:
                self.abnormal_exit_since = cur_ts
            grace_min = (cur_ts - self.abnormal_exit_since) / 60.0
            status = "grace_countdown"
            if grace_min >= self.args.post_exit_grace_min:
                trigger_reason = (
                    f"abnormal_pid_exit_unrescued ({grace_min:.2f}m >= {self.args.post_exit_grace_min:.2f}m)"
                )

        if trigger_reason is not None and not self.triggered:
            if self.args.graceful_upload_cmd and not self.args.dry_run and not self._upload_attempted:
                self._upload_attempted = True
                try:
                    subprocess.run(self.args.graceful_upload_cmd, shell=True, check=False, timeout=900)
                except Exception:
                    pass
            chosen_action = (
                self.args.on_clean_exit
                if (clean_exit and self.args.on_clean_exit in {"stop", "terminate"})
                else resolve_shutdown_action(self.args.on_abort_action, ckpt_present, self.args.has_ckpt_action)
            )
            action_result = execute_runpod_action(
                action=chosen_action,
                pod_id=self.args.pod_id or os.environ.get("RUNPOD_POD_ID", ""),
                api_key=self.args.api_key or os.environ.get("RUNPOD_API_KEY", ""),
                api_url=self.args.api_url,
                dry_run=self.args.dry_run,
            )
            if action_result.get("ok") is True:
                self.triggered = True
                self.last_action_error = None
                status = "shutdown_triggered"
            else:
                self.last_action_error = str(action_result.get("error") or "unknown_error")
                status = "shutdown_retry_pending"

        heartbeat = {
            "timestamp_utc": datetime.fromtimestamp(cur_ts, tz=timezone.utc).isoformat(),
            "status": status,
            "step": tele["step"],
            "tokens_done": tele["tokens_done"],
            "tok_per_sec": tele["tok_per_sec"],
            "train_loss": tele["train_loss"],
            "val_loss": tele["val_loss"],
            "grad_norm": tele["grad_norm"],
            "loss_nonfinite": bool(tele.get("loss_nonfinite", False)),
            "gpu_util_mean": gpu_util_mean,
            "elapsed_hr": round(elapsed_hr, 4),
            "eta_hr": eta_hr,
            "max_wall_hours": round(self.max_wall_hours, 4),
            "estimated_cost_usd": round(elapsed_hr * float(self.args.hourly_rate_usd), 2),
            "watched_pid": watched_pid,
            "pid_alive": pid_alive,
            "checkpoint_present": ckpt_present,
            "trigger_reason": trigger_reason,
            "action_result": action_result,
            "last_action_error": self.last_action_error,
            "auth_check": self.auth_check,
        }
        _atomic_write_json(hb_path, heartbeat)
        return heartbeat

    def run_loop(self, max_iterations: int = 0) -> dict[str, Any]:
        it = 0
        last_hb: dict[str, Any] = {}
        while True:
            last_hb = self.step_once()
            it += 1
            if self.triggered or last_hb["status"] == "completed":
                break
            if max_iterations > 0 and it >= max_iterations:
                break
            time.sleep(max(0.1, float(self.args.poll_interval_sec)))
        return last_hb


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RunPod 8xH100 Dead-Man's-Switch Watchdog & Heartbeat Exporter")
    p.add_argument("--max-wall-hours", type=float, default=11.3, help="Hard wall-clock limit before RunPod termination (<$245 at $21.52/hr)")
    p.add_argument("--hourly-rate-usd", "--hourly-cost-usd", dest="hourly_rate_usd", type=float, default=21.52)
    p.add_argument("--max-budget-usd", type=float, default=245.0)
    p.add_argument("--post-exit-grace-min", type=float, default=25.0, help="Grace minutes after abnormal exit before pod termination")
    p.add_argument("--poll-interval-sec", type=float, default=60.0)
    p.add_argument("--train-pid", type=int, default=0)
    p.add_argument("--train-pid-file", default="")
    p.add_argument("--exit-status-file", default="")
    p.add_argument("--metrics-path", default="")
    p.add_argument("--checkpoint-dir", default="")
    p.add_argument("--heartbeat-path", default="/workspace/status_heartbeat.json")
    p.add_argument("--target-total-tokens", type=float, default=18_000_000_000.0)
    p.add_argument("--pod-id", default=os.environ.get("RUNPOD_POD_ID", ""))
    p.add_argument("--api-key", default=os.environ.get("RUNPOD_API_KEY", ""))
    p.add_argument("--api-url", default="https://api.runpod.io/graphql")
    p.add_argument("--on-abort-action", default="auto", choices=["auto", "stop", "terminate"])
    p.add_argument("--has-ckpt-action", default="terminate", choices=["stop", "terminate"], help="Action after grace upload when checkpoint exists")
    p.add_argument("--on-clean-exit", default="none", choices=["none", "stop", "terminate"])
    p.add_argument(
        "--clean-exit-grace-min",
        type=float,
        default=20.0,
        help="Minutes after clean completion before executing --on-clean-exit so remote SCP can finish",
    )
    p.add_argument("--graceful-upload-cmd", default="", help="Optional shell command to upload checkpoints prior to shutdown")
    p.add_argument("--start-timestamp", type=float, default=0.0)
    p.add_argument("--verify-auth-on-start", action="store_true")
    p.add_argument("--max-iterations", type=int, default=0)
    p.add_argument("--skip-nvidia-smi", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    wd = RunPodWatchdog(args)
    final_hb = wd.run_loop(max_iterations=args.max_iterations)
    print(json.dumps(final_hb, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

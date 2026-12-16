from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any
from urllib import error as url_error, request as url_request

RUNPOD_API_URL = "https://api.runpod.io/graphql"

# Strict Community Cloud H100 priority ladder (NEVER includes SECURE cloud)
COMMUNITY_PRIORITIES: tuple[tuple[str, int, str], ...] = (
    ("NVIDIA H100 80GB HBM3", 8, "8x H100 SXM (80GB)"),
    ("NVIDIA H100 NVL", 8, "8x H100 NVL (94GB)"),
    ("NVIDIA H100 80GB HBM3", 4, "4x H100 SXM (80GB)"),
    ("NVIDIA H100 NVL", 4, "4x H100 NVL (94GB)"),
    ("NVIDIA H100 PCIe", 8, "8x H100 PCIe (80GB)"),
    ("NVIDIA H100 PCIe", 4, "4x H100 PCIe (80GB)"),
)

TOP4_GAP_SNIPE: tuple[tuple[str, int, str], ...] = COMMUNITY_PRIORITIES[:4]


def _gql(api_key: str, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    req = url_request.Request(
        f"{RUNPOD_API_URL}?api_key={api_key}",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "diffloop-sniper/1.0",
        },
        method="POST",
    )
    try:
        with url_request.urlopen(req, timeout=25.0) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except url_error.HTTPError as err:
        body = err.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"GraphQL HTTP {err.code}: {body}") from err
    if "errors" in res and res["errors"]:
        raise RuntimeError(f"GraphQL error: {json.dumps(res['errors'])}")
    return res["data"]


def _get_myself(api_key: str) -> dict[str, Any]:
    return _gql(
        api_key,
        """
        query {
          myself {
            clientBalance
            currentSpendPerHr
            pods {
              id name desiredStatus costPerHr gpuCount
              runtime { ports { ip isIpPublic privatePort publicPort type } }
            }
          }
        }
        """,
    )["myself"]


def _query_community_stock(api_key: str) -> dict[tuple[str, int], tuple[str | None, float | None]]:
    data = _gql(
        api_key,
        """
        query {
          sxm: gpuTypes(input: {id: "NVIDIA H100 80GB HBM3"}) {
            id
            p8: lowestPrice(input: {gpuCount: 8, secureCloud: false}) { stockStatus uninterruptablePrice }
            p4: lowestPrice(input: {gpuCount: 4, secureCloud: false}) { stockStatus uninterruptablePrice }
          }
          nvl: gpuTypes(input: {id: "NVIDIA H100 NVL"}) {
            id
            p8: lowestPrice(input: {gpuCount: 8, secureCloud: false}) { stockStatus uninterruptablePrice }
            p4: lowestPrice(input: {gpuCount: 4, secureCloud: false}) { stockStatus uninterruptablePrice }
          }
          pcie: gpuTypes(input: {id: "NVIDIA H100 PCIe"}) {
            id
            p8: lowestPrice(input: {gpuCount: 8, secureCloud: false}) { stockStatus uninterruptablePrice }
            p4: lowestPrice(input: {gpuCount: 4, secureCloud: false}) { stockStatus uninterruptablePrice }
          }
        }
        """,
    )
    out: dict[tuple[str, int], tuple[str | None, float | None]] = {}
    key_map = {
        "sxm": "NVIDIA H100 80GB HBM3",
        "nvl": "NVIDIA H100 NVL",
        "pcie": "NVIDIA H100 PCIe",
    }
    for alias, gpu_id in key_map.items():
        rows = data.get(alias) or []
        if not rows:
            continue
        row = rows[0]
        for cnt, field in ((8, "p8"), (4, "p4")):
            lp = row.get(field) or {}
            out[(gpu_id, cnt)] = (lp.get("stockStatus"), lp.get("uninterruptablePrice"))
    return out


def _terminate_pod_and_wait(api_key: str, pod_id: str) -> None:
    print(f"[CLEANUP] Terminating pod {pod_id} ...", flush=True)
    _gql(api_key, f'mutation {{ podTerminate(input: {{ podId: "{pod_id}" }}) }}')
    for _ in range(24):
        time.sleep(5.0)
        pods = _get_myself(api_key)["pods"]
        if not any(p["id"] == pod_id for p in pods):
            print(f"[CLEANUP] Confirmed pod {pod_id} removed (active pods={len(pods)}).", flush=True)
            return
    raise RuntimeError(f"Pod {pod_id} failed to clear after podTerminate!")


def _probe_ssh(priv_key_path: Path, ip: str, port: int) -> tuple[bool, str]:
    cmd = [
        "ssh",
        "-i", str(priv_key_path),
        "-p", str(port),
        "-o", "StrictHostKeyChecking=no",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-o", "LogLevel=ERROR",
        f"root@{ip}",
        "echo SSH_READY && nvidia-smi -L",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
    except Exception as exc:
        return False, str(exc)
    if res.returncode == 0 and "SSH_READY" in res.stdout:
        return True, res.stdout.strip()
    return False, (res.stderr or res.stdout).strip()


def _try_deploy_community_pod(
    *,
    api_key: str,
    pub_key: str,
    priv_key_path: Path,
    hf_token: str | None,
    gpu_id: str,
    gpu_count: int,
    label: str,
    max_per_gpu_usd: float,
    ssh_wait_sec: float,
    out_json: Path,
) -> bool:
    env_vars = [
        {"key": "PUBLIC_KEY", "value": pub_key},
        {"key": "RUNPOD_API_KEY", "value": api_key},
    ]
    if hf_token:
        env_vars.append({"key": "HF_TOKEN", "value": hf_token})

    pod_input: dict[str, Any] = {
        "cloudType": "COMMUNITY",
        "gpuCount": int(gpu_count),
        "volumeInGb": 0,
        "containerDiskInGb": 250,
        "gpuTypeId": gpu_id,
        "name": "diffloop-2b-moe-community-h100",
        "templateId": "runpod-torch-v280",
        "volumeMountPath": "/workspace",
        "ports": "22/tcp",
        "startSsh": True,
        "env": env_vars,
    }
    assert pod_input["cloudType"] == "COMMUNITY", "STRICT BAN: Secure Cloud is forbidden!"

    deploy_mut = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        desiredStatus
        costPerHr
        gpuCount
        machineId
        machine { gpuDisplayName }
      }
    }
    """
    try:
        data = _gql(api_key, deploy_mut, {"input": pod_input})
    except Exception as err:
        msg = str(err)
        short = msg if len(msg) <= 180 else (msg[:180] + "...")
        print(f"  -> {label} deploy attempt failed: {short}", flush=True)
        return False

    pod = data["podFindAndDeployOnDemand"]
    pod_id = str(pod["id"])
    actual_gpu_cnt = int(pod["gpuCount"])
    cost_per_hr = float(pod["costPerHr"])
    per_gpu = cost_per_hr / max(1, actual_gpu_cnt)
    launch_ts = datetime.now(timezone.utc).isoformat()
    print(
        f"[DEPLOYED] {label}: id={pod_id}, costPerHr=${cost_per_hr:.2f}/h "
        f"(${per_gpu:.2f}/GPU-h), gpuCount={actual_gpu_cnt}",
        flush=True,
    )

    if per_gpu > max_per_gpu_usd:
        print(
            f"[ABORT] Price guard violated (${per_gpu:.2f}/GPU-h > ${max_per_gpu_usd:.2f}) -> terminating!",
            flush=True,
        )
        _terminate_pod_and_wait(api_key, pod_id)
        return False

    t0 = time.time()
    ssh_ip: str | None = None
    ssh_port: int | None = None
    smi_out = ""
    while (time.time() - t0) < ssh_wait_sec:
        time.sleep(10.0)
        me_now = _get_myself(api_key)
        matches = [p for p in me_now["pods"] if p["id"] == pod_id]
        if not matches:
            print(f"[WARN] Pod {pod_id} disappeared while waiting for SSH!", flush=True)
            return False
        cur = matches[0]
        rt = cur.get("runtime") or {}
        ports = rt.get("ports") or []
        pub22 = [
            pt
            for pt in ports
            if pt.get("privatePort") == 22 and pt.get("isIpPublic") and pt.get("ip") and pt.get("publicPort")
        ]
        if pub22:
            cand_ip = str(pub22[0]["ip"])
            cand_port = int(pub22[0]["publicPort"])
            ok, out_txt = _probe_ssh(priv_key_path, cand_ip, cand_port)
            if ok:
                ssh_ip = cand_ip
                ssh_port = cand_port
                smi_out = out_txt
                break
            print(f"  waiting SSH handshake ({cand_ip}:{cand_port}, {time.time() - t0:.0f}s)...", flush=True)
        else:
            print(f"  waiting SSH port on {pod_id} ({time.time() - t0:.0f}s)...", flush=True)

    if not ssh_ip or not ssh_port:
        print(f"[TIMEOUT] Pod {pod_id} did not expose working SSH within {ssh_wait_sec:.0f}s -> terminating!", flush=True)
        _terminate_pod_and_wait(api_key, pod_id)
        return False

    me_final = _get_myself(api_key)
    sniped = {
        "pod_id": pod_id,
        "cloud_type": "COMMUNITY",
        "priority_label": label,
        "gpu_type": (pod.get("machine") or {}).get("gpuDisplayName") or gpu_id,
        "gpu_type_id": gpu_id,
        "gpu_count": actual_gpu_cnt,
        "ssh_ip": ssh_ip,
        "ssh_port": ssh_port,
        "cost_per_hr": cost_per_hr,
        "per_gpu_cost_usd": round(per_gpu, 4),
        "client_balance_at_snipe": float(me_final["clientBalance"]),
        "launch_timestamp_utc": launch_ts,
        "nvidia_smi": smi_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_name(f".{out_json.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(sniped, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_json)
    print(f"[SNIPED_READY] Wrote {out_json}:\n{json.dumps(sniped, indent=2)}", flush=True)
    return True


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-token RunPod Community Cloud H100 SXM/NVL/PCIe gap sniper")
    p.add_argument("--out-json", default="runs/diffloop_2b_h100/pod_sniped.json")
    p.add_argument("--max-per-gpu-usd", type=float, default=2.80)
    p.add_argument("--poll-min-sec", type=float, default=22.0)
    p.add_argument("--poll-max-sec", type=float, default=28.0)
    p.add_argument("--gap-snipe-every", type=int, default=6)
    p.add_argument("--ssh-wait-sec", type=float, default=360.0)
    p.add_argument("--max-polls", type=int, default=0, help="0 = poll until sniped")
    p.add_argument("--dry-run", action="store_true", help="Inspect stock once without calling podFindAndDeployOnDemand")
    args = p.parse_args()

    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("RUNPOD_API_KEY environment variable is required")

    pub_key_path = Path.home() / ".ssh" / "id_ed25519.pub"
    priv_key_path = Path.home() / ".ssh" / "id_ed25519"
    pub_key = pub_key_path.read_text(encoding="utf-8").strip()
    assert pub_key.startswith("ssh-ed25519 "), f"Unexpected public key in {pub_key_path}"
    assert priv_key_path.exists(), f"Missing private key {priv_key_path}"

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        hf_tok_path = Path.home() / ".cache" / "huggingface" / "token"
        if hf_tok_path.exists():
            hf_token = hf_tok_path.read_text(encoding="utf-8").strip()

    out_json = Path(args.out_json)
    rng = random.Random()
    poll_idx = 0

    while True:
        poll_idx += 1
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        try:
            me = _get_myself(api_key)
            active_pods = me.get("pods") or []
            if len(active_pods) > 0:
                print(
                    json.dumps(
                        {
                            "event": "existing_pod_detected",
                            "pods": active_pods,
                            "clientBalance": me.get("clientBalance"),
                        },
                        indent=2,
                    ),
                    flush=True,
                )
                sys.exit(2)

            stock = _query_community_stock(api_key)
            stock_summary = [
                f"{lbl}: {stock.get((gid, cnt), (None, None))[0]}"
                for gid, cnt, lbl in COMMUNITY_PRIORITIES
            ]
            bal = float(me.get("clientBalance") or 0.0)
            print(f"[{ts} UTC | poll #{poll_idx} | bal=${bal:.2f}] " + " | ".join(stock_summary), flush=True)

            if args.dry_run:
                if args.max_polls > 0 and poll_idx >= args.max_polls:
                    return
                time.sleep(1.0)
                continue

            # 1. Try any priority tier that reports live Community stock
            candidates_to_try: list[tuple[str, int, str]] = [
                (gid, cnt, lbl)
                for gid, cnt, lbl in COMMUNITY_PRIORITIES
                if stock.get((gid, cnt), (None, None))[0] is not None
            ]
            # 2. On every 6th poll (~2.5 min), gap-snipe Top-4 directly in case cached stockStatus lags ~30s
            if not candidates_to_try and args.gap_snipe_every > 0 and (poll_idx % args.gap_snipe_every == 0):
                print(f"[{ts} UTC] Poll #{poll_idx}: running direct Community Top-4 gap-snipe probes...", flush=True)
                candidates_to_try = list(TOP4_GAP_SNIPE)

            for gid, cnt, lbl in candidates_to_try:
                # Re-verify pods == [] right before each deploy call
                if len(_get_myself(api_key).get("pods") or []) > 0:
                    raise RuntimeError("Pod appeared unexpectedly before deploy attempt!")
                ok = _try_deploy_community_pod(
                    api_key=api_key,
                    pub_key=pub_key,
                    priv_key_path=priv_key_path,
                    hf_token=hf_token or None,
                    gpu_id=gid,
                    gpu_count=cnt,
                    label=lbl,
                    max_per_gpu_usd=args.max_per_gpu_usd,
                    ssh_wait_sec=args.ssh_wait_sec,
                    out_json=out_json,
                )
                if ok:
                    return
        except Exception as err:
            print(f"[{ts} UTC | poll #{poll_idx}] Transient error (retrying): {err}", flush=True)

        if args.max_polls > 0 and poll_idx >= args.max_polls:
            print(f"Reached max_polls={args.max_polls} without sniping a Community H100 pod.", flush=True)
            sys.exit(1)

        sleep_sec = rng.uniform(args.poll_min_sec, args.poll_max_sec)
        time.sleep(sleep_sec)


if __name__ == "__main__":
    main()

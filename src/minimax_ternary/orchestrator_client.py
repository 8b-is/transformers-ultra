"""Orchestrator integration for elders-orchestrator (git.8s.is/8b-is/elders-orchestrator).

Tests endpoint health and full routing through the ADK-Rust on-device orchestrator
that connects Unsloth Desktop M1, NVIDIA NIM Nemotron, and AMD Lab ROCm Elder.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


@dataclass
class EndpointHealth:
    name: str
    url: str
    healthy: bool
    status_code: Optional[int] = None
    error: Optional[str] = None


def test_unsloth_health(endpoint: str) -> EndpointHealth:
    """Health check local Unsloth Desktop M1 endpoint."""
    url = f"{endpoint.rstrip('/')}/v1/models"
    try:
        r = requests.get(url, timeout=10)
        healthy = r.status_code == 200
        return EndpointHealth("Unsloth M1", url, healthy, r.status_code,
                              None if healthy else r.text[:200])
    except Exception as e:
        return EndpointHealth("Unsloth M1", url, False, None, str(e)[:200])


def test_nvidia_nim_health(url: str, key: str, model: str) -> EndpointHealth:
    """Health check NVIDIA NIM Nemotron endpoint with a tiny request."""
    try:
        r = requests.post(url,
                          headers={"Authorization": f"Bearer {key}",
                                   "Content-Type": "application/json"},
                          json={"model": model, "messages": [
                              {"role": "user", "content": "hi"}],
                              "max_tokens": 5},
                          timeout=30)
        healthy = r.status_code == 200
        return EndpointHealth("NVIDIA NIM Nemotron", url, healthy,
                              r.status_code, None if healthy else r.text[:200])
    except Exception as e:
        return EndpointHealth("NVIDIA NIM Nemotron", url, False, None, str(e)[:200])


def test_amd_lab_health(url: str, key: str, model: str) -> EndpointHealth:
    """Health check AMD Lab ROCm endpoint."""
    try:
        r = requests.post(url,
                          headers={"Authorization": f"Bearer {key}",
                                   "Content-Type": "application/json"},
                          json={"model": model, "messages": [
                              {"role": "user", "content": "hi"}],
                              "max_tokens": 5},
                          timeout=30)
        healthy = r.status_code == 200
        return EndpointHealth("AMD Lab ROCm", url, healthy, r.status_code,
                              None if healthy else r.text[:200])
    except Exception as e:
        return EndpointHealth("AMD Lab ROCm", url, False, None, str(e)[:200])


def test_orchestrator_endpoints(
    unsloth_endpoint: str,
    nim_url: str, nim_key: str, nim_model: str,
    amd_url: str, amd_key: str, amd_model: str,
) -> List[EndpointHealth]:
    """Run all endpoint health checks."""
    results: List[EndpointHealth] = []
    results.append(test_unsloth_health(unsloth_endpoint))
    results.append(test_nvidia_nim_health(nim_url, nim_key, nim_model))
    results.append(test_amd_lab_health(amd_url, amd_key, amd_model))
    return results


def run_orchestrator_cli(
    elders_dir: str,
    prompt: str,
    env: Dict[str, str],
) -> Dict[str, Any]:
    """Run the elders-orchestrator binary with a prompt and return parsed output."""
    binary = Path(elders_dir) / "target" / "release" / "elders-orchestrator"
    if not binary.exists():
        # try cargo run
        result = subprocess.run(
            ["cargo", "run", "--release", "--features", "metal", "--", prompt],
            cwd=elders_dir, env=env, capture_output=True, text=True, timeout=120,
        )
    else:
        result = subprocess.run(
            [str(binary), prompt], cwd=elders_dir, env=env,
            capture_output=True, text=True, timeout=120,
        )
    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "success": result.returncode == 0,
    }


__all__ = [
    "EndpointHealth",
    "test_unsloth_health",
    "test_nvidia_nim_health",
    "test_amd_lab_health",
    "test_orchestrator_endpoints",
    "run_orchestrator_cli",
]

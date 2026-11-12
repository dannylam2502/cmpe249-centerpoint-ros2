"""Host/GPU resource sampling. Missing sensors become None, never a fake 0."""

from __future__ import annotations

import os
import socket
import subprocess
from pathlib import Path
from typing import Any

MIB = 1024 * 1024
WSL_SCOPE_NOTE = (
    "On the MSI, CPU and host RAM figures describe the WSL VM, not Windows."
)


def is_wsl() -> bool:
    for candidate in (Path("/proc/sys/kernel/osrelease"), Path("/proc/version")):
        try:
            text = candidate.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        if "microsoft" in text or "wsl" in text:
            return True
    return False


def detect_resource_scope() -> tuple[str, str | None]:
    if is_wsl():
        return "wsl_vm", WSL_SCOPE_NOTE
    if os.name == "posix":
        return "native_linux", None
    return "other", None


def _cpu_model() -> str | None:
    path = Path("/proc/cpuinfo")
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip() or None
    except OSError:
        return None
    return None


def find_detector_pid(process_name: str = "centerpoint_node") -> int | None:
    try:
        import psutil  # type: ignore
    except ImportError:
        return None
    matches: list[int] = []
    for proc in psutil.process_iter(attrs=["pid", "name", "cmdline"]):
        try:
            name = proc.info.get("name") or ""
            cmdline = " ".join(proc.info.get("cmdline") or [])
        except (psutil.Error, TypeError):
            continue
        if process_name == name or process_name in cmdline:
            matches.append(int(proc.info["pid"]))
    if not matches:
        return None
    return matches[0]


class ResourceSampler:
    """Best-effort pynvml + psutil sampler. First CPU readings are primed and ignored."""

    def __init__(self, detector_pid: int | None = None, gpu_index: int = 0) -> None:
        self.detector_pid = detector_pid
        self.gpu_index = gpu_index
        self._psutil = None
        self._proc = None
        self._nvml = None
        self._nvml_handle = None
        self._gpu_tool: str | None = None
        self._cpu_tool: str | None = None
        self._cpu_primed = False
        self._init_psutil()
        self._init_nvml()

    def _init_psutil(self) -> None:
        try:
            import psutil  # type: ignore
        except ImportError:
            return
        self._psutil = psutil
        self._cpu_tool = "psutil"
        psutil.cpu_percent(interval=None)  # prime; first value is meaningless
        if self.detector_pid is not None:
            try:
                self._proc = psutil.Process(self.detector_pid)
                self._proc.cpu_percent(interval=None)
            except psutil.Error:
                self._proc = None
        self._cpu_primed = False  # first sample() still returns null CPU

    def set_detector_pid(self, pid: int | None) -> None:
        self.detector_pid = pid
        if self._psutil is None or pid is None:
            self._proc = None
            return
        try:
            self._proc = self._psutil.Process(pid)
            self._proc.cpu_percent(interval=None)
        except self._psutil.Error:
            self._proc = None

    def _init_nvml(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(int(self.gpu_index))
            self._gpu_tool = "pynvml"
        except Exception:  # noqa: BLE001 — nvml missing or no GPU
            self._nvml = None
            self._nvml_handle = None
            if self._nvidia_smi_available():
                self._gpu_tool = "nvidia-smi"

    @staticmethod
    def _nvidia_smi_available() -> bool:
        try:
            result = subprocess.run(
                ["nvidia-smi", "-L"],
                check=False,
                capture_output=True,
                text=True,
                timeout=2,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0 and bool(result.stdout.strip())

    def tool_string(self) -> str:
        parts = [t for t in (self._gpu_tool, self._cpu_tool) if t]
        # v1 validator requires a truthy tool string even when sensors are null.
        return ",".join(parts) if parts else "none"

    def tools_block(self, sample_hz: float | None, metrics_topic: str) -> dict[str, Any]:
        return {
            "kind": "python_sidecar",
            "subscribes": metrics_topic,
            "message_type": "cmpe249_msgs/PerceptionMetrics",
            "topic_contract": "ros2_ws/TOPIC_CONTRACT.md",
            "sample_hz": sample_hz,
            "gpu": self._gpu_tool,
            "cpu_ram": self._cpu_tool,
            "output": "jsonl",
        }

    def machine_info(
        self,
        machine_id: str | None = None,
        resource_scope: str | None = None,
        resource_scope_note: str | None = None,
    ) -> dict[str, Any]:
        hostname = socket.gethostname()
        scope, note = detect_resource_scope()
        if resource_scope:
            scope = resource_scope
            note = WSL_SCOPE_NOTE if scope == "wsl_vm" else resource_scope_note
        elif scope == "wsl_vm":
            note = WSL_SCOPE_NOTE
        mid = machine_id or hostname
        if (mid or "").lower().startswith("msi") and not resource_scope:
            # id looks like the MSI; still only use the WSL note if we are actually in WSL.
            if is_wsl():
                scope = "wsl_vm"
                note = WSL_SCOPE_NOTE
        gpu_name, gpu_total = self._gpu_identity()
        ram_total = None
        if self._psutil is not None:
            try:
                ram_total = self._psutil.virtual_memory().total / MIB
            except (self._psutil.Error, AttributeError):
                ram_total = None
        return {
            "id": mid,
            "hostname": hostname,
            "gpu_name": gpu_name,
            "gpu_mem_total_mib": gpu_total,
            "cpu_model": _cpu_model(),
            "host_ram_total_mib": ram_total,
            "resource_scope": scope,
            "resource_scope_note": note,
        }

    def gpu_mem_baseline_mib(self) -> float | None:
        """Idle device memory, sampled before the run starts."""
        used, _util, _temp, _clock = self._gpu_metrics()
        return used

    def sample(self) -> dict[str, Any]:
        cpu_proc, cpu_sys, ram_proc, ram_sys = self._host_metrics()
        gpu_mem, gpu_util, gpu_temp, gpu_clock = self._gpu_metrics()
        return {
            "cpu_process_percent": cpu_proc,
            "cpu_system_percent": cpu_sys,
            "host_ram_process_mib": ram_proc,
            "host_ram_system_used_mib": ram_sys,
            "gpu_util_percent": gpu_util,
            "gpu_mem_mib": gpu_mem,
            "gpu_temp_c": gpu_temp,
            "gpu_clock_mhz": gpu_clock,
            "gpu_index": self.gpu_index if self._gpu_tool is not None else None,
            "tool": self.tool_string(),
        }

    def _host_metrics(
        self,
    ) -> tuple[float | None, float | None, float | None, float | None]:
        if self._psutil is None:
            return None, None, None, None
        # First sample after prime is still documented as meaningless by psutil
        # if taken too soon; we explicitly null the first call's CPU fields.
        try:
            cpu_sys = float(self._psutil.cpu_percent(interval=None))
        except (self._psutil.Error, TypeError):
            cpu_sys = None
        cpu_proc = None
        ram_proc = None
        if self._proc is not None:
            try:
                cpu_proc = float(self._proc.cpu_percent(interval=None))
                ram_proc = float(self._proc.memory_info().rss) / MIB
            except self._psutil.Error:
                cpu_proc = None
                ram_proc = None
        try:
            ram_sys = float(self._psutil.virtual_memory().used) / MIB
        except self._psutil.Error:
            ram_sys = None
        if not self._cpu_primed:
            self._cpu_primed = True
            cpu_proc, cpu_sys = None, None
        return cpu_proc, cpu_sys, ram_proc, ram_sys

    def _gpu_identity(self) -> tuple[str | None, float | None]:
        if self._nvml is not None and self._nvml_handle is not None:
            try:
                raw = self._nvml.nvmlDeviceGetName(self._nvml_handle)
                name = raw.decode() if isinstance(raw, (bytes, bytearray)) else str(raw)
                total = self._nvml.nvmlDeviceGetMemoryInfo(self._nvml_handle).total / MIB
                return name, float(total)
            except Exception:  # noqa: BLE001
                pass
        row = self._nvidia_smi_query()
        if row is None:
            return None, None
        name = row.get("name") or None
        total = _opt_float(row.get("memory.total"))
        return name, total

    def _gpu_metrics(
        self,
    ) -> tuple[float | None, float | None, float | None, float | None]:
        """Return (mem_used_mib, util_percent, temp_c, clock_mhz)."""
        if self._nvml is not None and self._nvml_handle is not None:
            try:
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._nvml_handle).used / MIB
                util = float(self._nvml.nvmlDeviceGetUtilizationRates(self._nvml_handle).gpu)
                temp = None
                clock = None
                try:
                    temp = float(
                        self._nvml.nvmlDeviceGetTemperature(
                            self._nvml_handle, self._nvml.NVML_TEMPERATURE_GPU
                        )
                    )
                except Exception:  # noqa: BLE001
                    temp = None
                try:
                    clock = float(
                        self._nvml.nvmlDeviceGetClockInfo(
                            self._nvml_handle, self._nvml.NVML_CLOCK_SM
                        )
                    )
                except Exception:  # noqa: BLE001
                    clock = None
                return float(mem), util, temp, clock
            except Exception:  # noqa: BLE001
                return None, None, None, None
        row = self._nvidia_smi_query()
        if row is None:
            return None, None, None, None
        return (
            _opt_float(row.get("memory.used")),
            _opt_float(row.get("utilization.gpu")),
            _opt_float(row.get("temperature.gpu")),
            _opt_float(row.get("clocks.sm")),
        )

    def _nvidia_smi_query(self) -> dict[str, str] | None:
        if self._gpu_tool not in {None, "nvidia-smi"} and self._nvml is not None:
            return None
        query = [
            "nvidia-smi",
            f"--id={self.gpu_index}",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,clocks.sm",
            "--format=csv,noheader,nounits",
        ]
        try:
            result = subprocess.run(
                query, check=False, capture_output=True, text=True, timeout=2
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0 or not result.stdout.strip():
            return None
        parts = [p.strip() for p in result.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 6:
            return None
        keys = [
            "name",
            "memory.used",
            "memory.total",
            "utilization.gpu",
            "temperature.gpu",
            "clocks.sm",
        ]
        return dict(zip(keys, parts))


def _opt_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"n/a", "na", "[n/a]", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None

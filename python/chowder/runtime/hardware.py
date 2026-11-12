"""Cheap backend-neutral hardware identity for local runtime planning.

Dynamic free memory remains an observation; stable host, cgroup, CPU, and accelerator identity
prevent exact launch plans from aliasing across different machines. This module imports no
inference backend.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


@lru_cache(maxsize=1)
def planning_hardware() -> HardwareProfile:
    """Process-stable host observation shared by native readers and model planners.

    Keep live admission/memory decisions on fresh observations. Per-operation
    environment constraints are resolved by callers, not cached here.
    """
    return detect_hardware()


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    platform: str
    os_release: str
    machine: str
    hardware_model: str | None
    processor: str | None
    ram_bytes: int | None
    available_ram_bytes: int | None
    accelerator: str
    accelerator_devices: tuple[str, ...]
    cpu_count: int | None
    host_signature: str
    host_ram_bytes: int | None = None
    memory_limit_source: str | None = None
    accelerator_memory_bytes: int | None = None
    accelerator_available_memory_bytes: int | None = None
    cpu_performance_core_count: int | None = None
    accelerator_backend_version: str | None = None

    @property
    def identity(self) -> str:
        material = json.dumps(
            {
                "platform": self.platform,
                "os_release": self.os_release,
                "machine": self.machine,
                "hardware_model": self.hardware_model,
                "processor": self.processor,
                "ram_bytes": self.ram_bytes,
                "accelerator": self.accelerator,
                "accelerator_devices": self.accelerator_devices,
                "cpu_count": self.cpu_count,
                "accelerator_memory_bytes": self.accelerator_memory_bytes,
                "accelerator_backend_version": self.accelerator_backend_version,
                "cpu_performance_core_count": self.cpu_performance_core_count,
                "host_signature": self.host_signature,
            },
            sort_keys=True,
        )
        return hashlib.sha256(material.encode()).hexdigest()[:16]

    def status(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "os_release": self.os_release,
            "machine": self.machine,
            "hardware_model": self.hardware_model,
            "processor": self.processor,
            "ram_bytes": self.ram_bytes,
            "available_ram_bytes": self.available_ram_bytes,
            "accelerator": self.accelerator,
            "accelerator_devices": list(self.accelerator_devices),
            "cpu_count": self.cpu_count,
            "cpu_performance_core_count": self.cpu_performance_core_count,
            "host_ram_bytes": self.host_ram_bytes,
            "memory_limit_source": self.memory_limit_source,
            "accelerator_memory_bytes": self.accelerator_memory_bytes,
            "accelerator_available_memory_bytes": self.accelerator_available_memory_bytes,
            "accelerator_backend_version": self.accelerator_backend_version,
            "identity": self.identity,
        }


def _command_output(args: list[str]) -> str | None:
    try:
        output = subprocess.run(
            args,
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return output or None


def _linux_cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith(("model name", "Hardware")) and ":" in line:
                return line.split(":", 1)[1].strip() or None
    except OSError:
        pass
    return platform.processor() or None


def _darwin_hardware_fallback() -> tuple[str | None, str | None, int | None]:
    output = _command_output(
        ["/usr/sbin/system_profiler", "SPHardwareDataType", "-detailLevel", "mini"]
    )
    if not output:
        return None, None, None
    values = {
        key.strip(): value.strip()
        for key, value in (line.split(":", 1) for line in output.splitlines() if ":" in line)
    }
    core_description = values.get("Total Number of Cores", "")
    performance = re.search(r"\((\d+) performance", core_description)
    return (
        values.get("Model Identifier"),
        values.get("Chip"),
        int(performance.group(1)) if performance else None,
    )


def _darwin_available_memory(total: int | None) -> int | None:
    if total is None:
        return None
    output = _command_output(["/usr/bin/memory_pressure", "-Q"])
    if not output:
        return None
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", output)
    return total * int(match.group(1)) // 100 if match else None


def _linux_physical_core_count() -> int | None:
    cores: set[tuple[str, str]] = set()
    physical_id = "0"
    core_id: str | None = None
    try:
        for line in [*Path("/proc/cpuinfo").read_text().splitlines(), ""]:
            if not line.strip():
                if core_id is not None:
                    cores.add((physical_id, core_id))
                physical_id = "0"
                core_id = None
            elif line.startswith("physical id") and ":" in line:
                physical_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id") and ":" in line:
                core_id = line.split(":", 1)[1].strip()
    except OSError:
        return None
    return len(cores) or None


def _effective_cpu_count(system: str) -> int | None:
    count = os.cpu_count()
    if system == "linux":
        affinity = getattr(os, "sched_getaffinity", None)
        try:
            affinity_count = len(affinity(0)) if affinity is not None else None
        except OSError:
            affinity_count = None
        if affinity_count:
            count = min(count, affinity_count) if count is not None else affinity_count
    return count


def _read_memory_value(path: Path) -> int | None:
    try:
        raw = path.read_text().strip()
        return None if raw == "max" else int(raw)
    except (OSError, ValueError):
        return None


def _linux_cgroup_memory_paths() -> tuple[tuple[Path, Path, str], ...]:
    """Resolve the process's cgroup plus ancestors, with conventional-root fallbacks."""
    resolved: list[tuple[Path, Path, str]] = []
    try:
        memberships = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        memberships = []
    for membership in memberships:
        try:
            hierarchy, controllers, relative = membership.split(":", 2)
        except ValueError:
            continue
        if hierarchy == "0" and not controllers:
            base = Path("/sys/fs/cgroup")
            current = base / relative.lstrip("/")
            while current == base or base in current.parents:
                resolved.append((current / "memory.max", current / "memory.current", "cgroup-v2"))
                if current == base:
                    break
                current = current.parent
        elif "memory" in controllers.split(","):
            base = Path("/sys/fs/cgroup/memory")
            current = base / relative.lstrip("/")
            while current == base or base in current.parents:
                resolved.append(
                    (
                        current / "memory.limit_in_bytes",
                        current / "memory.usage_in_bytes",
                        "cgroup-v1",
                    )
                )
                if current == base:
                    break
                current = current.parent
    resolved.extend(
        (
            (
                Path("/sys/fs/cgroup/memory.max"),
                Path("/sys/fs/cgroup/memory.current"),
                "cgroup-v2",
            ),
            (
                Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
                Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
                "cgroup-v1",
            ),
        )
    )
    return tuple(dict.fromkeys(resolved))


def _linux_cgroup_memory(host_total: int | None) -> tuple[int | None, int | None, str | None]:
    """Return an effective container limit and headroom for cgroup v2 or v1."""
    effective: tuple[int, str] | None = None
    headroom: int | None = None
    for limit_path, usage_path, source in _linux_cgroup_memory_paths():
        limit = _read_memory_value(limit_path)
        usage = _read_memory_value(usage_path)
        # v1 commonly represents "unlimited" with a huge sentinel. A limit no smaller than the
        # physical host is not a useful planning constraint either.
        if limit is None or limit <= 0 or limit >= (1 << 60):
            continue
        if host_total is not None and limit >= host_total:
            continue
        if usage is not None:
            available = max(0, limit - usage)
            headroom = available if headroom is None else min(headroom, available)
        if effective is None or limit < effective[0]:
            effective = limit, source
    if effective is None:
        return None, None, None
    # A larger ancestor limit can have less free space because siblings share it.
    # Admission must respect every ancestor, not only the smallest static limit.
    limit, source = effective
    return limit, min(limit, headroom) if headroom is not None else None, source


def _linux_nvidia_identity() -> tuple[tuple[str, ...], str, int | None, int | None, str | None]:
    """Return display-safe GPU names, exact identity, and optional total/free VRAM."""
    names: list[str] = []
    records: list[str] = []
    for path in sorted(Path("/proc/driver/nvidia/gpus").glob("*/information")):
        try:
            fields_by_name = {
                key.strip(): value.strip()
                for key, value in (
                    line.split(":", 1) for line in path.read_text().splitlines() if ":" in line
                )
            }
        except OSError:
            continue
        name = fields_by_name.get("Model")
        if name:
            names.append(name)
        records.append(json.dumps(fields_by_name, sort_keys=True))
    total_memory: int | None = None
    free_memory: int | None = None
    backend_version: str | None = None
    binary = shutil.which("nvidia-smi")
    if binary is not None:
        output = _command_output(
            [
                binary,
                "--query-gpu=name,memory.total,memory.free,uuid,driver_version",
                "--format=csv,noheader,nounits",
            ]
        )
        if output:
            smi_names: list[str] = []
            total_mib = 0
            free_mib = 0
            smi_records: list[str] = []
            try:
                for line in output.splitlines():
                    name, total, free, gpu_uuid, driver = (
                        value.strip() for value in line.split(",", 4)
                    )
                    smi_names.append(name)
                    total_mib += int(total)
                    free_mib += int(free)
                    smi_records.append(f"{name}|{gpu_uuid}|{driver}|{total}")
            except (TypeError, ValueError):
                pass
            else:
                names = smi_names
                records.extend(smi_records)
                total_memory = total_mib * (1 << 20)
                free_memory = free_mib * (1 << 20)
                backend_version = ",".join(sorted({record.split("|")[2] for record in smi_records}))
    return tuple(names), "\n".join(records), total_memory, free_memory, backend_version


def _host_signature(system: str) -> str:
    raw: str | None = None
    if system == "linux":
        for path in (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")):
            try:
                raw = path.read_text().strip()
            except OSError:
                continue
            if raw:
                break
    elif system == "darwin":
        # Stable for one Mac; used only as hash input and never surfaced through status.
        output = _command_output(["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"])
        if output:
            for line in output.splitlines():
                if "IOPlatformUUID" in line and "=" in line:
                    raw = line.split("=", 1)[1].strip().strip('"')
                    break
    # uuid.getnode normally returns a hardware MAC. If discovery fails, its random fallback
    # is cached only within this process, so that host signature may change after a restart.
    # The node value remains private hash material, like the platform UUID above.
    material = raw or f"unidentified:{platform.node()}:{uuid.getnode()}"
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def detect_hardware() -> HardwareProfile:
    """Cheap observations only; no model, inference runtime, or CUDA library is loaded."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    hardware_model: str | None = None
    processor: str | None = None
    accelerator_devices: tuple[str, ...] = ()
    accelerator_identity = ""
    ram_bytes: int | None = None
    available_ram_bytes: int | None = None
    host_ram_bytes: int | None = None
    memory_limit_source: str | None = None
    accelerator_memory_bytes: int | None = None
    accelerator_available_memory_bytes: int | None = None
    accelerator_backend_version: str | None = None
    cpu_performance_core_count: int | None = None
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        physical_pages = os.sysconf("SC_PHYS_PAGES")
        ram_bytes = int(page_size) * int(physical_pages)
        host_ram_bytes = ram_bytes
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
        available_ram_bytes = int(page_size) * int(available_pages)
    except (AttributeError, OSError, ValueError):
        pass
    if system == "linux":
        processor = _linux_cpu_model()
        cpu_performance_core_count = _linux_physical_core_count()
        try:
            meminfo = {
                key: int(value.split()[0]) * 1024
                for key, value in (
                    line.split(":", 1)
                    for line in Path("/proc/meminfo").read_text().splitlines()
                    if ":" in line
                )
            }
            available_ram_bytes = meminfo.get("MemAvailable", available_ram_bytes)
        except (OSError, ValueError):
            pass
        cgroup_limit, cgroup_available, memory_limit_source = _linux_cgroup_memory(host_ram_bytes)
        if cgroup_limit is not None:
            ram_bytes = cgroup_limit
            if cgroup_available is not None:
                available_ram_bytes = min(
                    value for value in (available_ram_bytes, cgroup_available) if value is not None
                )
        (
            accelerator_devices,
            accelerator_identity,
            accelerator_memory_bytes,
            accelerator_available_memory_bytes,
            accelerator_backend_version,
        ) = _linux_nvidia_identity()
    elif system == "darwin":
        hardware_model = _command_output(["/usr/sbin/sysctl", "-n", "hw.model"])
        processor = (
            _command_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"])
            or platform.processor()
            or None
        )
        performance_cores = _command_output(
            ["/usr/sbin/sysctl", "-n", "hw.perflevel0.physicalcpu"]
        ) or _command_output(["/usr/sbin/sysctl", "-n", "hw.physicalcpu"])
        try:
            cpu_performance_core_count = int(performance_cores) if performance_cores else None
        except ValueError:
            cpu_performance_core_count = None
        if (
            hardware_model is None
            or processor in {None, "arm", "arm64"}
            or cpu_performance_core_count is None
        ):
            fallback_model, fallback_processor, fallback_cores = _darwin_hardware_fallback()
            hardware_model = hardware_model or fallback_model
            processor = fallback_processor if processor in {None, "arm", "arm64"} else processor
            cpu_performance_core_count = cpu_performance_core_count or fallback_cores
        darwin_available_ram = _darwin_available_memory(ram_bytes)
        if darwin_available_ram is not None:
            available_ram_bytes = darwin_available_ram
    # This profile describes hardware, not one backend's deployment decision. Backend-specific
    # opt-outs (for example CHOWDER_LLAMA_GPU) are applied by that backend's resolver and must not
    # erase accelerator identity for ONNX Runtime or whisper.cpp planning.
    if system == "darwin" and machine in {"arm64", "aarch64"}:
        accelerator = "metal"
    elif system == "linux" and (
        accelerator_devices
        or any(Path(path).exists() for path in ("/dev/nvidia0", "/dev/nvidiactl"))
    ):
        accelerator = "cuda"
    else:
        accelerator = "cpu"
    if accelerator == "metal":
        accelerator_devices = tuple(
            value
            for value in (processor, hardware_model)
            if value and value not in {"arm", "arm64"}
        )
        accelerator_identity = processor or hardware_model or "metal"
        accelerator_backend_version = platform.release()
    host_signature = _host_signature(system)
    if accelerator_identity:
        host_signature = hashlib.sha256(
            f"{host_signature}\0{accelerator_identity}".encode()
        ).hexdigest()[:16]
    cpu_count = _effective_cpu_count(system)
    if cpu_performance_core_count is not None and cpu_count is not None:
        cpu_performance_core_count = min(cpu_performance_core_count, cpu_count)
    return HardwareProfile(
        platform=system,
        os_release=platform.release(),
        machine=machine,
        hardware_model=hardware_model,
        processor=processor,
        ram_bytes=ram_bytes,
        available_ram_bytes=available_ram_bytes,
        accelerator=accelerator,
        accelerator_devices=accelerator_devices,
        cpu_count=cpu_count,
        host_signature=host_signature,
        host_ram_bytes=host_ram_bytes,
        memory_limit_source=memory_limit_source,
        accelerator_memory_bytes=accelerator_memory_bytes,
        accelerator_available_memory_bytes=accelerator_available_memory_bytes,
        cpu_performance_core_count=cpu_performance_core_count,
        accelerator_backend_version=accelerator_backend_version,
    )


__all__ = ["HardwareProfile", "detect_hardware"]

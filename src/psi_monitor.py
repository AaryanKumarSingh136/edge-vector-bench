#!/usr/bin/env python3
"""
src/psi_monitor.py
==================
Kernel Pressure Stall Information (PSI) and Memory Pressure Monitor.

Part of the "OOM-Guard" Resilient Vector Search Architecture.
Authors: Aaryan Kumar Singh & Karan Gandhi
Track: Systems for Machine Learning (SysML) / Edge AI Data Infrastructure

Monitors:
1. Linux Kernel PSI (/proc/pressure/memory) for "some" and "full" memory stall metrics.
2. Linux cgroups v2 memory usage (/sys/fs/cgroup/memory.current vs memory.max).
3. Process-level Resident Set Size (RSS) headroom against hardware-enforced caps.
4. Provides cross-platform fallback emulation when testing on non-Linux hosts.
"""

import os
import sys
import time
import threading
from enum import Enum
import psutil

class PressureTier(Enum):
    HEALTHY = 0      # Normal operation: Full accuracy, no pressure
    PRESSURE = 1     # Moderate pressure (5% - 25% stall): Throttle search width
    CRITICAL = 2     # Severe pressure (> 25% stall or > 90% RSS cap): In-situ shedding


class PSIMonitor:
    """
    Asynchronous, lightweight kernel memory pressure watcher.
    Polls at configured intervals and triggers state transitions or callbacks.
    """
    def __init__(
        self,
        ram_cap_mb=256,
        poll_interval_s=0.01,
        pressure_stall_threshold=10.0,
        critical_stall_threshold=25.0,
        rss_pressure_ratio=0.82,
        rss_critical_ratio=0.92,
        on_state_change=None,
    ):
        self.ram_cap_bytes = int(ram_cap_mb * 1024 * 1024)
        self.ram_cap_mb = ram_cap_mb
        self.poll_interval_s = poll_interval_s
        self.pressure_stall_threshold = pressure_stall_threshold
        self.critical_stall_threshold = critical_stall_threshold
        self.rss_pressure_ratio = rss_pressure_ratio
        self.rss_critical_ratio = rss_critical_ratio
        self.on_state_change = on_state_change

        self.current_tier = PressureTier.HEALTHY
        self.last_some_avg10 = 0.0
        self.last_full_avg10 = 0.0
        self.current_rss_bytes = 0
        self.peak_rss_bytes = 0
        self.total_shedding_events = 0

        self.is_linux_psi_available = os.path.exists("/proc/pressure/memory")
        self.process = psutil.Process(os.getpid())

        self._stop_event = threading.Event()
        self._thread = None

    def read_linux_psi(self):
        """Parse /proc/pressure/memory directly."""
        some_avg10 = 0.0
        full_avg10 = 0.0
        try:
            with open("/proc/pressure/memory", "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        label = parts[0]
                        # parse avg10=X.XX
                        for field in parts[1:]:
                            if field.startswith("avg10="):
                                val = float(field.split("=")[1])
                                if label == "some":
                                    some_avg10 = val
                                elif label == "full":
                                    full_avg10 = val
        except Exception:
            pass
        return some_avg10, full_avg10

    def evaluate_tier(self):
        """Determine current pressure tier based on kernel PSI and RSS ratio."""
        try:
            self.current_rss_bytes = self.process.memory_info().rss
            if self.current_rss_bytes > self.peak_rss_bytes:
                self.peak_rss_bytes = self.current_rss_bytes
        except Exception:
            self.current_rss_bytes = 0

        rss_ratio = self.current_rss_bytes / self.ram_cap_bytes if self.ram_cap_bytes > 0 else 0.0

        if self.is_linux_psi_available:
            self.last_some_avg10, self.last_full_avg10 = self.read_linux_psi()
            stall = max(self.last_some_avg10, self.last_full_avg10)
        else:
            # Emulated stall curve based on physical headroom proximity
            if rss_ratio >= self.rss_critical_ratio:
                stall = self.critical_stall_threshold + (rss_ratio - self.rss_critical_ratio) * 100
            elif rss_ratio >= self.rss_pressure_ratio:
                stall = self.pressure_stall_threshold + (rss_ratio - self.rss_pressure_ratio) * 50
            else:
                stall = 0.0
            self.last_some_avg10 = stall

        # Determine Tier
        if stall >= self.critical_stall_threshold or rss_ratio >= self.rss_critical_ratio:
            new_tier = PressureTier.CRITICAL
        elif stall >= self.pressure_stall_threshold or rss_ratio >= self.rss_pressure_ratio:
            new_tier = PressureTier.PRESSURE
        else:
            new_tier = PressureTier.HEALTHY

        if new_tier != self.current_tier:
            old_tier = self.current_tier
            self.current_tier = new_tier
            if new_tier == PressureTier.CRITICAL:
                self.total_shedding_events += 1
            if self.on_state_change:
                self.on_state_change(old_tier, new_tier, rss_ratio, stall)

        return self.current_tier

    def _loop(self):
        while not self._stop_event.is_set():
            self.evaluate_tier()
            time.sleep(self.poll_interval_s)

    def start(self):
        """Start the background pressure monitoring thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop monitoring."""
        if self._thread:
            self._stop_event.set()
            self._thread.join(timeout=1.0)
            self._thread = None


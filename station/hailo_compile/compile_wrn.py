#!/usr/bin/env python3
"""Compile the quantised WRN-50-2 layer3 backbone to a .hef for the Hailo-8.

The quantised HAR (wrn50_l3_quantized.har) kept every verdict of the fp32 backbone on both held-out
sets in the DFC emulator (v3 0/27 FP 15/15, second site 0/10 FP 8/8; per-patch cosine median
0.9989). Compiling turns it into the program the chip runs; `hailortcli run` on the Pi then gives
the real speed.

    source ~/hailo_dfc/bin/activate && cd ~/hailo_work && python compile_wrn.py
"""
import os
import time

from hailo_sdk_client import ClientRunner

runner = ClientRunner(har="wrn50_l3_quantized.har")
t0 = time.time()
hef = runner.compile()
with open("wrn50_l3.hef", "wb") as f:
    f.write(hef)
runner.save_har("wrn50_l3_compiled.har")
print(f"\nCOMPILED in {time.time() - t0:.0f} s -> wrn50_l3.hef {os.path.getsize('wrn50_l3.hef') / 1e6:.1f} MB")

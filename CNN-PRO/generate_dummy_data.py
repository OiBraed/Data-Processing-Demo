#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate synthetic 3-channel vibration-style Excel files for the CNN demo.
36 files total: 18 normal + 18 fault.
Each file: 60000 rows x 3 columns (ch1, ch2, ch3).
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = "./demo_data"
os.makedirs(DATA_DIR, exist_ok=True)

np.random.seed(42)

N_FILES_PER_CLASS = 18
N_ROWS = 60000
FS = 1000


def generate_normal_signal(n=N_ROWS):
    t = np.arange(n) / FS
    ch1 = 0.8 * np.sin(2 * np.pi * 10 * t) + 0.25 * np.random.randn(n)
    ch2 = 0.7 * np.sin(2 * np.pi * 10 * t + 0.5) + 0.25 * np.random.randn(n)
    ch3 = 0.6 * np.sin(2 * np.pi * 10 * t + 1.0) + 0.25 * np.random.randn(n)
    return np.stack([ch1, ch2, ch3], axis=1)


def generate_fault_signal(n=N_ROWS):
    t = np.arange(n) / FS
    ch1 = 0.75 * np.sin(2 * np.pi * 10.5 * t) + 0.3 * np.random.randn(n)
    ch2 = 0.65 * np.sin(2 * np.pi * 10.5 * t + 0.6) + 0.3 * np.random.randn(n)
    ch3 = 0.55 * np.sin(2 * np.pi * 10.5 * t + 1.1) + 0.3 * np.random.randn(n)
    return np.stack([ch1, ch2, ch3], axis=1)


def main():
    print("Generating 36 Excel files (60000 rows x 3 cols)...")
    for i in range(N_FILES_PER_CLASS):
        normal_data = generate_normal_signal()
        pd.DataFrame(normal_data, columns=["ch1", "ch2", "ch3"]).to_excel(
            os.path.join(DATA_DIR, f"normal_{i:02d}.xlsx"), index=False
        )

        fault_data = generate_fault_signal()
        pd.DataFrame(fault_data, columns=["ch1", "ch2", "ch3"]).to_excel(
            os.path.join(DATA_DIR, f"fault_{i:02d}.xlsx"), index=False
        )

    print(f"Done. Generated {N_FILES_PER_CLASS * 2} files in {DATA_DIR}")


if __name__ == "__main__":
    main()

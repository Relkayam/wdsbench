"""Example for Supplementary Information, Section S5: TRI and PRL in the bundled EPANET example network
(examples/example_network.inp), compared with the network's own level controls."""
import os
import shutil
import subprocess
import sys


def main():
    subprocess.run([sys.executable, os.path.join("examples", "run_example.py")], check=True)
    shutil.copy(os.path.join("examples", "output", "example_week.png"), os.path.join("figures", "figS8_epanet_example.png"))
    shutil.copy(os.path.join("examples", "output", "comparison.csv"), os.path.join("results", "S5_epanet_example.csv"))


if __name__ == "__main__":
    main()

"""Example for Online Resource 1, Section S5: PRL in the original EPANET Net1 network (pump 9, tank 2),
compared with the network's own level controls, using the stand-alone tool prl_epanet.py."""
import os
import shutil
import subprocess
import sys

import epyt


def main():
    inp = os.path.join(os.path.dirname(epyt.__file__), "networks", "asce-tf-wdst", "Net1.inp")
    out = os.path.join("results", "prl_epanet_net1")
    subprocess.run([sys.executable, "prl_epanet.py", "--inp", inp, "--tank", "2", "--pumps", "9",
                    "--season", "summer", "--out", out], check=True)
    shutil.copy(os.path.join(out, "prl_vs_baseline.png"), os.path.join("figures", "figS7_prl_epanet_net1.png"))


if __name__ == "__main__":
    main()

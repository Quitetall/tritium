"""Opt-in adapter module contract. The main bundle remains independently checked."""
from pathlib import Path
import sys
import launch_abi


def validate(path,target):
    expected=Path(__file__).with_name("value-launches.txt").read_text().splitlines()
    actual=[name+" "+" ".join(k+":"+v.replace(" ","") for k,v in fields)
        for name,fields in sorted(launch_abi.signatures("value").items())]
    if expected!=actual:
        raise ValueError("value adapter signature drift")
    return launch_abi.verify_module("value",path.read_text(),target)


if __name__=="__main__":
    print(validate(Path(sys.argv[1]),sys.argv[2]),"adapter launches")

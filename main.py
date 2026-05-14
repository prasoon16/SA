import json
from pathlib import Path

from agent.sanity_checker_agent import run_sanity_test
from constants.constant import SANITY_REPORT

if __name__ == "__main__":
    ret = run_sanity_test()
    print(ret)
        

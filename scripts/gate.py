"""Manual gates in the manifest (orchestrator). A gate is a unit with max_attempts=0: no worker can ever claim it,
so units depending on it stay blocked until a human/orchestrator opens it after checking results.

  python3 scripts/gate.py add  <gate-id> "<what must be true to open it>"
  python3 scripts/gate.py open <gate-id> "<evidence: log paths / numbers>"
  python3 scripts/gate.py list
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from l3d import manifest as M  # noqa: E402


def main(argv):
    cmd = argv[0] if argv else "list"
    if cmd == "add":
        gid, why = argv[1], argv[2]
        print(M.add_units([{"id": gid, "kind": "gate", "cmd": "false  # manual gate: " + why, "max_attempts": 0}]))
    elif cmd == "open":
        gid, evidence = argv[1], argv[2]

        def f(units):
            for u in units:
                if u["id"] == gid and u.get("kind") == "gate":
                    u.update(state="done", finished=time.time(), evidence=evidence)
                    return True
            return False
        print("opened" if M.transact(f) else "no such gate")
    else:
        for u in M.load():
            if u.get("kind") == "gate":
                print(u["id"], u["state"], u.get("evidence", ""))


if __name__ == "__main__":
    main(sys.argv[1:])

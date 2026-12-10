"""Headless check of the stack / build_tower tools (no Ollama, no viewer).

    python test_stack.py          quick check (3 towers)
    python test_stack.py all      all six tower orders
"""
import contextlib
import io
import sys

from robot_api import RobotAPI


def run(label, call):
    with contextlib.redirect_stdout(io.StringIO()):
        robot = RobotAPI(render=False)
        res = call(robot)
    err = res["error"] or {}
    info = res["result"] or {}
    print(f"{label:34s} success={res['success']!s:5s} {err.get('code', '')}", flush=True)
    if err:
        print("   ", err.get("message"))
    elif "tower_height_m" in info:
        print("    tower height:", info["tower_height_m"], "m, xy errors (mm):",
              [lv["xy_error_mm"] for lv in info["levels"]], flush=True)


ORDERS = [
    ["red_cube", "green_cube", "yellow_cube"],
    ["red_cube", "yellow_cube", "green_cube"],
    ["green_cube", "red_cube", "yellow_cube"],
    ["green_cube", "yellow_cube", "red_cube"],
    ["yellow_cube", "red_cube", "green_cube"],
    ["yellow_cube", "green_cube", "red_cube"],
]
if len(sys.argv) < 2 or sys.argv[1] != "all":
    ORDERS = [ORDERS[0], ORDERS[3], ORDERS[5]]

run("stack green on red", lambda r: r.stack("green_cube", "red_cube"))
for order in ORDERS:
    run("tower " + " < ".join(c.split("_")[0] for c in order), lambda r, o=order: r.build_tower(o))

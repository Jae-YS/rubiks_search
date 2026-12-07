"""
Mouse jiggler: nudges the mouse a tiny bit every so often.

Setup:   pip install pyautogui
Run:     python mouse_jiggler.py            (default: every 60 seconds)
         python mouse_jiggler.py 30         (every 30 seconds)
Stop:    Ctrl+C in the terminal
"""

import sys
import time
import random
import pyautogui

INTERVAL = int(sys.argv[1]) if len(sys.argv) > 1 else 60  # seconds between moves
NUDGE = 5  # pixels to move

# Moving the mouse to a screen corner aborts the script (safety feature)
pyautogui.FAILSAFE = True


def jiggle():
    dx = random.choice([-NUDGE, NUDGE])
    dy = random.choice([-NUDGE, NUDGE])
    pyautogui.moveRel(dx, dy, duration=0.2)
    pyautogui.moveRel(-dx, -dy, duration=0.2)  # move back to where it was


def main():
    print(f"Jiggling the mouse every {INTERVAL}s. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(INTERVAL)
            jiggle()
            print(f"[{time.strftime('%H:%M:%S')}] moved")
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
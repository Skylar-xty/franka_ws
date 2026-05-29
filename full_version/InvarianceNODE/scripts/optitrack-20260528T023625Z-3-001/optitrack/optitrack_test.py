"""
Minimal NatNet test client.

Run on the Mac while Motive is streaming on the Windows PC. Prints poses for
the configured rigid bodies. If no frames arrive within 3 seconds, prints a
hint about switching to unicast.

Usage:
    python optitrack_test.py              # default multicast
    python optitrack_test.py --unicast    # try this if multicast yields nothing
"""

import argparse
import sys
import threading
import time

from NatNetClient import NatNetClient


SERVER_IP = "10.102.195.45"   # Windows PC running Motive
CLIENT_IP = "10.103.166.153"    # this Mac

RIGID_BODIES = {
    457: "XBot",
}

PRINT_EVERY_N_FRAMES = 30   # Motive streams ~100-240 Hz; throttle the prints

_state = {
    "frames_received": 0,
    "last_frame_time": None,
    "lock": threading.Lock(),
}


def on_rigid_body(rb_id, position, rotation):
    with _state["lock"]:
        _state["frames_received"] += 1
        _state["last_frame_time"] = time.time()
        n = _state["frames_received"]

    if n % PRINT_EVERY_N_FRAMES != 0:
        return

    name = RIGID_BODIES.get(rb_id, f"unknown_id={rb_id}")
    x, y, z = position
    qx, qy, qz, qw = rotation
    print(
        f"[{name:>10s}] pos=({x:+.3f}, {y:+.3f}, {z:+.3f}) m  "
        f"quat=({qx:+.3f}, {qy:+.3f}, {qz:+.3f}, {qw:+.3f})"
    )


def watchdog(client):
    time.sleep(3.0)
    with _state["lock"]:
        n = _state["frames_received"]
    if n == 0:
        print("\n*** No frames received after 3 s. ***")
        print("    Likely causes:")
        print("    1. Motive is not streaming (check 'Broadcast Frame Data').")
        print("    2. Multicast is being blocked by the Wi-Fi router.")
        print("       -> Try: python optitrack_test.py --unicast")
        print("    3. Wrong Local Interface in Motive (must be the 10.102.x.x NIC).")
        print("    4. Windows Firewall blocking Motive on this network.\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unicast", action="store_true",
                        help="Use unicast instead of multicast.")
    args = parser.parse_args()

    client = NatNetClient()
    client.set_client_address(CLIENT_IP)
    client.set_server_address(SERVER_IP)
    client.set_use_multicast(not args.unicast)
    client.set_print_level(0)   # silence NatNetClient's per-frame debug prints
    client.rigid_body_listener = on_rigid_body

    mode = "unicast" if args.unicast else "multicast"
    print(f"Starting NatNet client: server={SERVER_IP}, client={CLIENT_IP}, mode={mode}")

    is_running = client.run("d")
    if not is_running:
        print("ERROR: Could not start streaming client.")
        sys.exit(1)

    time.sleep(1.0)
    if not client.connected():
        print("ERROR: Could not connect. Is Motive streaming?")
        client.shutdown()
        sys.exit(2)

    print("Connected. Waiting for frames... (Ctrl+C to quit)\n")
    threading.Thread(target=watchdog, args=(client,), daemon=True).start()

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down...")
        client.shutdown()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Adopt an active Colab Web UI runtime into google-colab-cli's local session store.

Workaround for googlecolab/google-colab-cli#273/#282/#292 where CLI POST /tun/m/assign
returns ~30s HTTP 503 for G4/A100/L4 while the Colab Web UI allocates immediately.
Once adopted, `colab --auth=adc exec -s <name>`, `upload`, `download`, and `stop`
work seamlessly against that GPU runtime.
"""

from __future__ import annotations

import os
import sys

from colab_cli.auth import AuthProvider, get_credentials
from colab_cli.client import Client, Prod
from colab_cli.state import SessionState, StateStore


def main() -> None:
    session_name = sys.argv[1] if len(sys.argv) > 1 else "gpu"
    creds_path = os.environ.setdefault(
        "GOOGLE_APPLICATION_CREDENTIALS",
        os.path.expanduser("~/.config/colab-cli/adc.json"),
    )
    if not os.path.exists(creds_path):
        print(f"Missing ADC credentials at {creds_path}", file=sys.stderr)
        sys.exit(1)

    auth_session = get_credentials(provider=AuthProvider.ADC)
    client = Client(Prod, auth_session)
    assignments = client.list_assignments()

    if not assignments:
        print("No active Colab runtimes found on server.")
        sys.exit(1)

    # Prefer GPU assignments if multiple exist
    gpu_assignments = [a for a in assignments if a.variant.name == "GPU"]
    chosen = gpu_assignments[0] if gpu_assignments else assignments[0]
    proxy = chosen.runtime_proxy_info

    store_path = os.path.expanduser("~/.config/colab-cli/sessions.json")
    store = StateStore(store_path)
    state = SessionState(
        name=session_name,
        token=proxy.token,
        url=proxy.url,
        endpoint=chosen.endpoint,
        token_expires_at=proxy.expires_at(),
        variant=chosen.variant.name,
        accelerator=chosen.accelerator.value,
        machine_shape=chosen.machine_shape.name,
    )
    store.add(state)
    print(
        f"Adopted Colab runtime as session '{session_name}': "
        f"{chosen.accelerator.value} ({chosen.machine_shape.name}) @ {chosen.endpoint}"
    )


if __name__ == "__main__":
    main()

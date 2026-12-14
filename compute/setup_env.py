# /// script
# requires-python = ">=3.11"
# dependencies = ["python-dotenv==1.2.4"]
# ///

import sys
import warnings
from getpass import GetPassWarning, getpass
from pathlib import Path

from dotenv import set_key

FIELDS = {
    "W&B": ("WANDB_ENTITY", "WANDB_PROJECT", "WANDB_API_KEY"),
    "Supabase": ("SUPABASE_DB_URL", "PGSSLROOTCERT"),
    "Cloudflare R2": ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"),
    "Modal": ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"),
}


def main() -> None:
    if not sys.stdin.isatty():
        raise SystemExit("Run make secrets in an interactive terminal.")
    warnings.simplefilter("error", GetPassWarning)
    path = Path(".env")
    if path.is_symlink():
        raise SystemExit("Refusing to write through a .env symlink.")
    path.touch(mode=0o600, exist_ok=True)
    path.chmod(0o600)

    print(f"Saving to {path.resolve()} (plaintext, owner-only).")
    print(
        "Input is hidden. Enter skips or keeps a value. Each entry saves immediately."
    )
    print(
        "Use a Postgres URI for SUPABASE_DB_URL and a CA file path for PGSSLROOTCERT."
    )
    for service, keys in FIELDS.items():
        print(f"\n{service}")
        for key in keys:
            value = getpass(f"{key}: ")
            if value:
                set_key(path, key, value)
    print("Done. No credentials were sent to any service.")


if __name__ == "__main__":
    main()

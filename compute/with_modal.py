"""Start the isolated Modal client with credentials from this checkout only."""

import os
import sys
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("check", "launch"):
        raise SystemExit("Usage: python compute/with_modal.py check|launch")
    action = sys.argv[1]

    values = dotenv_values(ROOT / ".env", interpolate=False)

    def required(key: str) -> str:
        value = values.get(key)
        if not value or not value.strip():
            raise SystemExit(f"Missing {key} in repo .env. Run make secrets.")
        return value.strip()

    allowed = ("PATH", "HOME", "USER", "LANG", "TERM")
    env = {key: os.environ[key] for key in allowed if key in os.environ}
    env.update(
        MODAL_CONFIG_PATH=os.devnull,
        NEOCOMPUTE_CONFIG=os.devnull,
        MODAL_TOKEN_ID=required("MODAL_TOKEN_ID"),
        MODAL_TOKEN_SECRET=required("MODAL_TOKEN_SECRET"),
    )
    if "EVAL_LAB_PROFILE" in os.environ:
        env["EVAL_LAB_PROFILE"] = os.environ["EVAL_LAB_PROFILE"]
    if action == "launch":
        if os.environ.get("CREDITS_CONFIRMED") != "yes":
            raise SystemExit("Set CREDITS_CONFIRMED=yes to launch.")
        env["CREDITS_CONFIRMED"] = "yes"
        for key in (
            "EVAL_LAB_STORE",
            "EVAL_LAB_RESTORE",
            "EVAL_LAB_VARIANT",
            "EVAL_LAB_WANDB",
            "EVAL_LAB_SUPABASE",
        ):
            if key in os.environ:
                env[key] = os.environ[key]
        for key in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
            env[key] = required(key)
        if env.get("EVAL_LAB_WANDB") == "1":
            env["WANDB_API_KEY"] = required("WANDB_API_KEY")
            env["WANDB_ENTITY"] = required("WANDB_ENTITY")
            if project := values.get("WANDB_PROJECT"):
                env["WANDB_PROJECT"] = project
        if env.get("EVAL_LAB_SUPABASE") == "1":
            env["SUPABASE_DB_URL"] = required("SUPABASE_DB_URL")
            env["PGSSLROOTCERT"] = required("PGSSLROOTCERT")

    script = ROOT / "compute/submit_modal.py"
    os.execve(sys.executable, [sys.executable, "-I", str(script), action], env)


if __name__ == "__main__":
    main()

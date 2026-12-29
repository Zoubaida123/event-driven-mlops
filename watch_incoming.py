import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INCOMING_DIR = ROOT / "data" / "incoming"
STATE_FILE = ROOT / "data" / ".watcher_state.json"
COMPOSE_FILE = ROOT / "airflow" / "docker-compose.yaml"

POLL_SECONDS = 5
STABLE_SECONDS = 10
DAG_ID = "event_driven_mlops"


def load_state():
    if STATE_FILE.exists():
        return set(json.loads(STATE_FILE.read_text(encoding="utf-8")))
    return set()


def save_state(triggered):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = STATE_FILE.with_suffix(".tmp")
    temp.write_text(
        json.dumps(sorted(triggered), indent=2),
        encoding="utf-8",
    )
    temp.replace(STATE_FILE)


def trigger_dag():
    command = [
        "docker", "compose",
        "-f", str(COMPOSE_FILE),
        "exec", "-T",
        "airflow-scheduler",
        "airflow", "dags", "trigger", DAG_ID,
    ]

    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout)

    print(result.stdout.strip())


def main():
    INCOMING_DIR.mkdir(parents=True, exist_ok=True)

    triggered = load_state()
    observations = {}

    print(f"Surveillance de : {INCOMING_DIR}")
    print("En attente de nouveaux fichiers Parquet...")

    while True:
        now = time.monotonic()
        current_files = list(
            INCOMING_DIR.glob("yellow_tripdata_????-??.parquet")
        )

        for file in current_files:
            try:
                stat = file.stat()
                signature = f"{file.name}|{stat.st_size}|{stat.st_mtime_ns}"

                if signature in triggered:
                    continue

                previous = observations.get(file.name)

                if previous and previous["signature"] == signature:
                    if now - previous["since"] >= STABLE_SECONDS:
                        print(f"Nouveau fichier prêt : {file.name}")

                        try:
                            trigger_dag()
                            triggered.add(signature)
                            save_state(triggered)
                            observations.pop(file.name, None)
                            print("DAG déclenché avec succès.")
                        except Exception as error:
                            print(f"Échec du déclenchement : {error}")
                else:
                    observations[file.name] = {
                        "signature": signature,
                        "since": now,
                    }

            except FileNotFoundError:
                continue

        existing_names = {file.name for file in current_files}
        observations = {
            name: value
            for name, value in observations.items()
            if name in existing_names
        }

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nSurveillance arrêtée.")

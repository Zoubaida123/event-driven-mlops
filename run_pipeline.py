
import subprocess
import sys
import argparse


def run_step(script_name, args=None):

    command = [sys.executable, script_name]

    if args:
        command.extend(args)

    print(f"\n========== RUNNING {' '.join(command)} ==========")

    result = subprocess.run(command)

    if result.returncode != 0:
        print(f"\nPIPELINE STOPPED: {script_name} failed.")
        sys.exit(result.returncode)


def main():

    parser = argparse.ArgumentParser(
        description="Event-driven MLOps pipeline"
    )

    parser.add_argument(
        "--reference",
        default="2026-01",
        help="Reference month"
    )

    parser.add_argument(
        "--current",
        default="2026-02",
        help="New data month"
    )

    args = parser.parse_args()

    print("\n======================================")
    print("       EVENT-DRIVEN MLOPS PIPELINE")
    print("======================================")

    # STEP 1: Validate new data
    run_step(
        "validate_data.py",
        ["--month", args.current]
    )

    # STEP 2: Prepare features
    run_step(
        "prepare_features.py",
        ["--month", args.current]
    )

    # STEP 3: Detect data drift
    print("\n========== DRIFT DETECTION ==========")

    from detect_drift import detect_drift

    drift_detected = detect_drift(
        reference_month=args.reference,
        current_month=args.current
    )

    # STEP 4: Conditional retraining
    if not drift_detected:

        print("\n======================================")
        print("         PIPELINE COMPLETED")
        print("======================================")
        print("No significant drift detected.")
        print("Retraining skipped.")
        print("Current Champion retained.")

        return

    # STEP 5: Train Challenger
    print("\nDRIFT DETECTED: Starting retraining...")

    run_step("train_challenger.py")

    # STEP 6: Compare Champion and Challenger
    run_step("compare_models.py")

    print("\n======================================")
    print("         PIPELINE COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()

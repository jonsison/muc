import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classes.experiment_protocol import build_magnetic_pulse_protocol


def main() -> None:
    output_path = PROJECT_ROOT / "action_data" / "residual_protocols" / "magnetic_pulse_x_24h.xlsx"
    build_magnetic_pulse_protocol().write_workbook(output_path)
    print("magnetic pulse protocol generated: {}".format(output_path))


if __name__ == "__main__":
    main()

"""Monthly precipitation climatology (mm/day) for the selected NeuralGCM system."""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
from seasonal_evaluation_utils import (climatology_arguments, calculate_ngcm_climatology,
                                       member_limit)


def main():
    args = climatology_arguments(__doc__, precipitation=True)
    calculate_ngcm_climatology(
        args.forcing, args.data_root, precipitation=True,
        member_count=member_limit(args), output_dir=args.output_dir,
        years=list(range(args.year_start, args.year_end + 1)),
        raw_units=args.forecast_precip_units,
    )


if __name__ == '__main__':
    main()

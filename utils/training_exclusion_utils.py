"""Opt-in NeuralGCM training-year sensitivity runs; ordinary outputs stay unchanged."""
# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
import json
from pathlib import Path
from types import SimpleNamespace

EXCLUDE_START = 2001
EXCLUDE_END = 2018
EXCLUSION_TAG = '_exclude2001-2018'
EXCLUSION_DIRECTORY = 'exclude_ngcm_training_2001-2018'


def add_training_exclusion_option(parser):
    parser.add_argument('--exclude-ngcm-training', '--exclude_ngcm_training',
                        dest='exclude_ngcm_training', action='store_true', default=False,
                        help='Exclude initialization years 2001–2018 before evaluation/fitting; write separate sensitivity outputs (default: false).')


def evaluation_years(args, minimum=1):
    years = [year for year in range(args.year_start, args.year_end + 1)
             if not (getattr(args, 'exclude_ngcm_training', False)
                     and EXCLUDE_START <= year <= EXCLUDE_END)]
    if len(years) < minimum:
        raise ValueError(f'At least {minimum} retained evaluation years are required; got {len(years)} after training-period selection')
    return years


def validate_evaluation_years(args, parser, minimum=1):
    try:
        return evaluation_years(args, minimum)
    except ValueError as error:
        parser.error(str(error))


def exclusion_suffix(args):
    return EXCLUSION_TAG if getattr(args, 'exclude_ngcm_training', False) else ''


def exclusion_directory(directory, args):
    directory = Path(directory)
    return directory / EXCLUSION_DIRECTORY if getattr(args, 'exclude_ngcm_training', False) else directory


def exclusion_metadata(args, years):
    if not getattr(args, 'exclude_ngcm_training', False):
        return {}
    years = [int(year) for year in years]
    return dict(exclude_ngcm_training=1,
                sensitivity_test='exclude NeuralGCM training period',
                excluded_output_years=f'{EXCLUDE_START}-{EXCLUDE_END}',
                included_output_years=json.dumps(years), number_of_common_years=len(years),
                training_exclusion_year_definition='initialization year; DJF labels December')


def writer_exclusion_metadata(enabled, years):
    return exclusion_metadata(SimpleNamespace(exclude_ngcm_training=enabled), years)


def write_metric(value, path, exclude_ngcm_training=False, **kwargs):
    """Protect sensitivity products just as the reference exclusion script does."""
    path = Path(path)
    if exclude_ngcm_training and path.exists():
        raise FileExistsError(f'Refusing to overwrite sensitivity output: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    value.to_netcdf(path, **kwargs)

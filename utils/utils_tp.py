# Resolve shared modules independently of the launch working directory.
import sys as _sys
from pathlib import Path as _Path
_repo = next(p for p in _Path(__file__).resolve().parents if (p / "project_config.py").is_file())
_sys.path[:0] = [str(_repo), str(_repo / "utils"), str(_repo / "evaluation"), str(_repo / "processing" / "anomalies")]
from project_config import PROJECT_ROOT, DATA_DIRECTORY
def get_month_days(year, month):
    """Return number of days in a month, accounting for leap years."""
    if month == 2:
        if (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0):
            return 29
        else:
            return 28
    elif month in [4, 6, 9, 11]:
        return 30
    else:
        return 31


def precip_mean_to_monthly_total(x):
    # x: mm/day or m/day (NGCM and GPCP)
    days_in_month = x.time.dt.days_in_month.values
    # years = x['time.year'].values
    # months = x['time.month'].values
    # days_in_month = [get_month_days(years[i], months[i]) for i in range(len(years))]
    
    for i in range(len(days_in_month)):
        if 'member' in x.dims:
            assert x.shape[1]==len(days_in_month)
            x[:, i] *= days_in_month[i] # mm/day to mm/month
        else:
            assert x.shape[0]==len(days_in_month)
            x[i] *= days_in_month[i] # mm/day to mm/month
    return x


def precip_rate_to_monthly_total(x, days_in_month=None):
    # input: Time-mean total precipitation rate in m/s (ECMWF)
    # target: monthly total precipitation in mm/month

    # years = x.time.dt.year.values
    # months = x.time.dt.month.values
    if days_in_month is None:
        days_in_month = x.time.dt.days_in_month.values
    # print(years)
    # days_in_month = [get_month_days(years[i], months[i]) for i in range(len(years))]
    # print(days_in_month)
    for i in range(len(days_in_month)):
        if 'number' in x.dims:
            assert x.shape[1]==len(days_in_month)
            x[:, i] *= (days_in_month[i] * 86400 * 1000)  
        else:
            assert x.shape[0]==len(days_in_month)
            x[i] *= (days_in_month[i] * 86400 * 1000)  
    x.name = 'tp'
    return x
    

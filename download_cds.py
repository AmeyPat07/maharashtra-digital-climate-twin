import os, time, calendar, threading, cdsapi
from concurrent.futures import ThreadPoolExecutor, as_completed

OUT = 'cds_files'
os.makedirs(OUT, exist_ok=True)

KINDS = {
    'sl': ('derived-era5-single-levels-daily-statistics',
           ['convective_available_potential_energy', 'total_column_water_vapour'], None),
    'uv': ('derived-era5-pressure-levels-daily-statistics',
           ['u_component_of_wind', 'v_component_of_wind'], ['850']),
    'rh': ('derived-era5-pressure-levels-daily-statistics',
           ['relative_humidity'], ['850']),
}

jobs = [(y, m, k) for y in range(2000, 2027) for m in range(1, 13)
        if (y, m) <= (2026, 9) for k in KINDS]
todo = [j for j in jobs if not os.path.exists(f'{OUT}/{j[0]}{j[1]:02d}_{j[2]}.dl')]
print(f'{len(jobs)} requests total, {len(todo)} still to download')

lock, done, t_start = threading.Lock(), [0], time.time()

def run(job):
    y, m, k = job
    ds, var, pl = KINDS[k]
    nd = calendar.monthrange(y, m)[1]
    if (y, m) == (2026, 9): nd = 24
    req = dict(product_type='reanalysis', variable=var, year=str(y), month=f'{m:02d}',
               day=[f'{d:02d}' for d in range(1, nd + 1)], daily_statistic='daily_mean',
               time_zone='utc+00:00', frequency='6_hourly', area=[25, 68, 12, 84],
               format='netcdf')
    if pl: req['pressure_level'] = pl
    final, tmp = f'{OUT}/{y}{m:02d}_{k}.dl', f'{OUT}/{y}{m:02d}_{k}.part'
    err = None
    for attempt in range(10):
        try:
            cdsapi.Client(quiet=True).retrieve(ds, req, tmp)
            os.replace(tmp, final)
            with lock:
                done[0] += 1
                el = time.time() - t_start
                eta = el / done[0] * (len(todo) - done[0]) / 60
                print(f'{done[0]}/{len(todo)} ({100*done[0]/len(todo):.1f}%)  {y}-{m:02d} {k}  '
                      f'elapsed {el/60:.0f} min, ~{eta:.0f} min left', flush=True)
            return job, None
        except Exception as e:
            err = str(e)[:150]; time.sleep(60 * (attempt + 1))
    return job, err

failed = []
with ThreadPoolExecutor(max_workers=3) as ex:
    for f in as_completed([ex.submit(run, j) for j in todo]):
        job, err = f.result()
        if err: failed.append((job, err))

left = [j for j in jobs if not os.path.exists(f'{OUT}/{j[0]}{j[1]:02d}_{j[2]}.dl')]
print(f'\nFinished. Missing files: {len(left)}')
for job, err in failed[:10]: print(job, '->', err)

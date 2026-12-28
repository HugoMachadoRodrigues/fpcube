# fpcube: the Florida Pasture Cube

[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24542303.svg)](https://doi.org/10.5281/zenodo.24542303)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24702238.svg)](https://doi.org/10.5281/zenodo.24702238)
[![Tests](https://github.com/HugoMachadoRodrigues/fpcube/actions/workflows/tests.yml/badge.svg)](https://github.com/HugoMachadoRodrigues/fpcube/actions/workflows/tests.yml)

`fpcube` builds, validates and documents the **Florida Pasture Cube**, a field-level data set of Florida grazing
lands. It covers 62,847 persistent pasture fields (0.98 Mha) with a 5-day time series from January 2016 to October
2026 (791 periods):

- **Optical:** HLS v2.0 reflectance and indices (NDVI, EVI, NDMI, MNDWI, NBR), with observation counts and a
  gap-filling flag.
- **Radar:** Sentinel-1 VV and VH backscatter.
- **Weather:** PRISM daily weather aggregated to 5 days.
- **Field attributes:** gNATSGO soil, 3DEP terrain (slope, TWI, HAND) and C-CAP wetland context.
- **Labels:** US Drought Monitor (county-week), NASS pasture condition (state-week), hurricane tracks and landfalls.
- **Benchmark:** three tasks with fixed splits and baseline results.

Per-acquisition long tables keep the quality information of every value, so every composite can be traced to the
observations it came from.

![The Florida Pasture Cube: one value per field, 5-day period and variable. A row of the cube is one field's time
series and a column is a statewide map.](assets/readme/cube.png)

The 5-day composites are distributed twice: as a Zarr store (`cube.zarr`, field × time) and as one Parquet file
per year (`composites/composites_YYYY.parquet`, one row per field and period, one column per variable). In R, use
the companion package [fpcubeR](https://github.com/HugoMachadoRodrigues/fpcubeR). It downloads the data, reads
fields, composites, observations and labels, and adds drought classes, anomalies and plots.

| | |
|---|---|
| Data (v1.3.1) | Zenodo, [10.5281/zenodo.24702238](https://doi.org/10.5281/zenodo.24702238) (CC BY 4.0); all versions: [10.5281/zenodo.24542430](https://doi.org/10.5281/zenodo.24542430) |
| Code | this repository (MIT); archived on Zenodo with each release: [10.5281/zenodo.24542303](https://doi.org/10.5281/zenodo.24542303) (resolves to the latest version) |
| Datasheet | `DATASHEET.md` in the data record |

## How it is built

Each source is reduced to one record per field and acquisition, screened, and composited on a common 5-day calendar
that starts on 1 January 2016. Static layers become field attributes, and labels keep their own unit and date. The
release files then feed the technical validation and the benchmark.

![Processing chain: one lane per source, from the public archives to the release files, the validation, the
benchmark and Zenodo.](assets/readme/workflow.png)

## Fields

Fields are connected parts of persistent pasture inside one tax parcel, at least 2 ha:

- **Tier A:** fields on parcels coded as grazing land.
- **Tier B:** fields on other parcels, kept only when they were mapped as pasture in nearly every year.
- **Tier C (from v1.3):** open pasture taken from the official land-use maps of Florida's water management districts
  (FLUCCS) that the Cropland Data Layer maps as woody or wetland. It must be grassland or cropland in ESA WorldCover
  2021.

For a conservative set of grazing fields use tier A.

![Fields of the Florida Pasture Cube by tier, the distribution of field size, and the fields around the Range Cattle
Research and Education Center at Ona.](assets/readme/fields_map.png)

<details>
<summary>How the fields are delineated, step by step, and where the area goes</summary>

![Field delineation in a 5 km window (years of pasture in the CDL, persistent pasture, tax parcels, fields by tier)
and the area accounting from 1 615 kha of persistent pasture to 979 kha of fields.](assets/readme/delineation.png)

</details>

Only the land-use code and the agricultural-exemption flag of the public parcel roll are kept. Owner names and
addresses are never downloaded, and parcel identifiers are not distributed.

## Reading the data

The release is a set of linked tables. `field_id` (and its integer form `fid`) identifies a field in every file,
`county_fips` joins the county drought maps, and the benchmark samples point to rows of `fields.parquet` and periods of
`cube.zarr`. The last line of each box names the R and Python functions that read the file.

![The release as linked tables: each file with its key columns and main columns, the keys that join them and the
functions that read them.](assets/readme/data_model.png)

### With `fpcube.read`

`fpcube.read` reads a release folder, or the files downloaded from Zenodo laid out the same way, into pandas and
geopandas. It has the same functions and defaults as the R package.

```python
from fpcube import read

d = "data/release/v1.3"
f = read.fields(d, tier="A", county="Hardee")                     # GeoDataFrame, EPSG:5070
x = read.composites(d, fields=f, vars=["ndvi", "vv_db", "ppt_sum"], years=[2022])
x = read.add_drought(d, x)                                       # county drought class of each period
a = read.anomaly(read.composites(d, fields=f, vars=["ndvi"]), "ndvi", ref_years=range(2016, 2023))
o = read.observations(d, "optical", fields=f, years=[2022])     # per-acquisition HLS records (qa_use)
u = read.labels(d, "usdm")                                       # usdm, nass, tracks, landfalls
read.variables(d)                                                # units and description of every variable
l = read.lineage(d, parents="FPC057124")                         # version 1.0 field FPC057124, split in two
read.validation(d)                                               # lists the validation tables
w = read.validation(d, "worldcover_by_field", fields=f)          # ESA WorldCover share of each field
read.benchmark(d)                                                # lists the benchmark samples and results
s = read.benchmark(d, "task1_samples", fields=f)                 # NDVI forecast samples, dates and split
```

![Two example fields, 2021 to 2026: NDVI, Sentinel-1 backscatter, 5-day rainfall and the county drought
class.](assets/readme/field_series.png)

`read.composites()` sets the optical values of gap-filled periods (`n_optical_obs == 0`) to NaN unless you pass
`observed_only=False`. `read.benchmark(d, "task1_samples")` keeps the positions of each sample in `cube.zarr`
(`f`, `t`, `h`) and adds the field identifier, the issue date, the horizon and the target period. The lineage,
validation and benchmark readers need version 1.3.2 or later.

### With xarray

The examples assume the Zenodo files are in the folder you work in, or a rebuilt release in `data/release/v1.3/`.
The cube opens directly from the zip:

```python
import geopandas as gpd
import xarray as xr
import zarr

cube = xr.open_zarr(zarr.storage.ZipStore("cube.zarr.zip", mode="r"))   # dims: field x time
fields = gpd.read_parquet("fields.parquet")                             # one row per field, EPSG:5070

ndvi = cube.ndvi.sel(field="FPC000123")
observed = ndvi.where(cube.n_optical_obs.sel(field="FPC000123") > 0)     # drop gap-filled values
```

Gap-filled optical values are interpolated towards the next observation. Do not use them as inputs to a forecast or
any other analysis that must be causal. The benchmark removes them with `fpcube.benchmark.tasks.observed_only`.

To recover the release layout, put the `composites_YYYY.parquet` files in a folder `composites/` and unzip every
zip in one folder (`unzip cube.zarr.zip -d cube.zarr`, the others as they
are). Then `shasum -a 256 -c SHA256SUMS` checks every file, and `stac/catalog.json` describes them.

## Installation

```bash
uv venv --python 3.12
uv pip install -e .            # or: pip install -e .
pip install -e ".[test]" && pytest tests
```

## Rebuilding the data set

```bash
fpcube cdl && fpcube parcels && fpcube fields && fpcube parcels-all && fpcube fields
fpcube static && fpcube prism && fpcube labels         # NASS needs a free API key in FPCUBE_NASS_KEY
fpcube optical && fpcube radar                        # takes days; resumable
fpcube cube && fpcube benchmark && fpcube release
```

`scripts/pipeline.sh` runs the extraction steps unattended. It restarts any step that fails or stalls, then runs the
downstream steps in order.

Data are written to `$FPCUBE_DATA` (default `data/`) and temporary files to `$FPCUBE_TMP` (default: the system
temporary folder). HLS before 2020 is read from NASA LP DAAC and needs an Earthdata login in `~/.netrc`. All other
sources are public: Microsoft Planetary Computer, PRISM, CropScape, the Florida parcel roll, USDM, NASS and NHC.

### Field versions

Field versions are selected with `FPCUBE_FIELDS`. Each version reuses the observations of the fields it shares with
earlier versions, and `lineage.parquet` links every field identifier to v1.0.

| Version | What it does | How to build it |
|---|---|---|
| v1.0 | the build above | — |
| v1.1 | re-delineation into connected parts with a woody wetland screen; identifiers stay stable | `python -m fpcube.fields v1.1` |
| v1.2 | selection of the v1.1 fields: no land-use change, and tier B only with pasture in ≥ 9.5 of 10 CDL years | `python -m fpcube.fields v1.2` |
| v1.3 | v1.2 plus tier C; only tier C is extracted again | `python -m fpcube.fields v1.3` |

v1.3 needs `python -m fpcube.sources.fluccs` and `python -m fpcube.sources.worldcover` first.

After any version, run these with the same `FPCUBE_FIELDS`: `fpcube cube`, `python -m fpcube.validation <version>`,
`python -m fpcube.benchmark.run --release <version>`, `python -m fpcube.composites <version>` (the yearly Parquet
composites) and `python -m fpcube.release <version>`. Add `--deposit` to the last command to build the files for
Zenodo.

PRISM values become stable about six months after the date. To refresh the provisional months, delete the latest
yearly PRISM files under `data/raw/prism/`, then run `fpcube prism`, `fpcube cube` and the validation again.

## Validation

`python -m fpcube.validation <version>` writes the validation tables and text:

- area accounting of the delineation;
- agreement of tiers A and B with the official FLUCCS land use and with ESA WorldCover 2021;
- observation density and quality by tier and field size;
- physical consistency: rainfall, the 2018 freeze, Hurricane Ian and NASS pasture condition.

Tier C was selected with FLUCCS and WorldCover, so these two sources cannot validate it. Its agreement with them is
reported as holding by construction.

`scripts/audit/` holds audits of the per-pixel indices and of the cube, static and label tables.

## Benchmark

| Task | Input | Target | Split |
|---|---|---|---|
| 1 Greenness forecast | 60 days of observed composites + static attributes | observed NDVI at +15/30/45/60 days | years 2016–22 / 23–24 / 25–26, plus held-out counties |
| 2 Event exposure | ±30 days of observed composites around an event | exposed or not (hurricane, extreme rain, freeze, drought onset) | leave one event out; leave one event type out |
| 3 County drought | fields of a county, 30 days ending before the map date | change of the USDM class four weeks ahead | years, plus held-out counties |

Run it with `python -m fpcube.benchmark.run task1 task2 task3`. Task 1 takes about 30 min on an M1 Max.

All models of a task are scored on the same samples. Intervals come from a two-way cluster bootstrap over counties
and dates in Tasks 1 and 3, and from resampling events in Task 2.

![Design of the three benchmark tasks on real examples, and the splits they share.](assets/readme/benchmark_design.png)

<details>
<summary>Baseline results</summary>

![Benchmark results: NDVI forecast error and skill by lead time, event detection per event type, and county drought
class changes.](assets/readme/benchmark_results.png)

</details>

## Figures

`scripts/paper/draw.py` draws the 20 figures of the paper by number, from a rebuilt release folder:

```bash
export FPCUBE_FIELDS=v1.3
python scripts/paper/prepare.py          # aggregates, compared with validation/summary.json
python scripts/paper/chips.py            # satellite images of Fig. 1 (Earthdata login)
python scripts/paper/draw.py             # all figures, or by number: draw.py 1 13 20
```

| Figures | Content | Drawn by |
|---|---|---|
| 1, 5, 10–14 | satellite images, setting, land use, coverage, seasons, the decade, physical consistency | `scripts/paper/data_figures.py` |
| 2 | overview of the study | `scripts/paper/workflow_figure.py` |
| 3, 8, 9 | delineation, release tables, benchmark design | `scripts/diagrams.py` |
| 4, 6, 7 | fields, cube, two example fields | `scripts/figures.py` |
| 15–20 | Hurricane Ian, the 2018 freeze, Tasks 1 to 3, synthesis | `scripts/paper/result_figures.py` |

The files go to `$FPCUBE_FIG_OUT` (default `manuscript/figures/`). Besides the release, the figures read the county
boundaries and hurricane labels in `data/raw/`; Fig. 1 reads the scene list of `fpcube optical`; Fig. 3 reads the CDL,
the parcels and the delineation statistics; and Figs. 11, 15 and 17 to 20 read the tables written by the scripts in
`scripts/revision/`.

`scripts/figures.py` and `scripts/diagrams.py` also draw the figures of this README, and
`python scripts/diagrams.py readme` copies them to `assets/readme/`.

## Reproducibility

Every validation and benchmark file records the git commit and a content hash of the code (`fpcube.provenance`).
Release v1.3 was produced by commit `db2b57d`, with code hash `1a5eb14ada85067b`.

## Citation

Cite the data set as: Rodrigues, H. (2026). Florida Pasture Cube v1.3.1: field-level time series of persistent pasture
fields in Florida, 2016-2026 [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24702238. Cite this code through the
DOI of the release you used (see `CITATION.cff`).

## Licence

Code: MIT. Data: CC BY 4.0. The data set contains modified Copernicus Sentinel data (2016–2026); the attributions of
all sources are listed in `DATASHEET.md`. The sources are public data whose providers ask for
attribution where stated; the Florida land-use and parcel services state no formal licence. Three credits that the
datasheet deposited with v1.3 omits, and that the v1.3.1 datasheet includes:

- Sentinel-1 RTC: radiometric terrain correction by Catalyst, distributed by the Microsoft Planetary Computer
  (CC BY 4.0).
- Official land use (tier C and the validation table): Statewide Land Use FLUCCS, from the land-use maps of the five
  Florida water management districts and the Florida Department of Environmental Protection, compiled by the
  University of Florida GeoPlan Center.
- U.S. Drought Monitor: data courtesy of NDMC, via https://droughtmonitor.unl.edu; jointly produced by the National
  Drought Mitigation Center at the University of Nebraska-Lincoln, USDA, NOAA and NASA.

Field boundaries derive from the statewide parcel data of Florida's county property appraisers, compiled by the
Florida Department of Revenue Property Tax Oversight program.

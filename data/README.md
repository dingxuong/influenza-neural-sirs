# Data acquisition and local input layout

No third-party raw data, processed data, example observations, saved predictions or checkpoints are distributed with this code. The links below were checked on 21 October 2026. They are official access routes; they are not a promise that the provider's current export is byte-identical to the historical study snapshot. Access and use are governed by each provider's terms, not this repository's MIT licence.

## Official sources

| Input | Provider and access route | Selection / preparation |
| --- | --- | --- |
| Weekly ILI and laboratory influenza surveillance | [Department of Health, Flu Express dataset](https://data.gov.hk/en-data/dataset/hk-dh-chpsebcddr-flu-express); [resource details](https://data.gov.hk/en-data/dataset/hk-dh-chpsebcddr-flu-express/resource/dc0ce71c-4982-4936-a107-58d8e11c2e44); [data dictionary](https://www.chp.gov.hk/files/pdf/flux_spec_en.pdf) | Obtain historical weekly records and retain the original definitions of the ILI denominator and laboratory proportions. The code consumes the columns listed below; the upstream derivation of the saved type-proportion columns still needs final provenance confirmation. |
| Daily mean temperature | [HKO daily temperature dataset](https://data.gov.hk/en-data/dataset/hk-hko-rss-daily-temperature-info-hko); [HKO API documentation](https://data.weather.gov.hk/weatherAPI/doc/HKO_Open_Data_API_Documentation.pdf) | Hong Kong Observatory station (HKO), daily mean temperature, covering the exposure period. Select the all-years daily-mean resource or the documented CLMTEMP API. |
| Daily mean relative humidity | [HKO resource details](https://data.gov.hk/en-data/dataset/hk-hko-rss-daily-mean-relative-humidity/resource/c1f699d6-66d1-4723-9f7f-c0bb0685a76d) | Hong Kong Observatory station. Official resource: https://data.weather.gov.hk/weatherAPI/cis/csvfile/HKO/ALL/daily_HKO_RH_ALL.csv |
| Daily mean UV index | [HKO King's Park resource details](https://data.gov.hk/en-data/dataset/hk-hko-rss-daily-maximum-mean-uv-index/resource/add9e08e-948c-436f-999a-733a424d2464) | King's Park daily **mean**, not daily maximum, UV index. Official resource: https://data.weather.gov.hk/weatherAPI/cis/csvfile/KP/ALL/daily_KP_UV_ALL.csv |
| SO2, NO2, RSP and O3 | [EPD historical air-quality data](https://www.epd.gov.hk/epd/english/environmentinhk/air/data/air_data.html); [station data export](https://cd.epic.epd.gov.hk/EPICDI/air/station/?lang=en) | The archived raw file identifies Sham Shui Po (深水埗). Match station, dates, daily aggregation and units before preparing a compatible local export. A current portal route does not establish the exact historic export settings. |

Absolute humidity is computed from temperature and relative humidity by `calculate_absolute_humidity` in `src/SIRS_PINN_v2/data/daily_multiscale.py`; it is not downloaded as an independent provider series. The implementation converts temperature in degrees Celsius and relative humidity in percent to g/m³.

## Required local layout

Prepare these files locally in the format expected by the source parsers; do not upload them to the repository:

```text
raw-data/
  01_Raw_Meteorology/
    CLMTEMP_HKO_.csv
    daily_HKO_RH_ALL.csv
    daily_KP_UV_ALL.csv
    2014_2019air_daily.csv
    2023-2025air_daily.csv
  02_Raw_Influenza/
    flu_flux_data_raw.csv
```

The legacy file names form the parser interface and were not renamed merely for appearance. HKO parsers expect two metadata lines followed by year/month/day/value columns. The EPD parser expects eleven pre-header lines, a date column (`日期`, `Date` or `date`) in day-month-year format, and SO2/NO2/RSP/O3 columns. Weekly influenza input must contain `From`, `To`, `ILI_PMP`, `H1_proportion`, `H3_proportion` and `B_proportion`. Each From/To pair must span seven days. File naming alone does not convert an incompatible export or establish the type-proportion denominator.

The historical preprocessing function requires both the 2014–2019 and 2023–2025 air files and creates multi-period artifacts. The paper's primary training selects only the 309 eligible target weeks in 2014–2019; inclusion of the later file in the preprocessing interface is not a claim of later-period validation in this paper.

## Timing and transformations

- Target weeks: 1 February 2014 to 28 December 2019.
- First required environmental window: 29 December 2013 to 25 January 2014. Preserve and inspect missing-day/imputation records, including at the start of coverage.
- Weather windows run from target-week end minus 34 days through minus 7 days, inclusive. Weekly lag order is Wk−4, Wk−3, Wk−2, Wk−1.
- Model-variable order: Temp, AH, SO2, NO2, RSP, O3, UV_Index. Weekly-mean input shape for the primary fit is `(309, 4, 7)`.
- Target formula: `ILI_PMP * type_proportion / 1000`, using the unsmoothed columns.
- Bounded short internal gaps use the preprocessing rules in the code; longer missing periods use the recorded fitting-period climatological fallback. Inspect generated QC and scaler metadata rather than silently treating filled values as observed.
- Normalisation statistics belong to their corresponding fitted representation. Do not replace them with whole-dataset statistics from a different period or representation.

## Build and load

```text
python scripts/preprocess.py --raw-root /path/to/raw-data --output-dir /path/to/processed-data
```

The pipeline generates six required local files: daily CSV, weekly CSV, exposure-window NPZ, dataset manifest, QC summary and checksums. The historical `hard_rk4_interface_certification_raw_primary_v2.json` is an optional sidecar, not a required model input or part of the dataset identity. The loader explicitly permits this sidecar when present; users do not need to recreate or invent it. The exact original surveillance export and upstream type-proportion construction still need final provenance confirmation.

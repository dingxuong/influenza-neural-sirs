# Data acquisition and local input layout

No third-party raw data, processed data, example observations, saved predictions or checkpoints are distributed with this code. The study-period values were checked against provider exports on 16 December 2026. Archives can change. Record the retrieval date and check the numerical input hashes before comparing fits. Access and use are governed by each provider's terms, not this repository's MIT licence.

## Five files for the 2014–2019 sensitivity analyses

Save the following provider files together in a local directory. Keep the raw files and generated observation arrays outside the repository. The [refit guide](../revision/REFIT.md) explains how to run the study-period analysis from these files.

| Local filename | Selection |
| --- | --- |
| flux_data.csv | [Flu Express CSV](https://www.chp.gov.hk/files/misc/flux_data.csv). Keep the weekly rows ending in 2014–2019, including the four weeks used to align the study. The script also accepts the full file. |
| temp.csv | [HKO mean temperature](https://data.weather.gov.hk/weatherAPI/opendata/opendata.php?dataType=CLMTEMP&station=HKO&lang=en&format=csv). Hong Kong Observatory, °C. |
| rh.csv | [HKO relative humidity](https://data.weather.gov.hk/weatherAPI/cis/csvfile/HKO/ALL/daily_HKO_RH_ALL.csv). Daily mean, percent. |
| uv.csv | [King’s Park UV](https://data.weather.gov.hk/weatherAPI/cis/csvfile/KP/ALL/daily_KP_UV_ALL.csv). Mean UV index from 07:00 to 18:00. |
| air.csv | [EPD download](https://cd.epic.epd.gov.hk/EPICDI/air/parameter/). Select Download, Sham Shui Po, Daily Mean, 2013/12/29 through 2019/12/28 inclusive, and Download CSV (By Station). Select sulphur dioxide, nitrogen dioxide, respirable suspended particulates and ozone. Keep the 11 introductory lines. |

The four pollutants are in µg/m³. The historical export contained 2,191 dates, with 16 missing SO₂ values, 14 missing NO₂ values, 63 missing RSP values and 17 missing O₃ values. Retain these as missing on input. A CO column in the old export is unused. The study-period script accepts the archived Chinese header and the English DATE header. The final target date is 28 December 2019. Its last environmental week ends on 21 December.

For each type, multiply ILI consultations per 1,000 consultations at sentinel private medical practices by the corresponding laboratory proportion, then divide by 1,000. The denominator of each laboratory proportion is all respiratory specimens tested. Use the published H1_proportion, H3_proportion and B_proportion fields directly. Normalising by the sum of the three positive counts would change the target. See the [CHP dictionary](https://www.chp.gov.hk/files/pdf/flux_spec_en.pdf).

The 309 rows used for modelling matched across ILI_PMP and the three type proportions. The daily temperature, relative humidity, UV and four pollution series matched on all 2,191 dates, including missingness. These checks concern the selected fields and dates. Other fields, file labels and newer observations may differ.

## Official sources

| Input | Provider and access route | Selection / preparation |
| --- | --- | --- |
| Weekly ILI and laboratory influenza surveillance | [Department of Health, Flu Express dataset](https://data.gov.hk/en-data/dataset/hk-dh-chpsebcddr-flu-express); [resource details](https://data.gov.hk/en-data/dataset/hk-dh-chpsebcddr-flu-express/resource/dc0ce71c-4982-4936-a107-58d8e11c2e44); [data dictionary](https://www.chp.gov.hk/files/pdf/flux_spec_en.pdf) | Use the four columns and their published units as specified above. |
| Daily mean temperature | [HKO daily temperature dataset](https://data.gov.hk/en-data/dataset/hk-hko-rss-daily-temperature-info-hko); [HKO API documentation](https://data.weather.gov.hk/weatherAPI/doc/HKO_Open_Data_API_Documentation.pdf) | Hong Kong Observatory station (HKO), daily mean temperature, covering the exposure period. Select the all-years daily-mean resource or the documented CLMTEMP API. |
| Daily mean relative humidity | [HKO resource details](https://data.gov.hk/en-data/dataset/hk-hko-rss-daily-mean-relative-humidity/resource/c1f699d6-66d1-4723-9f7f-c0bb0685a76d) | Hong Kong Observatory station. Official resource: https://data.weather.gov.hk/weatherAPI/cis/csvfile/HKO/ALL/daily_HKO_RH_ALL.csv |
| Daily mean UV index | [HKO King's Park resource details](https://data.gov.hk/en-data/dataset/hk-hko-rss-daily-maximum-mean-uv-index/resource/add9e08e-948c-436f-999a-733a424d2464) | King's Park daily **mean**, not daily maximum, UV index. Official resource: https://data.weather.gov.hk/weatherAPI/cis/csvfile/KP/ALL/daily_KP_UV_ALL.csv |
| SO2, NO2, RSP and O3 | [EPD historical air-quality data](https://www.epd.gov.hk/epd/english/environmentinhk/air/data/air_data.html); [station data export](https://cd.epic.epd.gov.hk/EPICDI/air/station/?lang=en) | Sham Shui Po (深水埗). The selected daily series were checked against a fresh by-station export. |

Absolute humidity is computed from temperature and relative humidity by `calculate_absolute_humidity` in `src/SIRS_PINN_v2/data/daily_multiscale.py`; it is not downloaded as an independent provider series. The implementation converts temperature in degrees Celsius and relative humidity in percent to g/m³.

## Legacy preprocessing layout

This section applies only to the original multi-period preprocessing command. The five-file workflow above needs no observations after 2019. For the legacy parser convert an uppercase DATE header to Date.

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

The pipeline generates six required local files: daily CSV, weekly CSV, exposure-window NPZ, dataset manifest, QC summary and checksums. The historical `hard_rk4_interface_certification_raw_primary_v2.json` is an optional sidecar, not a required model input or part of the dataset identity. The loader explicitly permits this sidecar when present; users do not need to recreate or invent it. The check above establishes agreement on the study inputs. The original acquisition date is unknown.

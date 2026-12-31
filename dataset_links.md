## Dataset used by existing manuscript results

The bundled data/synthetic_dataset.npz contains the original 576 artificial images. It is the only dataset used for the numerical figures R01–R13. [Separate download](https://chatgpt.com/api/library/files/libfile_7274324ce4248191b2266a73d223dc6a/download).

## Public benchmark download sources (not evaluated in the manuscript yet)

- PlantVillage publisher release: https://huggingface.co/datasets/mohanty/PlantVillage
- PlantVillage archive: https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/data.zip

# Data acquisition and provenance
These are public sources, not datasets downloaded or evaluated in this revision. Check access, licensing, version and data units before use.

| Dataset | Link | Use |
|---|---|---|
| PlantVillage (RGB color subset) | https://github.com/spMohanty/PlantVillage-Dataset | Primary classification, in-domain |
| Cropped PlantDoc | https://github.com/pratikkayal/PlantDoc-Dataset | External field-image classification; group by parent photo |
| PlantDoc detection | https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset | Bounding boxes, object detection |
| Maize subset | https://github.com/spMohanty/PlantVillage-Dataset | Corn_(maize) classes, not independent external data |
| AI Challenger 2018 | https://github.com/spytensor/plants_disease_detection | Third-party competition code/archive pointer; verify availability and original license; not a confirmed official download |
| Indian district crop statistics | https://data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0 | Crop/season/area/production, verify actual units |
| DES district APY | https://data.desagri.gov.in/website/crops-report-district-level-web | District-level cotton yield observations |
| Gujarat APY | https://data.gov.in/catalog/area-production-and-yield-major-crops-gujarat-state | Cross-check Gujarat figures |
| TCI/ICRISAT database | https://tci.cornell.edu/data/ | Historical Indian district agriculture |
| NASA POWER daily API | https://power.larc.nasa.gov/docs/services/api/temporal/daily/ | Weather covariates, with as-of dates |
| MODIS MOD13Q1 v6.1 | https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD13Q1 | NDVI/EVI with quality masking |

PlantVillage and PlantDoc do not supply district/year yield labels paired to these photographs. A joint forecasting test requires a separate field data collection with crop, field, date, yield and actual forecast-origin timestamps. Do not match unrelated pictures to a district total.

# Data

## Datasets

### Avazu CTR
- Source: Kaggle "Click-Through Rate Prediction" competition
- Download: `scripts/download_avazu.sh`
- Place in: `data/avazu/`
- Format: CSV with columns: id, click, hour, C1, banner_pos, site_id, site_domain, site_category, app_id, app_domain, app_category, device_id, device_ip, device_model, device_type, device_conn_type, C14-C21

### Criteo Display Ads
- Source: Kaggle "Display Advertising Challenge"
- Download: `scripts/download_criteo.sh`
- Place in: `data/criteo/`
- Format: TSV with 1 label + 13 numerical + 26 categorical features

## Usage
The data loaders in `src/data/` handle subsampling, train/val/test splitting, and feature preprocessing automatically.
Set `data.data_path` in `configs/config.yaml` to point to the raw data file.

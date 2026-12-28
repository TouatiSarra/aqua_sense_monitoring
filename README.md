# AquaSense: Deep Learning-Based Drinking Water Quality Monitoring

Academic proof of concept. A Denoising Autoencoder will learn normal patterns in
drinking-water sensor data and flag unusual ones through reconstruction error.

A detected anomaly does not mean the water is unsafe. This project does not
detect contamination or certify potability.

## Status

Project setup. No model or results yet.

## Dataset

GECCO 2018 Drinking Water Quality (Moritz et al.), CC BY 4.0:
<https://zenodo.org/records/3884398>

Place `1_gecco2018_water_quality.csv` in `data/raw/` (not tracked by Git).

## Installation (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[notebook]"
```

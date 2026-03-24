# IoT Intrusion Detection System

Multi-class classification on the CICIoT2023 dataset, wrapped in a streaming FastAPI deployment with Evidently AI drift monitoring.

## Dataset

[CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) — 33 attack categories across 7 attack families (DDoS, DoS, Reconnaissance, Web-based, Brute Force, Spoofing, Mirai) plus benign traffic.

## Primary metric

Macro-F1 (equal weight per class) with per-class recall and FPR on benign as secondary metrics.

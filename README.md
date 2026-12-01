# ⚡ SmartHomeEnergy — Real-Time Household Power Consumption Forecasting

An end-to-end **Big Data Lambda Architecture** platform for ingesting, storing, engineering features, and forecasting residential electricity consumption in real time with sub-second latency.

Built with **Apache Kafka 4.0.1 (KRaft)**, **Hadoop HDFS 3.3.6**, **Apache Spark 3.5.1 (MLlib & Structured Streaming)**, **MongoDB 7.0**, **Streamlit**, and **Docker Compose**.

![Dashboard Preview](docs/images/dashboard_preview.png)

---

## 📋 Table of Contents

- [Overview & Motivation](#-overview--motivation)
- [Big Data Characterization (5Vs)](#-big-data-characterization-5vs)
- [System Architecture](#-system-architecture)
- [Dataset & Feature Engineering](#-dataset--feature-engineering)
- [Modeling & Evaluation Results](#-modeling--evaluation-results)
- [Real-Time Streaming & Latency Budget](#-real-time-streaming--latency-budget)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Limitations & Future Work](#-limitations--future-work)

---

## 🎯 Overview & Motivation

Residential and tertiary buildings account for over 30% of global final energy consumption. Forecasting household electricity demand at **1-minute granularity** enables smart grids and connected homes to anticipate sudden appliance power spikes (e.g., kettles, induction cooktops, water heaters), optimize photovoltaic self-consumption, and implement peak-shaving strategies.

**SmartHomeEnergy** addresses this challenge through two complementary pipelines:
1. **Historical (Batch) Pipeline**: Cleans and transforms 47 months of historical smart-meter readings (~2.07M observations) stored in HDFS, engineers 22 temporal and electrical features, and trains a distributed **Random Forest Regressor** in Spark MLlib.
2. **Real-Time (Speed) Pipeline**: Streams simulated multi-sensor IoT telemetry into **Apache Kafka (KRaft mode)**, performs **cold-start seeded** sliding-window feature computation in **Spark Structured Streaming** (`deque(maxlen=1440)`), runs sub-second inference, persists predictions in **MongoDB**, and visualizes live vs. predicted demand in **Streamlit**.

---

## 📊 Big Data Characterization (5Vs)

| Dimension | Definition | Application in SmartHomeEnergy |
| :--- | :--- | :--- |
| **Volume** | Data scale generated and stored | Up to **78.8 TB/year** at 1 Hz across 10,000 homes (~864M msgs/day), requiring distributed storage in HDFS. |
| **Velocity** | Ingestion and processing speed | Continuous IoT telemetry stream via Kafka with an end-to-end latency SLA **< 1,000 ms** (achieved **463.9 ms**). |
| **Variety** | Diversity of sources and formats | Multi-sensor electrical readings (global power, voltage, current, 3 sub-meters) enriched with rolling & calendar features. |
| **Veracity** | Data quality and reliability | Handles missing `?` markers (`25,979` corrupted rows, `1.252%`), schema casting, and automated quality-check jobs. |
| **Value** | Actionable business insight | Accurate next-minute demand forecasts (**R² = 0.9376**) supporting smart-grid load balancing and energy optimization. |

---

## 🏗️ System Architecture

![Global Lambda Architecture](docs/images/lambda_architecture.png)

### Dual-Pipeline Flow

![Historical and Real-Time Pipelines](docs/images/pipelines_overview.png)

### Containerized Services (`docker-compose.yml`)

| Container | Image | Ports | Role |
| :--- | :--- | :--- | :--- |
| `smarthome-kafka` | `apache/kafka:4.0.1` | `9092` | High-throughput streaming ingestion in **KRaft mode** (no ZooKeeper) on topic `smart-home-energy`. |
| `smarthome-namenode` | `apache/hadoop:3.3.6` | `9870`, `9000` | HDFS master node managing namespace metadata and linking batch artifacts to streaming. |
| `smarthome-datanode` | `apache/hadoop:3.3.6` | `9864`, `9866` | HDFS worker node storing 128 MB blocks for raw, Parquet, and model artifacts. |
| `smarthome-spark` | `smarthome-spark:3.5.1` (custom) | `8080`, `7077` | Spark Master & runtime pre-packaged with Kafka connector JARs, `numpy`, and `pymongo`. |
| `smarthome-mongodb` | `mongo:7` | `27017` | NoSQL serving layer persisting BSON prediction documents in `smart_home_energy.predictions`. |

---

## 🧹 Dataset & Feature Engineering

### UCI Individual Household Electric Power Consumption

- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) (Sceaux, France; Dec 16, 2006 – Nov 26, 2010; 1-minute resolution).
- **Data Cleaning (`src/01_clean_historical.py` & `src/02_quality_check.py`)**:

| Metric | Raw Dataset (HDFS CSV) | Cleaned Dataset (HDFS Parquet) | Impact |
| :--- | :--- | :--- | :--- |
| **Total Rows** | `2,075,259` | `2,049,280` | `-25,979` corrupted rows removed (`98.74%` retained) |
| **Missing Values** | `1.252%` (`?` markers) | `0.000%` (0 nulls) | 100% clean schema |
| **Storage Format** | Semicolon-delimited `.txt` | Apache Parquet (Snappy) | Columnar binary storage |
| **Disk Size** | `133.0 MB` | `38.4 MB` | **71.1% storage reduction** |
| **Time Span** | `2006-12-16 17:24` → `2010-11-26 21:02` | `2006-12-16 17:24` → `2010-11-26 21:02` | `1,441` days (`47.3` months) preserved |

### 22 Engineered Predictive Features (`src/03_feature_engineering.py`)

Target variable: `target` = `Global_active_power` at $t + 1\text{ min}$.

| Category | Count | Features |
| :--- | :---: | :--- |
| **Current Electrical Readings** | 7 | `Global_active_power`, `Global_reactive_power`, `Voltage`, `Global_intensity`, `Sub_metering_1`, `Sub_metering_2`, `Sub_metering_3` |
| **Lagged Features** | 7 | `lag_1`, `lag_2`, `lag_3`, `lag_4`, `lag_24` (1,440 min / 24h), `lag_voltage_1`, `lag_intensity_1` |
| **Rolling Statistics** | 3 | `rolling_mean_3h` (180 min), `rolling_std_3h` (180 min), `rolling_mean_6h` (360 min) |
| **Calendar Features** | 5 | `hour`, `day`, `day_of_week`, `month`, `is_weekend` |

### Chronological Partitioning (`src/05_train_val_test_split.py`)

To prevent temporal data leakage, the dataset (`~2,047,840` feature rows) is split strictly chronologically using Spark `approxQuantile` (`0.70` and `0.85` on Unix timestamps):

![Chronological Split](docs/images/chronological_split.png)

---

## 📈 Modeling & Evaluation Results

Three approaches were evaluated on the held-out chronological **Test Set ($N = 307,176$)** using Spark MLlib's `RegressionEvaluator`:

| Model | RMSE (kW) ↓ | MAE (kW) ↓ | $R^2$ Score ↑ | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Persistence Baseline** ($y_{t-1}$) | `0.3161` | `0.1191` | `0.8653` | Assumes $P_{t+1} = P_t$ (`08_baseline.py`) |
| **Linear Regression ($L_2$ Ridge)** | `0.2845` | `0.1042` | `0.8912` | Captures linear trend (`07_train_linear_regression.py`) |
| **Random Forest Regressor (Final)** | **`0.2152`** | **`0.0828`** | **`0.9376`** | **`numTrees=40, maxDepth=8` (+31.92% RMSE vs. baseline)** |

![Model Comparison and Tuning](docs/images/model_performance.png)

Hyperparameter grid search on the **Validation Set** (`src/09_tune_random_forest.py`) selected `numTrees = 40` and `maxDepth = 8` as the optimal trade-off between accuracy and sub-second inference latency.

---

## ⚡ Real-Time Streaming & Latency Budget

### Cold-Start Seeding with `deque(maxlen=1440)`

Computing `lag_24` (24-hour lag) and 3h/6h rolling windows in streaming would normally require waiting 24 hours after startup or executing expensive stream-static joins. Instead, `src/13_streaming_real_features.py`:
1. Loads the serialized Random Forest model from HDFS (`hdfs://smarthome-namenode:9000/smart-home/historical/models/random_forest_final`).
2. Pre-populates an in-memory circular buffer (`collections.deque(maxlen=1440)`) with the latest 1,440 historical records from HDFS Parquet (**Cold-Start Seeding**).
3. Computes all 22 features in $O(1)$ buffer update time per incoming Kafka message, runs MLlib inference, and writes BSON documents via `insert_many()` into MongoDB.

### End-to-End Latency Breakdown

![End-to-End Latency Breakdown](docs/images/latency_breakdown.png)

- **Core Big Data Processing (Kafka + Spark + MongoDB)**: **105.9 ms** mean (`197.9 ms` P99) — only `22.8%` of total latency.
- **Total End-to-End Latency (IoT → Streamlit Dashboard)**: **463.9 ms** mean (`687.9 ms` P99), maintaining over **53% headroom** below the `< 1,000 ms` SLA target.

---

## 📁 Project Structure

```text
.
├── dashboard.py                      # Streamlit real-time monitoring dashboard
├── docker-compose.yml                # Multi-container stack (Kafka, HDFS, Spark, MongoDB)
├── requirements.txt                  # Host Python dependencies (Streamlit, PyMongo, Kafka, Pandas)
├── run_streaming.ps1                 # PowerShell helper to launch Spark Structured Streaming
├── run_streaming.bat                 # Windows batch helper to launch Spark Structured Streaming
├── data/
│   ├── kafka_raw.json                # Sample Kafka telemetry messages
│   └── raw/                          # Place downloaded UCI household_power_consumption.txt here
├── docs/
│   └── images/                       # Architecture diagrams, evaluation charts & dashboard preview
├── hadoop/
│   └── config/
│       ├── core-site.xml             # HDFS defaultFS configuration
│       └── hdfs-site.xml             # NameNode/DataNode directories & replication factor
├── model_export/                     # Pre-trained Spark MLlib Random Forest (40 trees, depth 8)
├── spark/
│   ├── Dockerfile                    # Custom Spark 3.5.1 image with Kafka JARs & Python libs
│   └── jars/                         # Spark-SQL-Kafka, Kafka-clients, Commons-pool2 JARs
└── src/
    ├── 01_clean_historical.py        # Raw UCI CSV cleaning & Parquet export to HDFS
    ├── 02_quality_check.py           # Post-cleaning integrity & null verification
    ├── 03_feature_engineering.py     # 22-feature generation (lags, rolling stats, calendar)
    ├── 04_feature_quality_check.py   # Feature schema & completeness validation
    ├── 05_train_val_test_split.py    # Chronological 70/15/15 split via approxQuantile
    ├── 06_prepare_ml_data.py         # VectorAssembler packaging for Spark MLlib
    ├── 07_train_linear_regression.py # L2 Ridge Linear Regression training & evaluation
    ├── 08_baseline.py                # Naive persistence baseline evaluation
    ├── 08_train_random_forest.py     # Exploratory Random Forest training (30 trees)
    ├── 09_tune_random_forest.py      # Grid search over numTrees & maxDepth
    ├── 10_train_final_model.py       # Final Random Forest training & test-set benchmarking
    ├── 11_save_final_model.py        # Serialize final model to HDFS
    ├── 12_predict_with_saved_model.py# Reload verification & offline prediction check
    ├── 13_streaming.py               # Initial streaming connectivity prototype
    ├── 13_streaming_real_features.py # Production Spark Structured Streaming + deque + MongoDB
    ├── 13_test_history.py            # Unit test: verify 1,440-row HDFS history loading
    ├── 13_test_model.py              # Unit test: verify saved Random Forest model loading
    ├── 14_test_mongodb.py            # Unit test: verify MongoDB connectivity & write access
    ├── iot_producer.py               # Stochastic smart-home IoT Kafka producer (2s interval)
    ├── kafka_to_hdfs.py              # Kafka consumer persisting raw JSON telemetry
    ├── test_spark_hdfs.py            # Unit test: Spark-HDFS JSON read verification
    └── test_spark_uci.py             # Unit test: Spark-HDFS raw UCI CSV read verification
```

---

## 🚀 Getting Started

### Prerequisites

- **Docker Desktop** (with WSL 2 backend enabled on Windows)
- **Python 3.11+** (for running the Streamlit dashboard on the host)
- **UCI Dataset**: Download `household_power_consumption.txt` from the [UCI ML Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) and place it in `data/raw/household_power_consumption.txt`. *(Excluded from Git due to GitHub's 100 MB file size limit; the pre-trained model is already included in `model_export/`.)*

### 1. Start the Docker Infrastructure

```powershell
docker compose up -d --build
```

Format the HDFS NameNode (first-time setup only):

```powershell
docker compose stop namenode
docker compose run --rm --entrypoint hdfs namenode namenode -format -force
docker compose up -d namenode datanode
```

Verify HDFS leaves safe mode (`Safe mode is OFF`, ~30–60s):

```powershell
docker logs smarthome-namenode --tail 20
```

### 2. Load Raw Data & Pre-Trained Model into HDFS

```powershell
docker cp .\data\raw\household_power_consumption.txt smarthome-namenode:/tmp/
docker cp .\model_export smarthome-namenode:/tmp/random_forest_final

docker exec -it smarthome-namenode hdfs dfs -mkdir -p /smart-home/historical/raw/ /smart-home/historical/models/
docker exec -it smarthome-namenode hdfs dfs -put /tmp/household_power_consumption.txt /smart-home/historical/raw/
docker exec -it smarthome-namenode hdfs dfs -put /tmp/random_forest_final /smart-home/historical/models/
docker exec -it smarthome-namenode hdfs dfs -chmod -R 777 /smart-home
```

### 3. Run Batch Cleaning & Feature Engineering

*(Generates the cleaned Parquet and 22-feature historical dataset required for cold-start streaming seeding. To retrain the model from scratch, you may also run `src/05_` through `src/11_`.)*

```powershell
docker exec -it smarthome-spark /opt/spark/bin/spark-submit /tmp/spark-apps/src/01_clean_historical.py
docker exec -it smarthome-spark /opt/spark/bin/spark-submit /tmp/spark-apps/src/03_feature_engineering.py
```

### 4. Install Python Dependencies

```powershell
# Inside the Spark container (for the IoT producer)
docker exec -u 0 -it smarthome-spark pip install kafka-python pymongo

# On your host machine (for the Streamlit dashboard)
pip install -r requirements.txt
```

### 5. Launch the Real-Time Pipeline

Open **three terminals** and run:

**Terminal 1 — IoT Telemetry Simulator:**
```powershell
docker exec -it smarthome-spark python3 /tmp/spark-apps/src/iot_producer.py
```

**Terminal 2 — Spark Structured Streaming Inference:**
```powershell
.\run_streaming.ps1
# or: docker exec -it smarthome-spark /opt/spark/bin/spark-submit /tmp/spark-apps/src/13_streaming_real_features.py
```

**Terminal 3 — Streamlit Live Dashboard:**
```powershell
python -m streamlit run dashboard.py
```

Open **[http://localhost:8501](http://localhost:8501)** in your browser to monitor live power consumption and Random Forest predictions.

---

## 🔍 Limitations & Future Work

- **Single-Node Lab Topology**: In the current Docker Compose setup, Kafka, HDFS, and Spark run on a single host (single point of failure). Deploying on a multi-node Kubernetes or YARN cluster would eliminate SPOFs and scale horizontally.
- **Single-Step Horizon ($t + 1\text{ min}$)**: Extending the model to multi-horizon forecasting (1h, 6h, 24h) using sequence architectures such as Temporal Fusion Transformers (TFT) would better support battery and EV charge scheduling.
- **MLOps Automation**: Adding automated concept-drift detection (e.g., KS-test on rolling residuals), scheduled Spark retraining pipelines, and Prometheus/Grafana observability.

---

## 👥 Authors

- **Dikra Habsaoui** — [GitHub](https://github.com/habsaouidikra)
- **Imane Chaabani**
- Supervised by **Pr. Chaymae Rami** *(Master in Artificial Intelligence & Emerging Technologies, 2025–2026)*

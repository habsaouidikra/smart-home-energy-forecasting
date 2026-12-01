@echo off
echo ============================================================
echo   Smart Home Energy - Starting Spark Streaming (Docker)
echo ============================================================
echo Running inside the smarthome-spark container...
echo Press Ctrl+C to stop processing.
echo ============================================================
docker exec -it smarthome-spark /opt/spark/bin/spark-submit /tmp/spark-apps/src/13_streaming_real_features.py

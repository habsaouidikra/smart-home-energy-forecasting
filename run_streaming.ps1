Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Smart Home Energy - Starting Spark Streaming (Docker)" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Running directly inside the smarthome-spark container..." -ForegroundColor Green
Write-Host "Press Ctrl+C to stop processing.`n" -ForegroundColor DarkGray
docker exec -it smarthome-spark /opt/spark/bin/spark-submit /tmp/spark-apps/src/13_streaming_real_features.py

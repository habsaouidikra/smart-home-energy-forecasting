import json
import random
import time
from datetime import datetime

from kafka import KafkaProducer


# Connect to Kafka broker (Docker internal service or host-mapped port)
bootstrap_servers = "smarthome-kafka:9092"
producer = KafkaProducer(
    bootstrap_servers=bootstrap_servers,
    value_serializer=lambda value: json.dumps(value).encode("utf-8")
)

TOPIC = "smart-home-energy"


print("=" * 60)
print("IoT Smart Home Producer started...")
print(f"Kafka Broker : {bootstrap_servers}")
print(f"Target Topic : {TOPIC}")
print("Publishing real-time electrical telemetry...")
print("Press Ctrl+C to stop.")
print("=" * 60)


try:
    while True:

        # --------------------------------------------------------
        # Realistic smart-home appliance telemetry simulation
        # --------------------------------------------------------
        timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Sub-meter energy consumption (Wh)
        sub_1 = round(random.choice([0.0, 0.0, 0.0, random.uniform(1.0, 4.0)]), 1)   # Kitchen
        sub_2 = round(random.choice([0.0, 0.0, 1.0, random.uniform(1.0, 2.5)]), 1)   # Laundry room
        sub_3 = round(random.choice([0.0, random.uniform(10.0, 18.0)]), 1)            # Water heater / HVAC

        # Total active power (kW) combining sub-meters and continuous base load
        base_power = round(random.uniform(0.3, 0.8), 3)
        sub_power_kw = (sub_1 + sub_2 + sub_3) * 60 / 1000.0
        global_active_power = round(base_power + sub_power_kw, 3)

        # Mains voltage (Volts)
        voltage = round(random.uniform(232.0, 242.0), 2)

        # Reactive power (kW)
        global_reactive_power = round(random.uniform(0.06, 0.25), 3)

        # Global current intensity (Amperes): I = P / V
        global_intensity = round((global_active_power * 1000.0) / voltage, 1)

        # Full payload matching Spark MLlib schema & backward-compatible aliases
        message = {
            "timestamp": timestamp_str,
            "Global_active_power": global_active_power,
            "Global_reactive_power": global_reactive_power,
            "Voltage": voltage,
            "Global_intensity": global_intensity,
            "Sub_metering_1": sub_1,
            "Sub_metering_2": sub_2,
            "Sub_metering_3": sub_3,
            # Compatibility aliases
            "power": global_active_power,
            "voltage": voltage,
            "current": global_intensity
        }

        # Publish to Kafka
        producer.send(TOPIC, value=message)
        producer.flush()

        print(
            f"[{timestamp_str}] Sent -> P: {global_active_power} kW | "
            f"V: {voltage} V | I: {global_intensity} A | "
            f"Subs: ({sub_1}, {sub_2}, {sub_3})"
        )

        time.sleep(2)

except KeyboardInterrupt:
    print("\nIoT Producer stopped.")

finally:
    producer.close()

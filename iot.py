import serial
import time
import json
from typing import Optional, Dict, List


class IoTController:
    def __init__(self, ports: List[str] = None, baudrate: int = 9600, timeout: int = 1):
        self.baudrate = baudrate
        self.timeout = timeout
        self.serial_conn = None
        self.port = None
        self.last_sensor_data = {
            'soil_moisture': 0,
            'temperature': 0,
            'humidity': 0
        }

        # Default ports if none provided
        if ports is None:
            ports = ['COM3', 'COM4', 'COM5', 'COM6', 'COM7', 'COM11']

        self._connect(ports)

    def _connect(self, ports: List[str]):
        for port in ports:
            try:
                print(f"Trying to connect to {port}...")
                self.serial_conn = serial.Serial(
                    port=port,
                    baudrate=self.baudrate,
                    timeout=self.timeout
                )
                time.sleep(2)  # Wait for Arduino to reset

                # Test connection by requesting data
                self.serial_conn.write(b'STATUS\n')
                time.sleep(0.5)

                if self.serial_conn.in_waiting > 0:
                    response = self.serial_conn.readline().decode('utf-8').strip()
                    if response:
                        self.port = port
                        print(f"✅ Connected to Arduino on {port}")
                        return

                self.serial_conn.close()

            except (serial.SerialException, OSError) as e:
                print(f"❌ Failed to connect to {port}: {e}")
                continue

        print("⚠️ No Arduino found on any port. Running in simulation mode.")
        self.serial_conn = None

    def is_connected(self) -> bool:
        """Check if IoT device is connected"""
        return self.serial_conn is not None and self.serial_conn.is_open

    def read_sensors(self) -> Optional[Dict[str, float]]:
        if not self.is_connected():
            # Return simulation data
            import random
            return {
                'soil_moisture': round(random.uniform(35, 55), 1),
                'temperature': round(random.uniform(20, 35), 1),
                'humidity': round(random.uniform(50, 80), 1)
            }

        try:
            # Arduino streams data continuously — just read what's available
            # Drain stale lines so we get the most recent reading
            line = None
            while self.serial_conn.in_waiting > 0:
                line = self.serial_conn.readline().decode('utf-8').strip()

            if not line:
                # Nothing in buffer yet, wait briefly and try once more
                time.sleep(0.15)
                if self.serial_conn.in_waiting > 0:
                    line = self.serial_conn.readline().decode('utf-8').strip()

            if line:
                # Expected format: "1 31 45"  (soil_moisture temperature humidity)
                values = line.split()
                if len(values) >= 3:
                    self.last_sensor_data = {
                        'soil_moisture': float(values[0]),
                        'temperature': float(values[1]),
                        'humidity': float(values[2])
                    }
                    return self.last_sensor_data

            # Return last known data if no new data arrived
            return self.last_sensor_data

        except Exception as e:
            print(f"Error reading sensors: {e}")
            return self.last_sensor_data

    def send_command(self, command: int):
        if not self.is_connected():
            print(f" [SIMULATION] Sending command: {command}")
            return

        try:
            command_str = f"{command}\n"
            self.serial_conn.write(command_str.encode('utf-8'))
            print(f" Sent command to Arduino: {command}")
            time.sleep(0.1)

            # Read acknowledgment
            if self.serial_conn.in_waiting > 0:
                response = self.serial_conn.readline().decode('utf-8').strip()
                print(f" Arduino response: {response}")

        except Exception as e:
            print(f"Error sending command: {e}")

    def close(self):
        """Close serial connection"""
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
            print(" IoT connection closed")


if __name__ == "__main__":
    print("Testing IoT Controller...")
    iot = IoTController()
    if iot.is_connected():
        print("\n IoT Controller connected!")

        # Test sensor reading
        print("\n Reading sensors...")
        for i in range(5):
            data = iot.read_sensors()
            print(f"Sensor Data: {data}")
            time.sleep(1)

        # Test pump control
        print("\n Testing pump control...")
        print("Starting pump...")
        iot.send_command(2)
        time.sleep(3)

        print("Stopping pump...")
        iot.send_command(1)

        iot.close()
    else:
        print("\n Running in simulation mode")

        # Test simulation
        print("\n Simulated sensor readings:")
        for i in range(5):
            data = iot.read_sensors()
            print(f"Sensor Data: {data}")
            time.sleep(1)
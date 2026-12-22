import requests

url = "https://api.open-meteo.com/v1/forecast"
params = {
    "latitude": 38.72,
    "longitude": -9.14,
    "current": "temperature_2m,wind_speed_10m",
}

response = requests.get(url, params=params, timeout=10)
response.raise_for_status()
data = response.json()

print("Full reply:", data)
print("Temperature in Lisbon:", data["current"]["temperature_2m"], "°C")
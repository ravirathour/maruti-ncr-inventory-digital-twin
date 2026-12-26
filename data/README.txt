DATA TRANSPARENCY NOTICE
========================
No real Maruti Suzuki India Ltd., dealership, ERP, DMS, WMS, or private sales data
is included in this repository.

- Operational datasets (dealership/hub stock, 365-day historical demand, costs,
  weights, and lead times) are transparently SIMULATED at initialization and
  stored locally in `data/digital_twin.db`.
- Weather observations are fetched LIVE from the Open-Meteo public API.
- Traffic flow observations are fetched LIVE from the TomTom Traffic Flow API
  only when the user configures a valid TOMTOM_API_KEY. Traffic data is never
  fabricated when no key is provided.

CREATE TABLE delivery_orders (
    order_id        VARCHAR PRIMARY KEY,
    created_at      TIMESTAMP NOT NULL,
    zone_id         VARCHAR NOT NULL,
    distance_km     DOUBLE NOT NULL,
    prep_time_min   DOUBLE NOT NULL,
    active_couriers INT NOT NULL,
    is_peak_hour    INT NOT NULL,
    is_weekend      INT NOT NULL,
    eta_minutes     DOUBLE NOT NULL
);

SELECT
    order_id,
    distance_km,
    prep_time_min,
    active_couriers,
    distance_km / NULLIF(active_couriers, 0) AS demand_supply_ratio,
    is_peak_hour,
    is_weekend,
    AVG(eta_minutes) OVER (
        PARTITION BY zone_id
        ORDER BY created_at
        ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
    ) AS zone_rolling_eta,
    eta_minutes
FROM delivery_orders
ORDER BY created_at;

WITH parcel_features AS (SELECT p.id,
                                p.shipper_id,
                                p.carrier_name,
                                p.service_level,
                                p.service_method,
                                p.height,
                                p.length,
                                p.width,
                                p.weight,
                                p.fulfillment_center_id,
                                p.shipped_at,
                                p.delivered_at,
                                p.from_address,
                                p.to_address,

                                -- Calculate delivery time in days
                                TIMESTAMP_DIFF(p.delivered_at, p.shipped_at, DAY) as delivery_days,

                                -- Extract day of week (missing holiday info)
                                EXTRACT(DAYOFWEEK FROM p.shipped_at)              as day_of_week,
                                EXTRACT(MONTH FROM p.shipped_at)                  as month,

                                -- Get fulfillment center info
                                fc.alias                                          as fc_alias,
                                fc.name                                           as fc_name

                         FROM `{project_id}.{dataset_id}.parcels ` p
                             LEFT JOIN `{project_id}.{dataset_id}.fulfillment_centers ` fc
                         ON p.fulfillment_center_id = fc.id
                         WHERE p.shipped_at IS NOT NULL
                           AND p.delivered_at IS NOT NULL)
SELECT *
FROM parcel_features;
# data model

## tables

### parcels

- id
- shipper_id
- external_source_id
- from_address
- to_address
- height
- length
- width
- weight
- carrier_name
- service_method
- fulfillment_center_id
- service_level ("economy", "standard", "three_day", "two_day", "overnight")
- shipped_at
- delivered_at

### fulfillment_centers

- id
- alias
- name
- address

### orders

- id
- shipper_id
- order_number (unique per shipper_id)
- status
- shipped_at
- delivered_at
- bill_to_customer_id
- ship_to_customer_id

### customers

- id
- name
- email
- address

### order_lines

- id
- order_id
- sku
- quantity
- status

### outbounds

- id
- order_id
- fulfillment_center_id
- status
- shipped_at

### outbound_items

- id
- outbound_id
- sku
- quantity

"address" is a JSON object with:

- address_line1
- address_line2
- city
- state
- postal_code
- longitude
- latitude

### products

- id
- shipper_id
- sku
- name
- upc
- length
- width
- height
- weight_oz

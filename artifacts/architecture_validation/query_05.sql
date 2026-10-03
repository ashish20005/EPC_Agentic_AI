SELECT
    projects.project_name,
    purchase_orders.po_number,
    materials.material_name,
    purchase_orders.expected_delivery_date,
    material_deliveries.actual_delivery_date,
    material_deliveries.inspection_status,
    material_deliveries.delivery_status
FROM purchase_orders
JOIN vendors
    ON purchase_orders.vendor_id = vendors.vendor_id
JOIN projects
    ON purchase_orders.project_id = projects.project_id
JOIN purchase_order_items
    ON purchase_order_items.po_id = purchase_orders.po_id
JOIN materials
    ON purchase_order_items.material_id = materials.material_id
JOIN material_deliveries
    ON material_deliveries.po_item_id = purchase_order_items.po_item_id
WHERE vendors.vendor_name = 'FlowLine Piping Solutions';
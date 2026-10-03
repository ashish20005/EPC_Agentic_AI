SELECT
    purchase_orders.po_number,
    vendors.vendor_name,
    materials.material_name,
    purchase_order_items.ordered_quantity,
    COALESCE(SUM(material_deliveries.delivered_quantity), 0) AS delivered_quantity,
    material_deliveries.inspection_status,
    material_deliveries.delivery_status
FROM purchase_orders
JOIN projects
    ON purchase_orders.project_id = projects.project_id
JOIN vendors
    ON purchase_orders.vendor_id = vendors.vendor_id
JOIN purchase_order_items
    ON purchase_order_items.po_id = purchase_orders.po_id
JOIN materials
    ON purchase_order_items.material_id = materials.material_id
LEFT JOIN material_deliveries
    ON material_deliveries.po_item_id = purchase_order_items.po_item_id
WHERE projects.project_name = 'Project Gamma Water Treatment Facility'
  AND materials.material_category IN ('Mechanical', 'Piping')
GROUP BY
    purchase_order_items.po_item_id,
    purchase_orders.po_number,
    vendors.vendor_name,
    materials.material_name,
    purchase_order_items.ordered_quantity,
    material_deliveries.inspection_status,
    material_deliveries.delivery_status;
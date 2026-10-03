WITH delivery_totals AS (
    SELECT
        po_item_id,
        SUM(delivered_quantity) AS delivered_quantity,
        MAX(delivery_status) AS delivery_status
    FROM material_deliveries
    GROUP BY po_item_id
)
SELECT
    po.po_number,
    v.vendor_name,
    m.material_name,
    poi.ordered_quantity,
    COALESCE(dt.delivered_quantity, 0) AS delivered_quantity,
    dt.delivery_status
FROM projects p
JOIN purchase_orders po
    ON po.project_id = p.project_id
JOIN vendors v
    ON po.vendor_id = v.vendor_id
JOIN purchase_order_items poi
    ON poi.po_id = po.po_id
JOIN materials m
    ON poi.material_id = m.material_id
LEFT JOIN delivery_totals dt
    ON dt.po_item_id = poi.po_item_id
WHERE p.project_name = 'Project Alpha Refinery Expansion';
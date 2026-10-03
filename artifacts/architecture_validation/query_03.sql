SELECT
    v.vendor_name,
    po.po_number,
    poi.ordered_quantity,
    COALESCE(md.delivered_quantity, 0) AS delivered_quantity,
    md.inspection_status,
    md.delivery_status
FROM purchase_order_items poi
JOIN purchase_orders po
    ON poi.po_id = po.po_id
JOIN vendors v
    ON po.vendor_id = v.vendor_id
JOIN projects p
    ON po.project_id = p.project_id
JOIN materials m
    ON poi.material_id = m.material_id
LEFT JOIN (
    SELECT
        po_item_id,
        SUM(delivered_quantity) AS delivered_quantity,
        inspection_status,
        delivery_status
    FROM material_deliveries
    GROUP BY po_item_id
) md
    ON poi.po_item_id = md.po_item_id
WHERE p.project_name = 'Project Alpha Refinery Expansion'
  AND m.material_name = 'Structural Steel Beam';
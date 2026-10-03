SELECT
    po.po_number,
    v.vendor_name,
    v.performance_rating,
    poi.ordered_quantity,
    COALESCE(SUM(md.delivered_quantity), 0) AS delivered_quantity,
    md.delivery_status
FROM purchase_orders po
JOIN projects p
    ON po.project_id = p.project_id
JOIN vendors v
    ON po.vendor_id = v.vendor_id
JOIN purchase_order_items poi
    ON poi.po_id = po.po_id
JOIN materials m
    ON poi.material_id = m.material_id
LEFT JOIN material_deliveries md
    ON md.po_item_id = poi.po_item_id
WHERE p.project_name = 'Project Beta Solar Power Plant'
  AND m.material_name = 'Solar PV Module'
GROUP BY
    poi.po_item_id,
    po.po_number,
    v.vendor_name,
    v.performance_rating,
    poi.ordered_quantity,
    md.delivery_status
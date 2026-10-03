WITH delivery_totals AS (
    SELECT
        md.po_item_id,
        SUM(md.delivered_quantity) AS delivered_quantity,
        md.delivery_status
    FROM material_deliveries md
    GROUP BY md.po_item_id, md.delivery_status
),
project_expense_totals AS (
    SELECT
        pe.project_id,
        SUM(pe.amount) AS total_project_expenses
    FROM project_expenses pe
    GROUP BY pe.project_id
)
SELECT
    p.project_name,
    po.po_number,
    m.material_name,
    poi.ordered_quantity,
    COALESCE(dt.delivered_quantity, 0) AS delivered_quantity,
    dt.delivery_status,
    ca.activity_name,
    ca.activity_status,
    pm.milestone_status,
    pet.total_project_expenses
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
JOIN construction_activities ca
    ON ca.project_id = p.project_id
JOIN contractors c
    ON ca.contractor_id = c.contractor_id
JOIN project_milestones pm
    ON pm.project_id = p.project_id
JOIN project_expense_totals pet
    ON pet.project_id = p.project_id
WHERE v.vendor_name = 'AquaPure Systems'
  AND c.contractor_name = 'FoundationWorks India'
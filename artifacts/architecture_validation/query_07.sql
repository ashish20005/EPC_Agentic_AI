WITH expense_totals AS (
    SELECT
        project_expenses.project_id,
        SUM(project_expenses.amount) AS total_project_expenses
    FROM project_expenses
    GROUP BY project_expenses.project_id
)
SELECT
    construction_activities.activity_name,
    contractors.contractor_name,
    construction_activities.delay_reason,
    project_milestones.milestone_name,
    expense_totals.total_project_expenses
FROM projects
JOIN construction_activities
    ON construction_activities.project_id = projects.project_id
JOIN contractors
    ON construction_activities.contractor_id = contractors.contractor_id
JOIN project_milestones
    ON project_milestones.project_id = projects.project_id
JOIN expense_totals
    ON expense_totals.project_id = projects.project_id
WHERE projects.project_name = 'Project Alpha Refinery Expansion'
  AND construction_activities.activity_status = 'Delayed'
  AND project_milestones.milestone_status = 'Delayed'
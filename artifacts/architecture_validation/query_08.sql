WITH project_expense_totals AS (
    SELECT
        project_expenses.project_id,
        SUM(project_expenses.amount) AS total_project_expense
    FROM project_expenses
    GROUP BY project_expenses.project_id
)
SELECT
    projects.project_name,
    construction_activities.activity_name,
    contractors.contractor_name,
    project_milestones.milestone_name,
    project_expense_totals.total_project_expense
FROM projects
JOIN construction_activities
    ON construction_activities.project_id = projects.project_id
JOIN contractors
    ON construction_activities.contractor_id = contractors.contractor_id
JOIN project_milestones
    ON project_milestones.project_id = projects.project_id
JOIN project_expense_totals
    ON project_expense_totals.project_id = projects.project_id
WHERE construction_activities.activity_status = 'Delayed'
  AND project_milestones.milestone_status = 'Delayed'
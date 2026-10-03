WITH project_totals AS (
    SELECT
        project_expenses.project_id,
        SUM(project_expenses.amount) AS total_expenses
    FROM project_expenses
    GROUP BY project_expenses.project_id
)
SELECT
    'entity_scope' AS result_scope,
    projects.project_name,
    construction_activities.activity_name,
    construction_activities.activity_status,
    NULL AS project_milestone_name,
    NULL AS project_milestone_status,
    project_totals.total_expenses
FROM construction_activities
JOIN contractors
    ON construction_activities.contractor_id = contractors.contractor_id
JOIN projects
    ON construction_activities.project_id = projects.project_id
JOIN project_totals
    ON projects.project_id = project_totals.project_id
WHERE contractors.contractor_name = 'FoundationWorks India'

UNION ALL

SELECT
    'project_scope' AS result_scope,
    projects.project_name,
    NULL AS activity_name,
    NULL AS activity_status,
    project_milestones.milestone_name AS project_milestone_name,
    project_milestones.milestone_status AS project_milestone_status,
    project_totals.total_expenses
FROM projects
JOIN project_milestones
    ON project_milestones.project_id = projects.project_id
JOIN project_totals
    ON projects.project_id = project_totals.project_id
WHERE EXISTS (
    SELECT 1
    FROM construction_activities
    JOIN contractors
        ON construction_activities.contractor_id = contractors.contractor_id
    WHERE construction_activities.project_id = projects.project_id
      AND contractors.contractor_name = 'FoundationWorks India'
)
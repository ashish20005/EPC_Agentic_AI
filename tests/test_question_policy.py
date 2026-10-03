import unittest
from unittest.mock import patch

from app.alpha_sql.question_policy import field_clarifications


class QuestionPolicyTests(unittest.TestCase):
    def test_indirect_object_is_not_mistaken_for_a_field_label(self):
        schema = {}
        aliases = ((('project key',), 'project_key'), (('key',), 'key'))
        with patch('app.alpha_sql.question_policy.projection_registry', return_value=aliases):
            self.assertEqual(
                field_clarifications('show me key and issummary for the name Plaste', schema),
                [],
            )

    def test_unknown_key_label_still_requests_clarification(self):
        with patch('app.alpha_sql.question_policy.projection_registry', return_value=()):
            issues = field_clarifications('show invoice key', {})
        self.assertEqual(len(issues), 1)
        self.assertIn('invoice key', issues[0])

    def test_conjunction_before_key_is_not_misread_as_a_field_name(self):
        aliases = ((('name',), 'name'), (('key',), 'key'), (('project key',), 'projectkey'))
        with patch('app.alpha_sql.question_policy.projection_registry', return_value=aliases):
            self.assertEqual(field_clarifications('show me only its name and key', {}), [])


if __name__ == '__main__':
    unittest.main()

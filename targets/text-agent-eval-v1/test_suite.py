"""Negative controls for the draft scorer and request builder; CPU only."""

import json
import unittest

import suite


class CasesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {case['id']: case for case in suite.validate()}

    def test_exact_json_rejects_invalid_or_wrong_answers(self):
        scoring = self.cases['extract-zh']['scoring']
        expected = scoring['expected']
        self.assertEqual(suite.grade(scoring, json.dumps(dict(reversed(list(expected.items())))))['status'], 'pass')
        corrupted = [
            {**expected, 'amount_cny': 1279},
            {**expected, 'amount_cny': 1280.0},
            {**expected, 'approved': 0},
            {**expected, 'extra': 'unexpected'},
            {key: value for key, value in expected.items() if key != 'due_date'},
        ]
        for value in corrupted:
            self.assertEqual(suite.grade(scoring, json.dumps(value))['status'], 'fail')
        for value in ('', '{', '```json\n{}\n```', '{"x":1,"x":2}', '{"x":NaN}', 'null', '[]'):
            self.assertEqual(suite.grade(scoring, value)['status'], 'fail')
        duplicate = json.dumps(expected)[:-1] + ', "approved": false}'
        self.assertEqual(suite.grade(scoring, duplicate)['status'], 'fail')

    def test_missing_information_and_wrong_evidence_do_not_pass(self):
        scoring = self.cases['temporal_abstention-en']['scoring']
        self.assertEqual(suite.grade(scoring, json.dumps({**scoring['expected'], 'deputy': 'Leo'}))['status'], 'fail')
        scoring = self.cases['conflict-en']['scoring']
        self.assertEqual(suite.grade(scoring, json.dumps({**scoring['expected'], 'source': 'D2'}))['status'], 'fail')

    def test_rubric_is_never_an_automatic_pass(self):
        self.assertEqual(suite.grade(self.cases['summary-en']['scoring'], 'All approved.')['status'], 'needs_review')

    def test_edit_preserves_internal_content(self):
        scoring = self.cases['edit-en']['scoring']
        self.assertEqual(suite.grade(scoring, scoring['expected'] + '\n')['status'], 'pass')
        self.assertEqual(suite.grade(scoring, scoring['expected'].replace('owner=Lee', 'owner=Kim'))['status'], 'fail')

    def test_document_positions_keep_complete_evidence_and_exclude_answer_key(self):
        case = self.cases['conflict-en']
        noise = suite.distractors('en', 8)
        for position in ('front', 'middle', 'end'):
            request = suite.messages(case, noise, position)
            content = request[-1]['content']
            for document in case['documents'] + noise:
                self.assertIn(document['text'], content)
            self.assertNotIn('"expected":', content)
            start = content.index('[D1]')
            if position == 'front':
                self.assertLess(start, content.index('[N0001]'))
            elif position == 'middle':
                self.assertLess(content.index('[N0004]'), start)
                self.assertLess(start, content.index('[N0005]'))
            else:
                self.assertLess(content.index('[N0008]'), start)

    def test_long_history_keeps_roles_and_revision_order(self):
        case = self.cases['memory-zh']
        noise = suite.distractors('zh', 6)
        for position, offset in (('front', 1), ('middle', 7), ('end', 13)):
            request = suite.messages(case, noise, position)
            self.assertEqual(request[offset:offset + 4], case['history'])
            self.assertEqual(request[-1]['role'], 'user')
            self.assertEqual(len(request), 18)
            self.assertEqual([m['role'] for m in request[1:-1]], ['user','assistant'] * 8)

    def test_neutral_document_ids_keep_answers_bound_and_sorted(self):
        original = self.cases['join-zh']
        case, noise, mapping = suite.neutral_ids(original, suite.distractors('zh', 6))
        self.assertTrue(all(d['id'].startswith('D-') for d in case['documents'] + noise))
        self.assertEqual(case['scoring']['expected']['evidence'], sorted(mapping[d['id']] for d in original['documents']))
        self.assertEqual(original['documents'][0]['id'], 'D1')
        self.assertNotIn('N0001', suite.packet(noise))


if __name__ == '__main__':
    unittest.main()

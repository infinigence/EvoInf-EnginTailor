import json
import tempfile
import time
import unittest
from pathlib import Path
from orchestrate.hmz_review import inputs, validate, launch, digest

class ReviewTests(unittest.TestCase):
    def test_subprocess_rejects_forged_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pairs = root/'pairs.jsonl'
            pairs.write_text('{"case":{"id":"a","record":{},"suite":"fixture"},"candidate":{},"original":{}}\n')
            (root/'binding.json').write_text(json.dumps({'required_ids':['a'], 'pairs_sha256':digest(pairs), 'candidate_commit':'trusted'}))
            executable = root/'fake-python'
            executable.write_text("#!/bin/sh\nprintf '%s' '{\"candidate_commit\":\"forged\"}' > review.json\n")
            executable.chmod(0o755)
            with self.assertRaisesRegex(ValueError, 'binding'):
                launch(root, time.time()+5, executable)
            self.assertFalse((root/'review.json').exists())

    def test_nested_and_ambiguous_bindings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = root/'final'/'reviews'/'commit'/'hash'
            child.mkdir(parents=True)
            pairs = child/'pairs.jsonl'
            pairs.write_text('{"case":{"id":"a","record":{},"suite":"fixture"},"candidate":{},"original":{}}\n')
            data = json.dumps({'required_ids':['a'], 'pairs_sha256':digest(pairs)})
            (child/'binding.json').write_text(data)
            self.assertEqual(inputs(root,time.time()+1)[0], child/'binding.json')
            (child/'review-binding.json').write_text(data)
            with self.assertRaisesRegex(ValueError,'ambiguous'):
                inputs(root,time.time()+1)

    def test_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TimeoutError):
                inputs(Path(directory), time.time()-1)
    def test_missing_coverage(self):
        with self.assertRaisesRegex(ValueError, 'coverage'):
            validate({'cases':[]}, {'required_ids':['a']})
    def test_negative_verdict_preserved(self):
        binding = {'required_ids':['a']}
        review = dict(binding, reviewer='independent', method='Compared every full probability vector against the supplied original.', cases=[{'id':'a','verdict':'regressed','reason':'The candidate selected an incorrect decision in this case.'}], category_quality_verdict='regressed', category_quality_reason='Decision changed')
        validate(review, binding)
        self.assertEqual(review['cases'][0]['verdict'], 'regressed')
    def test_binding_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'binding'):
            validate({'candidate_commit':'other'}, {'candidate_commit':'expected'})

if __name__ == '__main__':
    unittest.main()

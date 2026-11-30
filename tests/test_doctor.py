from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch


class DoctorTests(unittest.TestCase):
    def test_real_simulator_diagnostics_are_valid_json(self):
        from mario_rl.doctor import main
        output = io.StringIO()
        with patch('sys.argv', ['doctor', '--steps', '2']), redirect_stdout(output):
            main()
        result = json.loads(output.getvalue())
        self.assertEqual(result['environment_check'], 'passed')
        self.assertEqual(result['num_actions'], 7)
        self.assertEqual(result['observation_shape'], [4, 84, 84])

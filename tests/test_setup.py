from pathlib import Path
import os
import subprocess
import unittest


@unittest.skipUnless(os.name == 'nt', 'Windows PowerShell compatibility')
class SetupTests(unittest.TestCase):
    def test_install_script_parses_in_windows_powershell_51(self):
        result = subprocess.run([
            'powershell', '-NoProfile', '-Command',
            "$tokens=$null; $errors=$null; "
            "[System.Management.Automation.Language.Parser]::ParseFile("
            "(Resolve-Path 'scripts/setup.ps1'),[ref]$tokens,[ref]$errors) | Out-Null; "
            "$errors | ForEach-Object { $_.Message }; exit $errors.Count"
        ], cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout.decode(errors='replace'))

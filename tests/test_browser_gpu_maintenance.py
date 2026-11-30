from __future__ import annotations

import os
import shutil
import subprocess
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'configure_live_browser_gpu.ps1'
POWERSHELL = shutil.which('powershell')

CHECK = r'''
$ErrorActionPreference = 'Stop'
$errors = $null
$tokens = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    $env:TX2_TEST_GPU_SCRIPT, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw 'PowerShell syntax error' }
$check = $ast.Find({param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
    $node.Name -eq 'Assert-PendingDriverModel'
}, $true).Body.GetScriptBlock()
if ($env:TX2_TEST_GPU_CASE -eq 'unsupported') {
    $rejected = $false
    try { & $check -Pending TCC -Expected WDDM -Current TCC }
    catch { $rejected = $_.Exception.Message -like '*did not accept WDDM*' }
    if (-not $rejected) { throw 'An unchanged unsupported mode was accepted' }
}
elseif ($env:TX2_TEST_GPU_CASE -eq 'pending') {
    & $check -Pending WDDM -Expected WDDM -Current TCC
}
else {
    & $check -Pending TCC -Expected TCC -Current TCC
}
Write-Output 'verified'
'''


@unittest.skipUnless(POWERSHELL, 'Windows PowerShell is unavailable')
class BrowserGpuMaintenanceTests(unittest.TestCase):
    def check_case(self, case: str) -> None:
        result = subprocess.run(
            [POWERSHELL, '-NoProfile', '-NonInteractive', '-Command', CHECK],
            capture_output=True, text=True, timeout=15,
            env={**os.environ, 'TX2_TEST_GPU_SCRIPT': str(SCRIPT), 'TX2_TEST_GPU_CASE': case},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('verified', result.stdout)

    def test_unchanged_tcc_is_rejected_for_a_wddm_request(self) -> None:
        self.check_case('unsupported')

    def test_pending_wddm_is_accepted_before_a_required_restart(self) -> None:
        self.check_case('pending')

    def test_existing_tcc_is_valid_for_restoration(self) -> None:
        self.check_case('restore')


if __name__ == '__main__':
    unittest.main()

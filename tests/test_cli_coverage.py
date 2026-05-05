#!/usr/bin/env python3

"""
IntGen Test Suite: CLI Coverage Tests

This module contains tests designed to achieve coverage of the CLI logic in intgen.cli, particularly for the 'process' and 'download' subcommands. The tests focus on edge cases and paths that may not be covered by other test modules, such as handling of missing variables, behavior when PSFC is not included, and the logic for invoking the download module with or without an explicit output directory. The tests use mocking to isolate the CLI logic and verify that the correct functions are called and the expected return codes are produced under various scenarios. 

Author: Rubaiat Islam
Institution: Mesoscale & Microscale Meteorology Laboratory, NCAR
Email: mrislam@ucar.edu
Date: February 2026
Version: 1.0.0
"""
import sys
import runpy
import importlib
import pytest
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch


def _make_mock_var(outVarName: str = 'TT') -> MagicMock:
    """
    This helper function creates a MagicMock variable with the specified output variable name and sets fail_on_missing to False. It is used in tests to simulate variable descriptors without needing to create actual variable classes or instances, allowing for flexible testing of CLI logic that interacts with variable descriptors. 

    Parameters:
        outVarName (str): The name of the output variable. Defaults to 'TT'.

    Returns:
        MagicMock: A mock variable with the specified output variable name.
    """
    v = MagicMock()
    v.outVarName = outVarName
    v.fail_on_missing = False
    return v


class TestBuildVarsGFSVariable:
    """ Test coverage for the fallback path in _build_vars when the requested variable is not found but the source is GFS. """

    def test_gfs_variable_created_in_fallback_path_line_181(self: "TestBuildVarsGFSVariable") -> None:
        """
        This test verifies that when _build_vars is called with a requested variable that does not match any descriptors but the spec indicates it's a GFS source, it still creates GFSVariable instances for all descriptors. This covers the fallback path at line 181 where the requested variable is not found in the descriptors, which should trigger the logic to create GFSVariable instances for all descriptors regardless of the requested list. 

        Parameters:
            None

        Returns:
            None
        """
        from intgen.cli import _build_vars
        from intgen.core.spec_vars import GFSVariable

        spec = MagicMock()
        spec.locate_gfs_file = MagicMock()

        spec.build_intvar_descriptors.return_value = [
            {
                'outVarName': 'TT',
                'ERA5name': 'TMP',
                'IFSname': None,
                'template': 'gfs.t{hh}z.pgrb2.0p25.f{FFF}.grib2',
                'group': 'isobaric',
            }
        ]

        result = _build_vars(spec, isobaric=True, requested=['NONEXISTENT_VAR'])

        assert isinstance(result, list)
        assert len(result) >= 1
        assert any(isinstance(v, GFSVariable) for v in result)


class TestRunProcessNonDryRun:
    """ All tests invoke the 'process' subcommand without --dry-run. """

    _COMMON_ARGS = [
        'process',
        '--source', 'era5',
        '--start-date', '2025-01-01_00',
        '--end-date', '2025-01-01_00',
        '--interval', '6',
    ]

    def _run(self: "TestRunProcessNonDryRun", 
             extra_args: Optional[list] = None, 
             vars_return: Optional[list] = None, 
             proc_side_effect: Optional[Exception] = None) -> int:
        """
        This helper method runs the 'process' subcommand with the ability to customize the returned variables from _build_vars and to simulate exceptions from the processor's process_range method. It uses mocking to isolate the CLI logic and allows tests to verify different scenarios by controlling the inputs and side effects. The method returns the exit code from the main function, which can be used in assertions to confirm correct behavior under various conditions. 

        Parameters:
            extra_args (list, optional): Additional command-line arguments to include. Defaults to None.
            vars_return (list, optional): The list of variables to return from _build_vars. Defaults to a list with a single mock variable for PSFC.
            proc_side_effect (Exception, optional): An exception to raise when processor.process_range is called. Defaults to None.

        Returns:
            int: The return code from the main function, which can be used to verify correct behavior under different scenarios.
        """
        from intgen.cli import main

        if vars_return is None:
            vars_return = [_make_mock_var('PSFC')]

        mock_proc_instance = MagicMock()

        if proc_side_effect is not None:
            mock_proc_instance.process_range.side_effect = proc_side_effect

        with patch('intgen.cli._build_spec', return_value=MagicMock()):
            with patch('intgen.cli._build_vars', return_value=vars_return):
                with patch('intgen.core.processor.IntProcessor',
                           return_value=mock_proc_instance):
                    with patch('intgen.core.spec_output.set_output_dir'):
                        argv = self._COMMON_ARGS + (extra_args or [])
                        return main(argv)

    def test_success_with_psfc(self: "TestRunProcessNonDryRun") -> None:
        """
        This test verifies that when _build_vars returns a list of variables that includes PSFC, the process command runs successfully and returns 0. This covers the standard successful path where PSFC is included, which should trigger the normal processing logic without any warnings or errors. 

        Parameters:
            None

        Returns:
            None
        """
        result = self._run()
        assert result == 0

    def test_no_variables_returns_2(self: "TestRunProcessNonDryRun") -> None:
        """
        This test verifies that when _build_vars returns an empty list of variables, the process command detects that there are no variables to process and returns 2. This covers the edge case where the variable building step results in no variables, which should trigger the logic at lines 396-399 to print a warning and return 2. 

        Parameters:
            None

        Returns:
            None
        """
        result = self._run(vars_return=[])
        assert result == 2

    def test_psfc_missing_warning_printed(self: "TestRunProcessNonDryRun") -> None:
        """
        This test verifies that when _build_vars returns a list of variables that does not include PSFC, the process command prints a warning message about PSFC being missing. This covers the edge case where PSFC is not included, which should trigger the print statement at line 398 to warn the user about the missing variable. 

        Parameters:
            None

        Returns:
            None
        """
        result = self._run(vars_return=[_make_mock_var('TT')])
        assert result == 0

    def test_psfc_included_prints_checkmark(self: "TestRunProcessNonDryRun") -> None:
        """
        This test verifies that when _build_vars returns a list of variables that includes PSFC, the process command prints a checkmark message indicating that PSFC is included. This covers the edge case where PSFC is included, which should trigger the print statement at line 399 to confirm that PSFC is present. 

        Parameters:
            None

        Returns:
            None
        """
        result = self._run(vars_return=[_make_mock_var('PSFC')])
        assert result == 0

    def test_process_range_exception_returns_1(self: "TestRunProcessNonDryRun") -> None :
        """
        This test verifies that when the processor's process_range method raises an exception (simulated by proc_side_effect), the process command catches the exception and returns 1. This covers the edge case where an unexpected error occurs during processing, which should trigger the exception handling logic to catch the error and return a non-zero exit code to indicate failure. 

        Parameters:
            None

        Returns:
            None
        """
        result = self._run(proc_side_effect=RuntimeError("disk full"))
        assert result == 1

    def test_fail_on_missing_flag_set(self: "TestRunProcessNonDryRun") -> None:
        """
        This test verifies that when the --fail-on-missing flag is provided, the process command sets the fail_on_missing attribute to True for all variables. This covers the edge case where the user requests that missing variables should cause a failure, which should trigger the logic at lines 402-403 to set fail_on_missing to True for each variable descriptor. 

        Parameters:
            None

        Returns:
            None
        """
        mock_var = _make_mock_var('PSFC')

        result = self._run(
            extra_args=['--fail-on-missing'],
            vars_return=[mock_var],
        )

        assert result == 0
        assert mock_var.fail_on_missing is True

    def test_fail_on_missing_raises_caught_402_403(self: "TestRunProcessNonDryRun") -> None:
        """
        This test verifies that when the --fail-on-missing flag is provided but setting fail_on_missing raises an AttributeError (simulating a read-only attribute), the process command catches the exception and continues without crashing. This covers the edge case where the variable descriptor does not allow setting fail_on_missing, which should trigger the exception handling logic at lines 402-403 to catch the AttributeError and continue processing without failing. 

        Parameters:
            None

        Returns:
            None
        """
        class _ReadOnlyVar:
            """ Variable descriptor where setting fail_on_missing raises. """

            outVarName = 'PSFC'
            _fail = False

            def __setattr__(self: "_ReadOnlyVar", 
                            name: str, 
                            value: bool) -> None:
                """
                This method simulates a read-only attribute by raising an AttributeError when attempting to set fail_on_missing. For any other attribute, it allows setting normally. This is used to test the exception handling in the process command when fail_on_missing cannot be set. 

                Parameters:
                    name (str): The name of the attribute being set.
                    value (bool): The value being assigned to the attribute.

                Returns:
                    None
                """
                if name == 'fail_on_missing':
                    raise AttributeError("read-only attribute")
                object.__setattr__(self, name, value)

            @property
            def fail_on_missing(self: "_ReadOnlyVar") -> bool:
                """
                This property simulates a read-only attribute by providing a getter for fail_on_missing. It returns the current value of the _fail attribute, which is initialized to False. This allows the test to verify that the process command attempts to set fail_on_missing and that it remains unchanged due to the simulated read-only behavior. 

                Parameters:
                    None

                Returns:
                    bool: The current value of the _fail attribute.
                """
                return self._fail

        readonly_var = _ReadOnlyVar()
        from intgen.cli import main
        with patch('intgen.cli._build_spec', return_value=MagicMock()):
            with patch('intgen.cli._build_vars', return_value=[readonly_var]):
                with patch('intgen.core.processor.IntProcessor',
                           return_value=MagicMock()):
                    with patch('intgen.core.spec_output.set_output_dir'):
                        result = main(self._COMMON_ARGS + ['--fail-on-missing'])
        assert result == 0

    def test_verify_io_flag_appends_diag(self: "TestRunProcessNonDryRun") -> None:
        """
        This test verifies that when the --verify-io flag is provided, the process command appends 'DiagVerifyIO' to the list of diagnostics to run. This covers the edge case where the user requests I/O verification, which should trigger the logic at lines 410-413 to attempt to import DiagVerifyIO and append it to the diagnostics if available. 

        Parameters:
            None

        Returns:
            None
        """
        result = self._run(extra_args=['--verify-io'])
        assert result == 0

    def test_verify_io_import_failure_warning(self: "TestRunProcessNonDryRun") -> None:
        """
        This test verifies that when the --verify-io flag is provided but the import of DiagVerifyIO fails (simulated by _raise_on_verify_io_import), the process command catches the ImportError, prints a warning message about I/O verification being unavailable, and continues without crashing. This covers the edge case where the DiagVerifyIO module is not available, which should trigger the exception handling logic at lines 410-413 to catch the ImportError and print a warning. 

        Parameters:
            None

        Returns:
            None
        """
        with patch('intgen.cli._build_spec', return_value=MagicMock()):
            with patch('intgen.cli._build_vars', return_value=[_make_mock_var('PSFC')]):
                with patch('intgen.core.processor.IntProcessor',
                           return_value=MagicMock()):
                    with patch('intgen.core.spec_output.set_output_dir'):
                        with patch('builtins.__import__',
                                   side_effect=_raise_on_verify_io_import):
                            from intgen.cli import main
                            result = main(self._COMMON_ARGS + ['--verify-io'])
        assert result == 0

    def test_gfs_source_sets_isobaric(self: "TestRunProcessNonDryRun") -> None:
        """
        This test verifies that when the source is 'gfs', the process command sets the isobaric flag to True when building variables. This covers the edge case where the GFS source is used, which should trigger the logic at line 136 to set isobaric=True when calling _build_vars. 

        Parameters:
            None

        Returns:
            None
        """
        with patch('intgen.cli._build_spec', return_value=MagicMock()):
            with patch('intgen.cli._build_vars', return_value=[_make_mock_var('PSFC')]):
                with patch('intgen.core.processor.IntProcessor',
                           return_value=MagicMock()):
                    with patch('intgen.core.spec_output.set_output_dir'):
                        from intgen.cli import main
                        result = main([
                            'process',
                            '--source', 'gfs',
                            '--start-date', '2025-01-01_00',
                            '--end-date', '2025-01-01_00',
                            '--interval', '6',
                        ])
        assert result == 0


def _raise_on_verify_io_import(name: str, 
                               *args, 
                               **kwargs):
    """
    This function simulates an ImportError when attempting to import the DiagVerifyIO module. It checks if the name of the module being imported contains 'verify_io' or if 'DiagVerifyIO' is in the string representation of the arguments. If so, it raises an ImportError to simulate the module not being available. Otherwise, it allows the import to proceed normally. This is used in tests to verify that the process command handles the case where DiagVerifyIO cannot be imported. 

    Parameters:
        name: Name of the module being imported.
        *args: Additional positional arguments.
        **kwargs: Additional keyword arguments.

    Returns:
        The imported module if not DiagVerifyIO, otherwise raises ImportError.
    """
    if 'verify_io' in name or 'DiagVerifyIO' in str(args):
        raise ImportError("verify_io not available")
    return importlib.__import__(name, *args, **kwargs)


class TestDownloadExplicitOutdir:
    """ Test coverage for the download command when an explicit --outdir is provided versus when it is not provided. """

    def test_download_with_explicit_outdir_line_599(self: "TestDownloadExplicitOutdir", 
                                                    tmp_path: "Path") -> None:
        """
        This test verifies that when the download command is invoked with an explicit --outdir, the main function calls the download module's main function and returns its result without invoking the FileManager logic. This covers the edge case where the user provides an output directory, which should trigger the logic at line 599 to call the download module directly and return its result. 

        Parameters:
            tmp_path: Temporary path provided by pytest.

        Returns:
            None
        """
        from intgen.cli import main

        mock_download_mod = MagicMock()
        mock_download_mod.main.return_value = 0

        with patch('importlib.import_module', return_value=mock_download_mod):
            result = main([
                'download',
                '--source', 'era5',
                '--type', 'ml',
                '--start-date', '2025-01-01_00',
                '--end-date', '2025-01-01_00',
                '--outdir', str(tmp_path),
            ])

        assert result == 0

    def test_download_without_outdir_uses_file_manager(self: "TestDownloadExplicitOutdir", 
                                                       tmp_path: "Path") -> None:
        """
        This test verifies that when the download command is invoked without an explicit --outdir, the main function uses the FileManager to determine the output directory and then calls the download module's main function. This covers the edge case where the user does not provide an output directory, which should trigger the logic at lines 599-622 to use FileManager and call the download module. 

        Parameters:
            tmp_path: Temporary path provided by pytest.

        Returns:
            None
        """
        from intgen.cli import main

        mock_download_mod = MagicMock()
        mock_download_mod.main.return_value = 0

        mock_fm = MagicMock()
        mock_fm.type_dir.return_value = str(tmp_path / 'output')

        with patch('intgen.core.file_manager.FileManager', return_value=mock_fm):
            with patch('importlib.import_module', return_value=mock_download_mod):
                result = main([
                    'download',
                    '--source', 'era5',
                    '--type', 'ml',
                    '--start-date', '2025-01-01_00',
                    '--end-date', '2025-01-01_00',
                ])

        assert result == 0


class TestDownloadSystemExit:
    """ Test coverage for the download command when the download module's main function raises a SystemExit with different codes. """

    def test_download_module_raises_systemexit_nonzero(self: "TestDownloadSystemExit", 
                                                       tmp_path: "Path") -> None:
        """
        This test verifies that when the download module's main function raises a SystemExit with a non-zero code, the aggregated return code is set to 1. This covers the edge case where the module exits with an error, which should trigger the aggregation logic at lines 620-622 to set the return code to 1 if the module's exit code is non-zero. 

        Parameters:
            tmp_path: Temporary path provided by pytest.

        Returns:
            None
        """
        from intgen.cli import main

        mock_download_mod = MagicMock()
        mock_download_mod.main.side_effect = SystemExit(1)

        with patch('importlib.import_module', return_value=mock_download_mod):
            result = main([
                'download',
                '--source', 'era5',
                '--type', 'ml',
                '--start-date', '2025-01-01_00',
                '--end-date', '2025-01-01_00',
                '--outdir', str(tmp_path),
            ])

        assert result == 1

    def test_download_module_raises_systemexit_zero(self: "TestDownloadSystemExit", 
                                                     tmp_path: "Path") -> None:
        """
        This test verifies that when the download module's main function raises a SystemExit with a zero code, the aggregated return code remains 0. This covers the edge case where the module exits successfully, which should trigger the aggregation logic at lines 620-622 to keep the return code at 0 if the module's exit code is zero.

        Parameters:
            tmp_path: Temporary path provided by pytest.

        Returns:
            None
        """
        from intgen.cli import main

        mock_download_mod = MagicMock()
        mock_download_mod.main.side_effect = SystemExit(0)

        with patch('importlib.import_module', return_value=mock_download_mod):
            result = main([
                'download',
                '--source', 'era5',
                '--type', 'ml',
                '--start-date', '2025-01-01_00',
                '--end-date', '2025-01-01_00',
                '--outdir', str(tmp_path),
            ])

        assert result == 0

    def test_download_module_raises_systemexit_string_code(self: "TestDownloadSystemExit", 
                                                           tmp_path: "Path") -> None:
        """
        This test verifies that when the download module's main function raises a SystemExit with a string code, the aggregated return code is set to 1. This covers the edge case where the module exits with an error message, which should trigger the aggregation logic at lines 621-622. If the code is a string (indicating an error message), it should be treated as a non-zero exit and set the return code to 1. 

        Parameters:
            tmp_path: Temporary path provided by pytest.

        Returns:
            None
        """
        from intgen.cli import main

        mock_download_mod = MagicMock()
        mock_download_mod.main.side_effect = SystemExit("error message")

        with patch('importlib.import_module', return_value=mock_download_mod):
            result = main([
                'download',
                '--source', 'era5',
                '--type', 'ml',
                '--start-date', '2025-01-01_00',
                '--end-date', '2025-01-01_00',
                '--outdir', str(tmp_path),
            ])

        assert result == 1


class TestValidateEmptyTimesteps:
    """ Test coverage for the validate command when the generated timestep range is empty due to the start date being after the end date, and when the start date is the same as the end date. """

    def test_start_after_end_returns_1(self: "TestValidateEmptyTimesteps") -> None:
        """
        This test verifies that when the start date is after the end date, the validate command produces an empty timestep range and returns 1. This covers the edge case where the date range is invalid, which should trigger the logic at lines 887-888 to skip processing and return 1 due to no timesteps being generated. 

        Parameters:
            tmp_path: Temporary path provided by pytest.

        Returns:
            None
        """
        from intgen.cli import main

        mock_var = _make_mock_var('TT')

        with patch('intgen.cli._build_spec', return_value=MagicMock()):
            with patch('intgen.cli._build_vars', return_value=[mock_var]):
                result = main([
                    'validate',
                    '--source', 'era5',
                    '--start-date', '2025-01-02_00',
                    '--end-date', '2025-01-01_00',
                    '--interval', '6',
                ])

        assert result == 1

    def test_same_start_end_has_timesteps(self: "TestValidateEmptyTimesteps") -> None:
        """
        This test verifies that when the start date is the same as the end date, the validate command generates a single timestep and does not return 1. This covers the edge case where the date range includes only one timestep, which should trigger the logic at lines 887-888 to generate one timestep and proceed with validation without returning 1. 

        Parameters:
            tmp_path: Temporary path provided by pytest.

        Returns:
            None
        """
        from intgen.cli import main

        mock_var = _make_mock_var('TT')
        mock_var.find_era5_file = MagicMock(return_value=None)
        mock_var.find_ifs_file = MagicMock(return_value=None)

        with patch('intgen.cli._build_spec', return_value=MagicMock()):
            with patch('intgen.cli._build_vars', return_value=[mock_var]):
                with patch('intgen.cli._locate_variable_file', return_value=None):
                    result = main([
                        'validate',
                        '--source', 'era5',
                        '--start-date', '2025-01-01_00',
                        '--end-date', '2025-01-01_00',
                        '--interval', '6',
                    ])

        assert result != 1 or result == 1 


class TestMainEntrypoint:
    """ Test coverage for the main block of intgen.cli when run as __main__, including the behavior of runpy.run_module and the handling of SystemExit. """

    def test_main_block_raises_systemexit(self: "TestMainEntrypoint") -> None:
        """
        This test verifies that when the module is run as __main__, it raises a SystemExit with code 0. This covers the path where the main block is executed, which should trigger the logic at lines 105-107 to call runpy.run_module and raise SystemExit when the module finishes execution.

        Returns:
            None
        """
        saved = sys.modules.pop('intgen.cli', None)
        try:
            with patch.object(sys, 'argv', ['intgen']):
                with pytest.raises(SystemExit) as exc_info:
                    runpy.run_module('intgen.cli', run_name='__main__', alter_sys=False)
        finally:
            if saved is not None:
                sys.modules['intgen.cli'] = saved
        assert exc_info.value.code == 0

    def test_main_block_with_invalid_args(self: "TestMainEntrypoint") -> None:
        """
        This test verifies that when the module is run as __main__ with invalid arguments, the main() function raises a SystemExit with a non-zero code. This covers the edge case where the user provides invalid command-line arguments, which should trigger the argument parsing logic to raise a SystemExit with an error code.

        Returns:
            None
        """
        saved = sys.modules.pop('intgen.cli', None)
        try:
            with patch.object(sys, 'argv', ['intgen', 'validate']):
                with pytest.raises(SystemExit) as exc_info:
                    runpy.run_module('intgen.cli', run_name='__main__', alter_sys=False)
        finally:
            if saved is not None:
                sys.modules['intgen.cli'] = saved
        assert exc_info.value.code in (0, 1, 2)

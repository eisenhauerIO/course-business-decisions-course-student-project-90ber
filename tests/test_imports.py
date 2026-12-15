"""Smoke tests to verify all modules can be imported."""


def test_import_tables():
    """Test that tables module can be imported."""
    from auxiliary import tables

    assert hasattr(tables, "calc_table_2")


def test_import_plots():
    """Test that plots module can be imported."""
    from auxiliary import plots

    assert hasattr(plots, "rule_plot")

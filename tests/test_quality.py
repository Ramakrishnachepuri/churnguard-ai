from __future__ import annotations

import json

import pytest

from churnguard.pipeline import connect
from churnguard.quality import DataQualityError, run_checks


def test_generated_data_passes_error_checks(small_paths):
    report = json.loads(small_paths.dq_report_file.read_text())
    errors = [c for c in report["checks"] if c["severity"] == "error" and not c["passed"]]
    assert errors == []
    # the generator injects duplicate usage rows; staging must remove them
    assert report["layer_rows"]["staging_usage_rows"] < report["layer_rows"]["raw_usage_rows"]


def test_checks_catch_broken_data(small_paths, tmp_path):
    db = tmp_path / "copy.duckdb"
    db.write_bytes(small_paths.warehouse.read_bytes())
    con = connect(db)
    try:
        con.execute("INSERT INTO staging.customers SELECT * FROM staging.customers LIMIT 1")
        con.execute(
            "UPDATE staging.invoices SET amount = -5 WHERE invoice_id = (SELECT min(invoice_id) FROM staging.invoices)"
        )
        with pytest.raises(DataQualityError, match="customers_pk_unique.*amounts_non_negative"):
            run_checks(con)
    finally:
        con.close()

"""Table validation shared by every reader and writer of a parquet table.

ADR 0002.
"""

from pathlib import Path

import pandas as pd
import pandera.pandas as pa


def validate(schema: pa.DataFrameSchema, df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """`df` validated by `schema`; else an error naming `path` and each failing check."""
    try:
        return schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        cases = err.failure_cases[["column", "check", "failure_case"]].drop_duplicates(["column", "check"])
        raise ValueError(f"{path} breaks its schema:\n{cases.to_string(index=False)}") from None

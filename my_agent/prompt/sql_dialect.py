# -*- coding: utf-8 -*-
"""Database-specific SQL generation guidance."""

SQL_DIALECT_GUIDANCE = {
    "mysql": """
- Use MySQL syntax.
- Limit rows with LIMIT n.
- Concatenate strings with CONCAT().
- Handle null values with IFNULL() or COALESCE().
- Use NOW() for the current timestamp.
- Escape identifiers with backticks.
""",
    "postgresql": """
- Use PostgreSQL syntax.
- Limit rows with LIMIT n.
- Concatenate strings with || or CONCAT().
- Handle null values with COALESCE().
- Use NOW() for the current timestamp.
- Escape identifiers with double quotes.
""",
    "oracle": """
- Use Oracle SQL syntax.
- Prefer FETCH FIRST n ROWS ONLY for row limits; use ROWNUM for older versions.
- Concatenate strings with ||.
- Handle null values with NVL() or COALESCE().
- Use SYSDATE for the current timestamp.
- Escape identifiers with double quotes.
""",
    "sqlserver": """
- Use SQL Server T-SQL syntax.
- Limit rows with TOP n; use OFFSET ... FETCH for pagination.
- Concatenate strings with CONCAT() or +.
- Handle null values with ISNULL() or COALESCE().
- Use GETDATE() for the current timestamp.
- Escape identifiers with square brackets.
""",
    "sqlite": """
- Use SQLite syntax.
- Limit rows with LIMIT n.
- Concatenate strings with ||.
- Handle null values with IFNULL() or COALESCE().
- Use datetime('now') for the current timestamp.
- Escape identifiers with double quotes.
""",
}

DIALECT_NAMES = {
    "mysql": "MySQL",
    "postgresql": "PostgreSQL",
    "oracle": "Oracle",
    "sqlserver": "SQL Server",
    "sqlite": "SQLite",
}


def build_sql_generate_prompt(base_prompt: str, db_type: str) -> str:
    """Add a high-priority SQL dialect contract to the SQLExecutor prompt."""
    normalized_type = str(db_type or "mysql").lower()
    guidance = SQL_DIALECT_GUIDANCE.get(normalized_type)
    if not guidance:
        supported = ", ".join(sorted(SQL_DIALECT_GUIDANCE))
        raise ValueError(f"Unsupported SQL dialect: {db_type}. Supported dialects: {supported}")

    dialect_name = DIALECT_NAMES[normalized_type]
    override = f"""
## Active database dialect (highest priority)
The database type selected in the frontend configuration is **{dialect_name}**.
Generate SQL that can be executed directly by {dialect_name}.
If the legacy prompt below contains MySQL-specific examples, ignore those examples
and follow this section instead.
{guidance}
"""
    return override + "\n" + base_prompt

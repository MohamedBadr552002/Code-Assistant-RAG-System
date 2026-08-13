"""
SQLite Data Analyzer Tool.

Handles:
- Loading datasets (CSV files or raw bytes) into SQLite3 tables
- Schema extraction and inspection
- LLM-based SQL query generation from natural language (supports English & Arabic)
- Validating and executing SQL queries against SQLite3
- LLM-based analysis result explanation
"""

import os
import re
import sqlite3
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd

from src.core.llm_client import LLMClient


_SQL_GEN_SYSTEM_PROMPT = """You are an expert SQL database engineer and data analyst.
Your task is to generate a valid, executable SQLite3 SQL query based on a user's natural language request and the provided database schema.

Important Rules:
1. Return ONLY the raw SQL query without explanations or markdown formatting (or inside a ```sql block).
2. Use ONLY SQLite3 compatible functions and syntax.
3. Use the table names and column names specified in the database schema.
4. Support natural language inputs in any language, including English and Arabic.
5. Do NOT execute destructive operations like DROP, DELETE, or UPDATE — generate only SELECT queries.

Database Schema:
{schema}
"""

_EXPLAIN_SYSTEM_PROMPT = """You are an expert data analyst.
Explain the data analysis results clearly, concisely, and insightfully based on the user's query and the executed SQL query output.

Guidelines:
- Match the language of the user's query (if user asked in Arabic, respond in Arabic; if in English, respond in English).
- Summarize key findings, highlights, top items, trends, or aggregations from the query output.
- Keep the response clear, structured, and easy to read.

User Query: {user_query}
Executed SQL: {sql_query}
Result Columns: {columns}
Result Data (sample/full): {rows}
"""


class SQLiteDataAnalyzer:
    def __init__(self, db_path: Optional[str] = None, llm_client: Optional[LLMClient] = None):
        if db_path is None:
            db_dir = Path(__file__).parent.parent.parent / "data" / "datasets"
            db_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = str(db_dir / "analysis_db.sqlite3")
        else:
            self.db_path = db_path

        self.llm = llm_client or LLMClient()
        self._ensure_sample_data_if_empty()

    def _ensure_sample_data_if_empty(self) -> None:
        """Create a sample table if database has no tables yet."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        if not tables:
            # Seed a sample 'sales' table for immediate out-of-the-box testing
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sales (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_name TEXT,
                    category TEXT,
                    sales INTEGER,
                    price REAL,
                    date TEXT
                )
            """)
            sample_records = [
                ("Laptop", "Electronics", 125000, 1200.0, "2024-01-15"),
                ("Smartphone", "Electronics", 85000, 800.0, "2024-01-16"),
                ("T-Shirt", "Clothing", 42000, 25.0, "2024-01-17"),
                ("Jeans", "Clothing", 45000, 50.0, "2024-01-18"),
                ("Coffee Maker", "Home & Kitchen", 34000, 75.0, "2024-01-19"),
                ("Blender", "Home & Kitchen", 20000, 45.0, "2024-01-20"),
                ("Fiction Novel", "Books", 15000, 15.0, "2024-01-21"),
                ("Tech Guide", "Books", 8000, 30.0, "2024-01-22")
            ]
            cursor.executemany(
                "INSERT INTO sales (product_name, category, sales, price, date) VALUES (?, ?, ?, ?, ?)",
                sample_records
            )
            conn.commit()
        conn.close()

    def load_csv(self, file_path_or_bytes, table_name: str) -> str:
        """Load a CSV file or bytes into an SQLite table."""
        # Sanitize table name
        sanitized_table = re.sub(r'\W+', '_', table_name.strip()).lower()
        if not sanitized_table:
            sanitized_table = "dataset"

        df = pd.read_csv(file_path_or_bytes)
        conn = sqlite3.connect(self.db_path)
        df.to_sql(sanitized_table, conn, if_exists="replace", index=False)
        conn.close()
        return sanitized_table

    def get_schema(self) -> str:
        """Inspect and return schema details for all tables in the SQLite database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        tables = [row[0] for row in cursor.fetchall()]

        if not tables:
            conn.close()
            return "No tables found in database."

        schema_parts = []
        for table in tables:
            cursor.execute(f"PRAGMA table_info({table});")
            columns = cursor.fetchall()
            col_desc = ", ".join([f"{col[1]} ({col[2]})" for col in columns])

            # Get 2 sample rows
            cursor.execute(f"SELECT * FROM {table} LIMIT 2;")
            sample_rows = cursor.fetchall()

            schema_parts.append(
                f"Table: {table}\n"
                f"  Columns: {col_desc}\n"
                f"  Sample Rows: {sample_rows}"
            )

        conn.close()
        return "\n\n".join(schema_parts)

    def generate_sql(self, user_query: str) -> str:
        """Generate SQL query from natural language user request."""
        schema = self.get_schema()
        system = _SQL_GEN_SYSTEM_PROMPT.format(schema=schema)
        raw_response = self.llm.complete(
            system=system,
            messages=[{"role": "user", "content": user_query}],
            temperature=0.0,
            max_tokens=300
        ).strip()

        # Clean markdown code blocks if present
        sql_match = re.search(r"```(?:sql)?\s*(.*?)\s*```", raw_response, re.DOTALL | re.IGNORECASE)
        if sql_match:
            sql_query = sql_match.group(1).strip()
        else:
            select_match = re.search(r"(SELECT\b.*)", raw_response, re.DOTALL | re.IGNORECASE)
            if select_match:
                sql_query = select_match.group(1).strip()
            else:
                sql_query = raw_response.strip()

        # Keep only the query up to the first semicolon if followed by text
        if ";" in sql_query:
            sql_query = sql_query.split(";")[0].strip() + ";"

        return sql_query

    def execute_sql(self, sql_query: str) -> Dict[str, Any]:
        """Execute SQL query safely and return results dict."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            cursor.execute(sql_query)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = cursor.fetchall()
            conn.close()

            # Format rows to serializable types
            formatted_rows = [
                [float(val) if isinstance(val, (int, float)) else str(val) if val is not None else "" for val in row]
                for row in rows
            ]

            return {
                "success": True,
                "query": sql_query,
                "columns": columns,
                "rows": formatted_rows,
                "row_count": len(formatted_rows),
                "error": None
            }
        except Exception as e:
            conn.close()
            return {
                "success": False,
                "query": sql_query,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "error": str(e)
            }

    def explain_result(self, user_query: str, sql_query: str, columns: List[str], rows: List[List[Any]]) -> str:
        """Generate LLM explanation of the query results."""
        if not rows:
            return "No data returned for this query."

        sample_rows = rows[:20]  # Cap rows for prompt size
        system = _EXPLAIN_SYSTEM_PROMPT.format(
            user_query=user_query,
            sql_query=sql_query,
            columns=columns,
            rows=sample_rows
        )
        return self.llm.complete(
            system=system,
            messages=[{"role": "user", "content": "Explain the analysis results."}],
            temperature=0.2,
            max_tokens=500
        ).strip()

    def analyze_query(self, user_query: str) -> Dict[str, Any]:
        """Complete pipeline: NL Query -> SQL -> Execution -> Explanation."""
        sql_query = self.generate_sql(user_query)
        exec_result = self.execute_sql(sql_query)

        if exec_result["success"]:
            explanation = self.explain_result(
                user_query=user_query,
                sql_query=sql_query,
                columns=exec_result["columns"],
                rows=exec_result["rows"]
            )
            exec_result["explanation"] = explanation
        else:
            exec_result["explanation"] = f"Execution failed: {exec_result['error']}"

        return exec_result

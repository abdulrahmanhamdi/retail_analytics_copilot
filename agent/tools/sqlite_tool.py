import sqlite3
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple


class SQLiteTool:
    """
    Simple SQLite helper for:
    - opening/closing connections safely
    - running SELECT queries
    - introspecting schema (tables / columns)
    """

    def __init__(self, db_path: str):
        self.db_path = db_path

    @contextmanager
    def _get_conn(self):
        conn = sqlite3.connect(self.db_path)
        # Return rows as dict-like objects
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def execute_select(
        self,
        sql: str,
        params: Optional[Tuple[Any, ...]] = None,
        max_rows: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Run a SELECT query and return:
        {
          "success": bool,
          "error": Optional[str],
          "columns": List[str],
          "rows": List[Dict[str, Any]]
        }
        """
        if params is None:
            params = ()

        try:
            with self._get_conn() as conn:
                cur = conn.cursor()
                cur.execute(sql, params)
                rows = cur.fetchall()

                if max_rows is not None:
                    rows = rows[:max_rows]

                columns = [desc[0] for desc in cur.description] if cur.description else []

                return {
                    "success": True,
                    "error": None,
                    "columns": columns,
                    "rows": [dict(r) for r in rows],
                }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "columns": [],
                "rows": [],
            }

    def list_tables(self) -> List[str]:
        """
        Return a list of user tables in the database.
        """
        sql = """
        SELECT name FROM sqlite_master
        WHERE type='table'
        ORDER BY name;
        """
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute(sql)
            return [row["name"] for row in cur.fetchall()]

    def get_table_columns(self, table_name: str) -> List[Dict[str, Any]]:
        """
        Return PRAGMA info about a table's columns.
        Each item:
        {
          "cid": int,
          "name": str,
          "type": str,
          "notnull": int,
          "dflt_value": Any,
          "pk": int
        }
        """
        pragma_sql = f'PRAGMA table_info("{table_name}");'
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute(pragma_sql)
            rows = cur.fetchall()
            return [dict(r) for r in rows]

    def get_schema_summary(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Return a dict: { table_name: [columns...] }
        Useful for NL→SQL module (to know available fields).
        """
        schema: Dict[str, List[Dict[str, Any]]] = {}
        for table in self.list_tables():
            schema[table] = self.get_table_columns(table)
        return schema

"""
Automated Test Suite for FastAPI Endpoints.
Tests:
- Root health check
- Data analysis text query (English & Arabic)
- Data analysis tables schema
- Code execution runner
- Knowledge base stats & document addition & similarity search
- Memory get and clear
- Voice saved files listing
"""

import os
import sys
import unittest
from fastapi.testclient import TestClient

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main import app

client = TestClient(app)


class TestFastAPIEndpoints(unittest.TestCase):

    def test_root_health_check(self):
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        json_data = response.json()
        self.assertEqual(json_data["status"], "online")
        self.assertIn("endpoints", json_data)

    def test_data_analysis_tables(self):
        response = client.get("/api/analysis/tables")
        self.assertEqual(response.status_code, 200)
        self.assertIn("schema", response.json())

    def test_data_analysis_query_english(self):
        response = client.post("/api/analysis/query-text", json={"query": "Show total sales by category"})
        self.assertEqual(response.status_code, 200)
        res = response.json()
        self.assertTrue(res["success"])
        self.assertIn("sales", res["generated_sql"].lower())
        self.assertGreater(res["row_count"], 0)
        self.assertIsNotNone(res["explanation"])

    def test_data_analysis_query_arabic(self):
        response = client.post("/api/analysis/query-text", json={"query": "عرض إجمالي المبيعات حسب الفئة"})
        self.assertEqual(response.status_code, 200)
        res = response.json()
        self.assertTrue(res["success"])
        self.assertGreater(res["row_count"], 0)

    def test_code_execution(self):
        response = client.post("/api/code/execute", json={"code": "print('Hello FastAPI Code Execution')"})
        self.assertEqual(response.status_code, 200)
        res = response.json()
        self.assertTrue(res["success"])
        self.assertIn("Hello FastAPI Code Execution", res["stdout"])

    def test_knowledge_base_stats(self):
        response = client.get("/api/knowledge/stats")
        self.assertEqual(response.status_code, 200)
        self.assertIn("total_chunks", response.json())

    def test_knowledge_base_add_and_search(self):
        add_res = client.post("/api/knowledge/documents", json={
            "text": "FastAPI is a modern, fast web framework for building APIs with Python.",
            "source": "test_script"
        })
        self.assertEqual(add_res.status_code, 200)
        self.assertIn("inserted_ids", add_res.json())

        search_res = client.post("/api/knowledge/search", json={
            "query": "What is FastAPI?",
            "top_k": 2
        })
        self.assertEqual(search_res.status_code, 200)
        self.assertGreater(len(search_res.json()["hits"]), 0)

    def test_memory_endpoints(self):
        get_res = client.get("/api/memory")
        self.assertEqual(get_res.status_code, 200)
        self.assertIn("total_turns", get_res.json())

        clear_res = client.post("/api/memory/clear")
        self.assertEqual(clear_res.status_code, 200)
        self.assertEqual(clear_res.json()["message"], "Conversation memory and preferences successfully cleared.")

    def test_voice_saved_files(self):
        response = client.get("/api/voice/saved-files")
        self.assertEqual(response.status_code, 200)
        self.assertIsInstance(response.json(), list)


if __name__ == "__main__":
    unittest.main()

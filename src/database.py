"""
Database Module for Fuji Apple Ripeness Classification.
Manages persistent classification history using SQLite.
"""

import os
import sqlite3
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "data", "history.db")


class HistoryDatabase:
    def __init__(self, db_path=DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.init_db()

    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self):
        with self.get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    thumbnail_base64 TEXT,
                    timestamp TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    prob_mentah REAL DEFAULT 0.0,
                    prob_setengah REAL DEFAULT 0.0,
                    prob_matang REAL DEFAULT 0.0,
                    mean_r REAL NOT NULL,
                    mean_g REAL NOT NULL,
                    mean_b REAL NOT NULL,
                    mean_h REAL NOT NULL,
                    mean_s REAL NOT NULL,
                    mean_v REAL NOT NULL,
                    std_h REAL DEFAULT 0.0,
                    std_s REAL DEFAULT 0.0,
                    std_v REAL DEFAULT 0.0,
                    red_percentage REAL DEFAULT 0.0,
                    green_percentage REAL DEFAULT 0.0,
                    yellow_percentage REAL DEFAULT 0.0,
                    warning TEXT
                )
            """)
            # Migrate existing DBs safely if new columns are missing
            existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(history)").fetchall()}
            for col in ("std_h", "std_s", "std_v", "red_percentage", "green_percentage", "yellow_percentage"):
                if col not in existing_cols:
                    conn.execute(f"ALTER TABLE history ADD COLUMN {col} REAL DEFAULT 0.0")
            conn.commit()

    def add_history(self, filename, prediction, confidence, probabilities, features, thumbnail_base64=None, warning=None):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        prob_mentah = probabilities.get("mentah", 0.0)
        prob_setengah = probabilities.get("setengah_matang", 0.0)
        prob_matang = probabilities.get("matang", 0.0)

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO history (
                    filename, thumbnail_base64, timestamp, prediction, confidence,
                    prob_mentah, prob_setengah, prob_matang,
                    mean_r, mean_g, mean_b, mean_h, mean_s, mean_v,
                    std_h, std_s, std_v, red_percentage, green_percentage, yellow_percentage,
                    warning
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                filename,
                thumbnail_base64,
                timestamp,
                prediction,
                float(confidence),
                float(prob_mentah),
                float(prob_setengah),
                float(prob_matang),
                float(features.get("mean_r", 0.0)),
                float(features.get("mean_g", 0.0)),
                float(features.get("mean_b", 0.0)),
                float(features.get("mean_h", 0.0)),
                float(features.get("mean_s", 0.0)),
                float(features.get("mean_v", 0.0)),
                float(features.get("std_h", 0.0)),
                float(features.get("std_s", 0.0)),
                float(features.get("std_v", 0.0)),
                float(features.get("red_percentage", 0.0)),
                float(features.get("green_percentage", 0.0)),
                float(features.get("yellow_percentage", 0.0)),
                warning
            ))
            conn.commit()
            return cursor.lastrowid

    def get_all_history(self, limit=100, offset=0):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM history ORDER BY id DESC LIMIT ? OFFSET ?
            """, (limit, offset))
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def get_history_count(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM history")
            return cursor.fetchone()[0]

    def delete_history(self, entry_id):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM history WHERE id = ?", (entry_id,))
            conn.commit()
            return cursor.rowcount > 0

    def clear_all_history(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM history")
            conn.commit()
            return True

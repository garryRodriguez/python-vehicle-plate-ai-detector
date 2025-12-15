import sqlite3

conn = sqlite3.connect("plates.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS plates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plate_text TEXT,
    confidence REAL,
    image_path TEXT,
    timestamp TEXT
)
""")

conn.commit()
conn.close()
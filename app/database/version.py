"""Cache identity for SQLite snapshots, including WAL changes and replacement."""
def database_version():
    from app.config import DATABASE_PATH
    paths = (DATABASE_PATH, DATABASE_PATH.with_name(DATABASE_PATH.name + '-wal'))
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size, p.stat().st_ino) if p.exists() else (str(p), 0, 0, 0) for p in paths)

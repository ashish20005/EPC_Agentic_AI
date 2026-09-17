from pathlib import Path     #it loads the database schema and write its description as text and prints successfull message on output file path 

from app.database.schema_reader import format_schema_for_llm


BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_PATH = BASE_DIR / "data" / "schema_description.txt"


def export_schema() -> None:
    schema_text = format_schema_for_llm()

    OUTPUT_PATH.write_text(
        schema_text,
        encoding="utf-8",
    )

    print("Schema description exported successfully.")
    print(f"Output file: {OUTPUT_PATH}")


if __name__ == "__main__":
    export_schema()
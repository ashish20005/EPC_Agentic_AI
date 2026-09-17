from app.database.schema_reader import (
    format_schema_for_llm,
    get_table_names,
    read_database_schema,
)


def test_schema_reader() -> None:
    table_names = get_table_names()

    print("Database tables:\n")

    for table_name in table_names:
        print(f"- {table_name}")

    print(f"\nTotal tables: {len(table_names)}")

    schema = read_database_schema()

    print("\nSchema successfully loaded.")

    print(
        f"Tables stored in schema dictionary: "
        f"{len(schema['tables'])}"
    )

    print("\nFormatted schema for the LLM:\n")

    formatted_schema = format_schema_for_llm()

    print(formatted_schema)


if __name__ == "__main__":
    test_schema_reader()
from app.db.database import test_connection


def main():
    result = test_connection()

    print("Database connection successful!")
    print("Query result:", result)


if __name__ == "__main__":
    main()
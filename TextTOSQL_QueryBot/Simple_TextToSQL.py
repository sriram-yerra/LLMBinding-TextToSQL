"""Text-to-SQL application using LangChain, OpenAI, and MySQL.

Configure the environment variables in a .env file before running:

OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=your_model_name
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=workbench
MYSQL_PASSWORD=your_mysql_password
MYSQL_DATABASE=text_to_sql

Install dependencies:
pip install -U langchain langchain-core langchain-community langchain-classic \
    langchain-openai sqlalchemy pymysql python-dotenv
"""

import os
import sys

from dotenv import load_dotenv

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda


PROMPT = ChatPromptTemplate.from_template(
    """
    Based on the table schema below, write a SQL query that answers the user's question.

    Return only the SQL query, without Markdown fences or explanations.
    Return the query on a single line.

    Table schema:
    {schema}

    Question: 
    {question}

    SQL query:
    """
)


def build_sql_chain(db: SQLDatabase, llm: ChatOpenAI):
    """Build a chain that injects the database schema before calling the LLM."""

    def add_schema(inputs: dict) -> dict:
        return {
            **inputs,
            "schema": db.get_table_info(),
        }

    return (
        RunnableLambda(add_schema)
        | PROMPT
        | llm
        | StrOutputParser()
    )


def main() -> None:
    load_dotenv()

    try:
        db = create_database()
        llm = create_llm()

        print("Database connected successfully!")
        print("\nAvailable tables:")
        print(db.get_usable_table_names())

        sql_chain = build_sql_chain(db, llm)

        question = " ".join(sys.argv[1:]).strip()
        if not question:
            question = input("\nAsk a question about your database: ").strip()

        if not question:
            raise ValueError("Please provide a question.")

        sql_query = sql_chain.invoke({"question": question})
        print("\nGenerated SQL query:")
        print(sql_query)

        # Review the generated SQL before executing it against your database.
        confirmation = input("\nExecute this query? [y/N]: ").strip().lower()
        if confirmation == "y":
            result = db.run(sql_query)
            print("\nQuery result:")
            print(result)
        else:
            print("\nQuery was not executed.")

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
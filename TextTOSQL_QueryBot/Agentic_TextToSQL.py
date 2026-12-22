"""MySQL SQL agent using LangChain tools, LangGraph-backed create_agent, and OpenAI.

Create a .env file in this directory with:

OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=your_model_name

Install dependencies:
pip install -U langchain langchain-core langchain-community langchain-openai \
    langchain-classic langsmith langgraph sqlalchemy pymysql python-dotenv

Run:
python text_to_sql_agent.py
python text_to_sql_agent.py "How many products are there in the database?"
"""

import os
import sys

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langsmith import Client


def create_database() -> SQLDatabase:
    """Connect LangChain to the configured MySQL database."""
    host = os.getenv("MYSQL_HOST", "localhost")
    port = int(os.getenv("MYSQL_PORT", "3306"))
    username = os.getenv("MYSQL_USER", "workbench")
    password = os.getenv("MYSQL_PASSWORD")
    database_schema = os.getenv("MYSQL_DATABASE", "text_to_sql")

    if not password:
        raise EnvironmentError("MYSQL_PASSWORD is not set in the .env file.")

    mysql_uri = URL.create(
        drivername="mysql+pymysql",
        username=username,
        password=password,
        host=host,
        port=port,
        database=database_schema,
    )

    engine = create_engine(mysql_uri, pool_pre_ping=True)
    db = SQLDatabase(engine, sample_rows_in_table_info=2)

    print("Database connected successfully!")
    return db


def create_llm() -> ChatOpenAI:
    """Initialize the OpenAI chat model."""
    api_key = os.getenv("OPENAI_API_KEY")
    model_name = os.getenv("OPENAI_MODEL")

    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")
    if not model_name:
        raise EnvironmentError("OPENAI_MODEL is not set.")

    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        reasoning_effort="minimal",
        temperature=0,
    )


def create_sql_agent(db: SQLDatabase, llm: ChatOpenAI):
    """Create the SQL toolkit and the LangGraph-backed agent."""
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    tools = toolkit.get_tools()

    print("\nAvailable SQL tools:")
    for tool in tools:
        print(f"Tool: {tool.name}")
        print(f"Description: {tool.description}")
        print("-" * 60)

    client = Client()
    prompt_template = client.pull_prompt(
        "langchain-ai/sql-agent-system-prompt",
        dangerously_pull_public_prompt=True,
    )

    system_message = prompt_template.format(
        dialect="mysql",
        top_k=5,
    )

    agent_executor = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_message,
    )

    return agent_executor


def run_agent(agent_executor, query: str) -> None:
    """Stream agent state updates and print the latest message."""
    events = agent_executor.stream(
        {"messages": [("user", query)]},
        stream_mode="values",
    )

    for event in events:
        messages = event.get("messages", [])
        if messages:
            messages[-1].pretty_print()


def main() -> None:
    load_dotenv()

    try:
        db = create_database()
        llm = create_llm()
        agent_executor = create_sql_agent(db, llm)

        query = " ".join(sys.argv[1:]).strip()
        if not query:
            query = input("\nAsk a question about your database: ").strip()

        if not query:
            raise ValueError("Please provide a question.")

        run_agent(agent_executor, query)

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
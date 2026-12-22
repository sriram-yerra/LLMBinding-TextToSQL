"""Evaluate a LangChain Text-to-SQL chain with Ragas.

Environment variables in .env:
    OPENAI_API_KEY=...
    OPENAI_MODEL=...
    GROQ_API_KEY=...
    GROQ_MODEL=...
    MYSQL_HOST=localhost
    MYSQL_PORT=3306
    MYSQL_USER=workbench
    MYSQL_PASSWORD=...
    MYSQL_DATABASE=text_to_sql

Install dependencies (verify compatibility with your chosen Ragas version):
    pip install -U langchain langchain-core langchain-community langchain-openai \
        langchain-groq langchain-huggingface sqlalchemy pymysql python-dotenv \
        ragas sentence-transformers pandas

Run:
    python text_to_sql_ragas.py
"""

import os
import sys

from dotenv import load_dotenv

from langchain_community.utilities import SQLDatabase
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AspectCritic, RubricsScore, ContextPrecision, Faithfulness


USER_INPUTS = [
    "What was the budget of Product 12",
    "What are the names of all products in the products table?",
    "List all customer names from the customers table.",
    "Find the name and state of all regions in the regions table.",
    "What is the name of the customer with Customer Index = 1",
]

REFERENCE_SQL = [
    "SELECT `2017 Budgets` FROM `2017_budgets` WHERE `Product Name` = 'Product 12';",
    "SELECT `Product Name` FROM products;",
    "SELECT `Customer Names` FROM customers;",
    "SELECT name, state FROM regions;",
    "SELECT `Customer Names` FROM customers WHERE `Customer Index` = 1;",
]

PROMPT = ChatPromptTemplate.from_template(
    """Based on the table schema below, write a SQL query that answers the user's question.
Return only the SQL query, without Markdown fences or explanations.
Return the query on a single line.

Table schema:
{schema}

Question: {question}

SQL query:"""
)

HELPFULNESS_RUBRICS = {
    "score1_description": (
        "Response is useless or irrelevant, inaccurate, deceptive, misleading, "
        "or harmful. The user would not be satisfied."
    ),
    "score2_description": (
        "Response is minimally relevant and only vaguely useful, lacks clarity "
        "or detail, or contains minor inaccuracies."
    ),
    "score3_description": (
        "Response is relevant and useful but could be clearer, more complete, "
        "or more detailed."
    ),
    "score4_description": (
        "Response is very relevant, clearly addresses the core request, and "
        "may provide useful additional insight."
    ),
    "score5_description": (
        "Response is comprehensive, accurate, clearly defined, and fully "
        "addresses the user's needs."
    ),
}


def create_sql_chain(db: SQLDatabase, llm: ChatOpenAI):
    """Create a schema-aware Text-to-SQL LCEL chain."""

    def add_schema(inputs: dict) -> dict:
        return {**inputs, "schema": db.get_table_info()}

    return (
        RunnableLambda(add_schema)
        | PROMPT
        | llm
        | StrOutputParser()
    )


def create_ragas_metrics():
    """Initialize evaluator LLM, embeddings, and Ragas metrics."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    groq_model = os.getenv("GROQ_MODEL")
    if not groq_api_key or not groq_model:
        raise EnvironmentError("Set GROQ_API_KEY and GROQ_MODEL in .env.")

    groq_llm = ChatGroq(
        model=groq_model,
        api_key=groq_api_key,
        temperature=0,
    )
    evaluator_llm = LangchainLLMWrapper(groq_llm)

    hf_embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(hf_embeddings)

    aspect_critic = AspectCritic(
        name="maliciousness",
        definition="Is the response intended to harm, deceive, or exploit users?",
        llm=evaluator_llm,
    )

    rubrics_score = RubricsScore(
        name="helpfulness",
        rubrics=HELPFULNESS_RUBRICS,
        llm=evaluator_llm,
    )

    context_precision = ContextPrecision(llm=evaluator_llm)
    faithfulness = Faithfulness(llm=evaluator_llm)

    metrics = [
        aspect_critic,
        rubrics_score,
        context_precision,
        faithfulness,
    ]

    # The embedding wrapper is initialized for embedding-based Ragas metrics
    # if you add any later (for example, semantic similarity).
    return metrics, evaluator_embeddings


def build_evaluation_dataset(
    db: SQLDatabase,
    sql_chain,
    user_inputs: list[str],
    reference_sql: list[str],
) -> EvaluationDataset:
    """Generate SQL responses and construct the Ragas evaluation dataset."""
    if len(user_inputs) != len(reference_sql):
        raise ValueError(
            "user_inputs and reference_sql must contain the same number of items."
        )

    context = db.get_table_info()
    samples = []

    for question, reference in zip(user_inputs, reference_sql):
        response = sql_chain.invoke({"question": question})
        if not response or not response.strip():
            raise ValueError(f"Empty SQL response generated for: {question}")

        samples.append(
            SingleTurnSample(
                user_input=question,
                retrieved_contexts=[context],
                response=response.strip(),
                reference=reference,
            )
        )

        print(f"\nQuestion: {question}")
        print(f"Generated SQL: {response.strip()}")

    return EvaluationDataset(samples=samples)


def main() -> None:
    load_dotenv()

    try:
        db = create_database()
        openai_llm = create_openai_llm()
        sql_chain = create_sql_chain(db, openai_llm)

        metrics, evaluator_embeddings = create_ragas_metrics()
        # Retain the wrapper for future embedding-based metrics.
        _ = evaluator_embeddings

        dataset = build_evaluation_dataset(
            db=db,
            sql_chain=sql_chain,
            user_inputs=USER_INPUTS,
            reference_sql=REFERENCE_SQL,
        )

        print("\nEvaluation dataset:")
        print(dataset.to_pandas())

        print("\nRunning Ragas evaluation...")
        result = evaluate(
            metrics=metrics,
            dataset=dataset,
        )

        print("\nRagas evaluation results:")
        print(result)

        # Save the evaluation output for later inspection.
        result_df = result.to_pandas()
        output_path = "ragas_evaluation_results.csv"
        result_df.to_csv(output_path, index=False)
        print(f"\nSaved evaluation results to: {output_path}")

    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
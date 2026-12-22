from langchain_openai import ChatOpenAI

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
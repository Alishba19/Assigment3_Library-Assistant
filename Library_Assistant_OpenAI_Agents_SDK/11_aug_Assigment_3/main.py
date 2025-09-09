# ============================
# 📚 Library Assistant - Agents SDK
# ============================

from agents import (
    Agent, Runner, function_tool, input_guardrail, ModelSettings,
    GuardrailFunctionOutput, InputGuardrailTripwireTriggered,
    RunContextWrapper, OpenAIChatCompletionsModel, RunConfig,
    set_tracing_disabled, TResponseInputItem
)
from pydantic import BaseModel
from openai import AsyncOpenAI
from dotenv import load_dotenv
import os

# 📦 Load environment variables
load_dotenv()
set_tracing_disabled(disabled=True)  # disable tracing (optional)

# 🔐 Load API Key for Gemini
gemini_api_key = os.getenv("GEMINI_API_KEY")

# 🤖 Setup Gemini client
ex_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# 📌 Define model
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=ex_client
)

# ⚙️ Run configuration
config = RunConfig(
    model=model,
    model_provider=ex_client,
)

# 🧑‍🎓 User context
class UserContext(BaseModel):
    name: str

# 📚 In-memory book database
book_db = {
    "1984": {"author": "George Orwell", "copies": 3},
    "Python Programming": {"author": "John Doe", "copies": 2},
    "A Brief History of Time": {"author": "Stephen Hawking", "copies": 0},
    "To Kill a Mockingbird": {"author": "Harper Lee", "copies": 4},
    "The Great Gatsby": {"author": "F. Scott Fitzgerald", "copies": 5},
    "Clean Code": {"author": "Robert C. Martin", "copies": 2},
    "The Catcher in the Rye": {"author": "J.D. Salinger", "copies": 1},
    "The Pragmatic Programmer": {"author": "Andrew Hunt & David Thomas", "copies": 3},
    "The Hobbit": {"author": "J.R.R. Tolkien", "copies": 6},
    "Data Science from Scratch": {"author": "Joel Grus", "copies": 2}
}

# 👥 Registered members
members = {"Alishba", "Ali", "Rabia", "Zara", "Ayan"}

# 🔧 Tool: Search book
@function_tool
def search_book(title: str) -> str:
    """Search for a book in the catalog by title."""
    info = book_db.get(title)
    if info:
        avail = "available" if info["copies"] > 0 else "not available"
        return f"Book '{title}' by {info['author']} (Copies: {info['copies']}) is {avail}."
    else:
        return f"Book '{title}' not found in our catalog."

# 🔧 Tool: Check availability & membership
@function_tool
def check_availability(member: str, title: str) -> str:
    """Check if member is valid and if the book is available."""
    if member not in members:
        return f"Member '{member}' is not registered. Please register at the library first."
    info = book_db.get(title)
    if not info:
        return f"Book '{title}' not found in our catalog."
    if info["copies"] > 0:
        return f"Book '{title}' is available for borrowing by '{member}'."
    else:
        return f"Book '{title}' is currently not available."

# 🔧 Tool: Library timings
@function_tool
def library_timings() -> str:
    """Get library working hours."""
    return "Library hours: Monday to Friday, 9 AM to 6 PM."

# 🛡️ Guardrail: Block unrelated queries
@input_guardrail
def library_guardrail(ctx: RunContextWrapper[UserContext], agent: Agent, input_data: str | list[TResponseInputItem]) -> GuardrailFunctionOutput:
    """Block queries that are not about library or books."""
    keywords = ["book", "library", "borrow", "catalog", "available", "title", "author", "member", "timing", "hours"]
    if not any(kw in input_data.lower() for kw in keywords):
        return GuardrailFunctionOutput(
            tripwire_triggered=True,
            output_info="Query is not related to the library."
        )
    return GuardrailFunctionOutput(
        tripwire_triggered=False,
        output_info="Query allowed."
    )

# 📜 Personalized instructions
def dynamic_instructions(ctx: RunContextWrapper[UserContext], agent: Agent) -> str:
    name = ctx.context.name
    return f"Hello {name}! I am your helpful library assistant. Ask me about our book catalog, availability, or library hours."

# 🤖 Create agent
agent = Agent[UserContext](
    name="LibraryAssistant",
    instructions=dynamic_instructions,
    model=model,
    tools=[search_book, check_availability, library_timings],
    input_guardrails=[library_guardrail],
    model_settings=ModelSettings(
        temperature=0.3,
        tool_choice="auto",
        max_tokens=800,
        parallel_tool_calls=False
    ),
)

# 🚀 Main execution
if __name__ == "__main__":
    test_cases = [
        (UserContext(name="Alishba"), "Search for 'Python Programming' and check if I can borrow it."),
        (UserContext(name="Ali"), "i need a stroy book jangal"),
        (UserContext(name="Rabia"), "What time is the library open?"),
        (UserContext(name="Zara"), "Is '1984' available to borrow?"),
        (UserContext(name="Mariam"), "I need book Data Science from Scratch."),
        (UserContext(name="Ayan"), "Who won the World Cup in 2022?"),
    ]

    for user, query in test_cases:
        print(f"\nUser: {user.name} | Query: {query}")
        try:
            result = Runner.run_sync(agent, input=query, context=user, run_config=config)
            print("Agent response:", result.final_output)
        except InputGuardrailTripwireTriggered:
            print("Agent response: ❌ Sorry, I can only answer library-related questions.")

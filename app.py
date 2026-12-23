"""
Exercise 3 - Flight Planner tool-calling agent.

Stack: LangChain + Google Gemini (langchain-google-genai) + LangSmith tracing + Gradio UI.

Tools:
  1. search_flights  - checks for flights on a date between two locations (dummy data)
  2. book_flight     - books one of the flights returned by search_flights (dummy booking)
  3. file_complaint  - saves a passenger complaint to a .txt file in ./complaints
"""

# ---------------------------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------------------------
import hashlib
import os
import random
import uuid
from datetime import date, datetime
from pathlib import Path

from dotenv import load_dotenv

# Load GOOGLE_API_KEY and LANGSMITH_* variables before anything LangChain runs.
load_dotenv()

import gradio as gr
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

# ---------------------------------------------------------------------------
# 2. Tools
# ---------------------------------------------------------------------------
AIRLINES = ["SkyWays", "AeroJet", "CloudLine", "BlueHorizon", "TransGlobal"]
COMPLAINTS_DIR = Path(__file__).parent / "complaints"

# In-memory "databases" for the dummy data.
FLIGHTS: dict[str, dict] = {}   # flight_id -> flight details (filled by search_flights)
BOOKINGS: dict[str, dict] = {}  # booking_ref -> booking details


def _generate_flights(origin: str, destination: str, travel_date: str) -> list[dict]:
    """Return deterministic fake flights for a route and date.

    The same query always returns the same flights, and some routes and dates have
    no flights at all, so the agent also has to handle the "no flights" case.
    """
    key = f"{origin.lower()}|{destination.lower()}|{travel_date}"
    rng = random.Random(int(hashlib.md5(key.encode()).hexdigest(), 16))

    count = rng.choice([0, 1, 2, 3, 3, 4])  # about 1 in 6 searches finds nothing
    flights = []
    for _ in range(count):
        airline = rng.choice(AIRLINES)
        dep_hour, dep_min = rng.randint(5, 22), rng.choice([0, 15, 30, 45])
        duration_min = rng.randint(60, 720)
        arr_total = dep_hour * 60 + dep_min + duration_min
        flight_id = f"{airline[:2].upper()}{rng.randint(100, 9999)}"
        flights.append(
            {
                "flight_id": flight_id,
                "airline": airline,
                "origin": origin.title(),
                "destination": destination.title(),
                "date": travel_date,
                "departure": f"{dep_hour:02d}:{dep_min:02d}",
                "arrival": f"{(arr_total // 60) % 24:02d}:{arr_total % 60:02d}"
                + (" (+1 day)" if arr_total >= 24 * 60 else ""),
                "duration": f"{duration_min // 60}h {duration_min % 60}m",
                "price_usd": rng.randint(80, 1400),
                "seats_left": rng.randint(1, 40),
            }
        )
    return sorted(flights, key=lambda f: f["departure"])


@tool
def search_flights(origin: str, destination: str, travel_date: str) -> dict:
    """Search for available flights between two locations on a given date.

    Args:
        origin: Departure city or airport, e.g. "Beirut" or "BEY".
        destination: Arrival city or airport, e.g. "Paris" or "CDG".
        travel_date: Date of travel in YYYY-MM-DD format.
    """
    try:
        parsed = datetime.strptime(travel_date, "%Y-%m-%d").date()
    except ValueError:
        return {"error": "travel_date must use the YYYY-MM-DD format."}
    if parsed < date.today():
        return {"error": f"{travel_date} is in the past. Choose today or a later date."}
    if origin.strip().lower() == destination.strip().lower():
        return {"error": "Origin and destination must be different."}

    flights = _generate_flights(origin.strip(), destination.strip(), travel_date)
    for f in flights:
        FLIGHTS[f["flight_id"]] = f
    if not flights:
        return {"flights_found": 0, "message": "No flights found for this route and date."}
    return {"flights_found": len(flights), "flights": flights}


@tool
def book_flight(flight_id: str, passenger_name: str, passenger_email: str, seats: int = 1) -> dict:
    """Book a flight for a passenger. Only use a flight_id returned by search_flights.

    Args:
        flight_id: The flight_id of the chosen flight, taken from search_flights results.
        passenger_name: Full name of the passenger.
        passenger_email: Email address for the booking confirmation.
        seats: Number of seats to book (default 1).
    """
    flight = FLIGHTS.get(flight_id.strip().upper())
    if flight is None:
        return {"error": f"Unknown flight_id '{flight_id}'. Search for flights first."}
    if seats < 1:
        return {"error": "seats must be at least 1."}
    if seats > flight["seats_left"]:
        return {"error": f"Only {flight['seats_left']} seat(s) left on {flight_id}."}

    flight["seats_left"] -= seats
    booking_ref = uuid.uuid4().hex[:6].upper()
    booking = {
        "booking_reference": booking_ref,
        "status": "CONFIRMED",
        "passenger_name": passenger_name,
        "passenger_email": passenger_email,
        "seats": seats,
        "total_price_usd": flight["price_usd"] * seats,
        "flight": dict(flight),
        "booked_at": datetime.now().isoformat(timespec="seconds"),
    }
    BOOKINGS[booking_ref] = booking
    return booking


@tool
def file_complaint(passenger_name: str, complaint: str, booking_reference: str = "") -> dict:
    """Record a passenger complaint and save it to a .txt file.

    Args:
        passenger_name: Name of the passenger raising the complaint.
        complaint: Full description of the complaint, in the passenger's words.
        booking_reference: Related booking reference, if the passenger has one.
    """
    COMPLAINTS_DIR.mkdir(exist_ok=True)
    complaint_id = f"CMP-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4].upper()}"
    path = COMPLAINTS_DIR / f"{complaint_id}.txt"
    path.write_text(
        "\n".join(
            [
                "PASSENGER COMPLAINT",
                "===================",
                f"Complaint ID      : {complaint_id}",
                f"Date filed        : {datetime.now():%Y-%m-%d %H:%M:%S}",
                f"Passenger name    : {passenger_name}",
                f"Booking reference : {booking_reference or 'N/A'}",
                "",
                "Complaint:",
                complaint,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {"complaint_id": complaint_id, "saved_to": str(path), "status": "RECEIVED"}


TOOLS = [search_flights, book_flight, file_complaint]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

# ---------------------------------------------------------------------------
# 3. LangSmith tracing (configured in .env, see .env.example)
# ---------------------------------------------------------------------------
# LangChain reads LANGSMITH_TRACING, LANGSMITH_API_KEY, LANGSMITH_PROJECT and
# LANGSMITH_ENDPOINT from the environment, so loading .env is enough.
if os.getenv("LANGSMITH_TRACING", "").lower() == "true" and os.getenv("LANGSMITH_API_KEY"):
    print(f"LangSmith tracing ON -> project '{os.getenv('LANGSMITH_PROJECT', 'default')}'")
else:
    print("LangSmith tracing OFF (set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env)")

# ---------------------------------------------------------------------------
# 4. Prompt template
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are SkyPlanner, a friendly flight-planning assistant for passengers.
Today's date is {today}.

You can:
1. Check for flights with `search_flights` when the passenger gives an origin, a destination and a date.
   - Convert relative dates ("next Friday", "tomorrow") to YYYY-MM-DD using today's date.
   - If a detail is missing, ask for it before searching.
   - Present results as a short list: flight id, airline, departure and arrival time, duration, price.
   - If no flights are found, say so and offer to try another date or route.
2. Book a flight with `book_flight`, but only after the passenger picks a flight from the search results
   and gives their full name and email. Confirm the details with them before booking.
   After booking, give them the booking reference.
3. Take complaints with `file_complaint`. Collect the passenger's name and a clear description of the
   problem (and booking reference, if any), then file it and give them the complaint ID.

Never invent flights, prices, booking references or complaint IDs: they come only from the tools.
Stay on topic (flights, bookings, complaints) and keep answers concise."""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),  # tool calls and tool results of this turn
    ]
)

# ---------------------------------------------------------------------------
# 5. Chat model (Gemini) with tools bound
# ---------------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
    temperature=0,
)
agent = prompt | llm.bind_tools(TOOLS)


def _text_of(message) -> str:
    """Extract plain text from a message whose content may be a string or a list of parts."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append(part.get("text", ""))
    return "".join(parts)


def run_agent(user_input: str, chat_history: list, max_steps: int = 8) -> str:
    """Tool-calling loop: call the model, run any tools it requests, repeat until it answers."""
    scratchpad = []
    for _ in range(max_steps):
        ai_msg: AIMessage = agent.invoke(
            {
                "today": date.today().isoformat(),
                "chat_history": chat_history,
                "input": user_input,
                "agent_scratchpad": scratchpad,
            }
        )
        scratchpad.append(ai_msg)
        if not ai_msg.tool_calls:
            return _text_of(ai_msg) or "Sorry, I couldn't produce an answer. Please try again."

        for call in ai_msg.tool_calls:
            selected = TOOLS_BY_NAME.get(call["name"])
            if selected is None:
                result = {"error": f"Unknown tool {call['name']}"}
            else:
                try:
                    result = selected.invoke(call["args"])
                except Exception as exc:  # report the error to the model instead of crashing
                    result = {"error": str(exc)}
            print(f"[tool] {call['name']}({call['args']}) -> {result}")
            scratchpad.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Sorry, that took too many steps. Could you rephrase your request?"


# ---------------------------------------------------------------------------
# 6. Gradio interface
# ---------------------------------------------------------------------------
def _history_to_messages(history: list) -> list:
    """Convert Gradio chat history (messages format) into LangChain messages."""
    messages = []
    for item in history:
        if isinstance(item, dict):
            role, content = item.get("role"), item.get("content")
        else:  # old tuple format: (user, assistant)
            user, bot = item
            messages += [HumanMessage(content=str(user)), AIMessage(content=str(bot or ""))]
            continue
        if isinstance(content, list):  # newer Gradio: list of content parts
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        if not isinstance(content, str) or not content:
            continue  # skip files and other non-text content
        messages.append(HumanMessage(content=content) if role == "user" else AIMessage(content=content))
    return messages


def chat(message: str, history: list) -> str:
    try:
        return run_agent(message, _history_to_messages(history))
    except Exception as exc:
        return f"An error occurred: {exc}"


demo = gr.ChatInterface(
    fn=chat,
    title="SkyPlanner - Flight Planning Assistant",
    description="Search flights, book a seat, or raise a complaint. "
    "Built with LangChain, Gemini and LangSmith tracing.",
    examples=[
        "Are there flights from Beirut to Paris on 2027-01-15?",
        "I want to fly from London to New York next Friday.",
        "I want to file a complaint: my luggage was lost on my last flight.",
    ],
)

if __name__ == "__main__":
    if not os.getenv("GOOGLE_API_KEY"):
        print("WARNING: GOOGLE_API_KEY is not set. Add it to your .env file.")
    demo.launch()

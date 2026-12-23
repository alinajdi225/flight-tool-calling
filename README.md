# SkyPlanner: Flight Planning Tool-Calling Agent

An AI agent that helps a passenger plan a trip. It is built with **LangChain** and a **Google Gemini** chat model, traced with **LangSmith**, and tested through a **Gradio** chat interface.

The agent can:

1. **Search for flights** on a given date between two locations.
2. **Book a flight** that the passenger picks from the search results.
3. **File a complaint**, saving it as a `.txt` file in the `complaints/` folder.

## How it works

The model decides which tool to call from the conversation. `app.py` runs the tool, sends the result back to the model, and repeats until the model gives a final answer.

| Tool | What it does |
|---|---|
| `search_flights(origin, destination, travel_date)` | Returns dummy flights for the route and date. The same search always gives the same results, and some searches find no flights. Past dates and dates not in `YYYY-MM-DD` format are rejected. |
| `book_flight(flight_id, passenger_name, passenger_email, seats)` | Books a flight returned by a search, checks that enough seats are left, and returns a booking reference. |
| `file_complaint(passenger_name, complaint, booking_reference)` | Writes the complaint to `complaints/CMP-<date>-<time>-<id>.txt` and returns the complaint ID. |

Flight data and bookings are dummy data kept in memory, so they reset when the app restarts.

`app.py` is organized in the order of the exercise steps:

1. Imports
2. Tools
3. LangSmith tracing, configured in `.env`
4. Prompt template: a `ChatPromptTemplate` with a system prompt, the chat history, the user's message and the tool calls made during the current turn
5. Chat model: `ChatGoogleGenerativeAI` with the tools bound, plus the tool-calling loop
6. Gradio interface

## Setup

You need Python 3.10 or later.

```bash
git clone https://github.com/alinajdi225/flight-tool-calling.git
cd flight-tool-calling

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

| Variable | Description |
|---|---|
| `GOOGLE_API_KEY` | Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) |
| `GEMINI_MODEL` | Gemini model to use. Defaults to `gemini-flash-latest`. |
| `LANGSMITH_TRACING` | Set to `true` to send traces to LangSmith |
| `LANGSMITH_ENDPOINT` | `https://api.smith.langchain.com`, or `https://eu.api.smith.langchain.com` for EU accounts |
| `LANGSMITH_API_KEY` | API key from [LangSmith](https://smith.langchain.com) under Settings → API Keys |
| `LANGSMITH_PROJECT` | Name of the LangSmith project the traces go to |

## Run

```bash
python app.py
```

Then open http://127.0.0.1:7860 in your browser.

## Example conversation

1. "Are there flights from Beirut to Paris on 2027-01-15?" The agent lists the available flights.
2. "Book TR4686 for John Smith, john@example.com." The agent confirms the details, books the flight and gives a booking reference.
3. "I want to file a complaint: my luggage was lost." The agent asks for any missing details, then saves the complaint to `complaints/`.

Each run appears as a trace in your LangSmith project, showing every model call and tool call.

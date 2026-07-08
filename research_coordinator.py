import os
import json
import asyncio
from dotenv import load_dotenv
from google.adk import Agent
from google.adk.runners import InMemoryRunner
from google.adk.tools import google_search
from google.genai import types

load_dotenv()

# --- Sub-agent 1: News Fetcher (REAL search, structured JSON output) ---
news_fetcher = Agent(
    name="news_fetcher",
    model="gemini-2.5-flash",
    instruction="""Search for real, recent news about the given company. For EVERY
    item found, respond with a JSON array where each object has exactly these fields:
    "headline", "summary", "source_name", "source_url". Only include items where you
    found a real source. Return ONLY the JSON array, no extra text, no markdown
    formatting, no code fences."""
    ,
    tools=[google_search]
)

# --- Sub-agent 2: Regulatory Risk Checker (REAL search, structured JSON, runs in PARALLEL) ---
regulatory_checker = Agent(
    name="regulatory_checker",
    model="gemini-2.5-flash",
    instruction="""Search specifically for any regulatory, legal, or antitrust news
    about the given company from the last 6 months. Respond with a JSON array where
    each object has exactly these fields: "headline", "summary", "source_name",
    "source_url". If you find nothing, return an empty JSON array []. Return ONLY
    the JSON array, no extra text, no markdown formatting, no code fences.""",
    tools=[google_search]
)

# --- Sub-agent 3: Sentiment Analyzer ---
sentiment_analyzer = Agent(
    name="sentiment_analyzer",
    model="gemini-2.5-flash",
    instruction="""You are a Sentiment Analyzer agent. Given structured news items and
    regulatory findings (as JSON), analyze the overall market sentiment (positive,
    negative, mixed) and identify the key factors driving that sentiment. Be specific
    about which finding drives which sentiment signal, and reference source_name for
    each claim. Do not write a polished report — just give clear analytical
    findings in plain text."""
)

# --- Sub-agent 4: Critic (conflict resolution checkpoint) ---
critic = Agent(
    name="critic",
    model="gemini-2.5-flash",
    instruction="""You are a Critic agent. Review the news findings, regulatory
    findings, and sentiment analysis together. Identify any contradictions or
    unaddressed risks that the final report must not ignore or silently smooth over.
    Be brief — 2-3 sentences max. If there is no real conflict, say so explicitly."""
)

# --- Sub-agent 5: Report Writer ---
report_writer = Agent(
    name="report_writer",
    model="gemini-2.5-flash",
    instruction="""You are a Report Writer agent. Given structured news items,
    regulatory findings, sentiment analysis, and critic notes, write a concise,
    professional investment summary (under 250 words) with a clear recommendation:
    Positive Outlook, Neutral/Watch, or Caution Advised.

    Include source_url values for the key claims you cite, using the exact URLs
    given to you — do not alter or retype them. If your final recommendation differs
    from the Sentiment Analyzer's stated overall sentiment, explicitly state why in
    one sentence — do not silently override the analysis. Address any conflict the
    Critic agent raised."""
)


async def run_single_agent(agent, message_text, session_label):
    """Reusable helper: run one agent with one message, return its text response."""
    runner = InMemoryRunner(agent=agent)
    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id=session_label
    )

    user_message = types.Content(role="user", parts=[types.Part(text=message_text)])

    full_response = ""
    async for event in runner.run_async(
        user_id=session_label, session_id=session.id, new_message=user_message
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    full_response += part.text

    return full_response


def parse_json_safely(raw_text, label):
    """Structured agents can occasionally wrap JSON in markdown fences or add stray
    text. Strip common wrappers, then parse. If parsing fails, fall back to treating
    the raw text as a single unstructured item rather than crashing the pipeline."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
        return data
    except json.JSONDecodeError:
        print(f"  ⚠️ Could not parse {label} as JSON — falling back to raw text")
        return [{"headline": "(unstructured)", "summary": raw_text,
                  "source_name": "unknown", "source_url": "unknown"}]


def format_items_for_prompt(items, label):
    """Turn structured items into a clean, readable block for the next agent's
    prompt, while keeping source_url values exact and unmodified."""
    lines = [f"{label}:"]
    if not items:
        lines.append("  (none found)")
    for item in items:
        lines.append(f"- {item.get('headline', 'N/A')}")
        lines.append(f"  Summary: {item.get('summary', 'N/A')}")
        lines.append(f"  Source: {item.get('source_name', 'unknown')} — {item.get('source_url', 'unknown')}")
    return "\n".join(lines)


async def run_coordinator(company_name):
    print(f"{'='*60}")
    print(f"FINANCIAL NEWS RESEARCH COORDINATOR: {company_name}")
    print(f"{'='*60}\n")

    # --- Step 1: News Fetcher + Regulatory Checker run AT THE SAME TIME ---
    print("📰 News Fetcher + 🚨 Regulatory Checker working in parallel...")
    news_raw, regulatory_raw = await asyncio.gather(
        run_single_agent(news_fetcher, f"Find recent news about {company_name}", "news_session"),
        run_single_agent(regulatory_checker, f"Check regulatory news about {company_name}", "reg_session")
    )

    # --- Parse both into structured data (the actual fix: JSON, not raw text) ---
    news_items = parse_json_safely(news_raw, "news_fetcher")
    regulatory_items = parse_json_safely(regulatory_raw, "regulatory_checker")

    news_formatted = format_items_for_prompt(news_items, "NEWS")
    regulatory_formatted = format_items_for_prompt(regulatory_items, "REGULATORY FINDINGS")

    print("\n--- NEWS FETCHED (structured) ---")
    print(news_formatted)
    print("\n--- REGULATORY CHECK (structured) ---")
    print(regulatory_formatted)
    print()

    combined_input = f"{news_formatted}\n\n{regulatory_formatted}"

    # --- Step 2: Sentiment Analyzer reads both parallel outputs ---
    print("🧠 Sentiment Analyzer agent working...")
    sentiment = await run_single_agent(
        sentiment_analyzer, f"Analyze sentiment in this:\n\n{combined_input}", "sentiment_session"
    )
    print("--- SENTIMENT ANALYSIS ---")
    print(sentiment)
    print()

    # --- Step 3: Critic checks for unresolved conflicts before writing ---
    print("🔎 Critic agent working...")
    critic_notes = await run_single_agent(
        critic,
        f"Review this for contradictions or ignored risks:\n\n{combined_input}\n\nSENTIMENT:\n{sentiment}",
        "critic_session"
    )
    print("--- CRITIC NOTES ---")
    print(critic_notes)
    print()

    # --- Step 4: Report Writer, informed by everything above ---
    print("✍️  Report Writer agent working...")
    report = await run_single_agent(
        report_writer,
        f"""Write an investment summary. Use the exact source_url values given below,
do not retype or alter them.

CONTEXT:
{combined_input}

SENTIMENT:
{sentiment}

CRITIC NOTES:
{critic_notes}""",
        "report_session"
    )
    print(f"{'='*60}")
    print("FINAL INVESTMENT SUMMARY")
    print(f"{'='*60}")
    print(report)


if __name__ == "__main__":
    asyncio.run(run_coordinator("NVIDIA"))
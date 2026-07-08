import os
import asyncio
from dotenv import load_dotenv
from google.adk import Agent
from google.adk.runners import InMemoryRunner
from google.genai import types

load_dotenv()

root_agent = Agent(
    name="greeting_agent",
    model="gemini-2.5-flash",
    instruction="You are a helpful assistant. Greet the user warmly and briefly."
)

print("Agent created successfully:", root_agent.name)


async def main():
    runner = InMemoryRunner(agent=root_agent)

    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id="test_user"
    )

    user_message = types.Content(
        role="user", parts=[types.Part(text="Hi, I'm just testing you out.")]
    )

    async for event in runner.run_async(
        user_id="test_user", session_id=session.id, new_message=user_message
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    print(f"\nAgent response: {part.text}")


asyncio.run(main())
import os
import gradio as gr
from dotenv import load_dotenv

# OpenAI Agents SDK Package (library/module).
from agents import Agent, Runner

# Load env
load_dotenv(override=True)

# ------------------------------
# Create Joke Agent
# ------------------------------
joke_agent = Agent(
    name="Joke Teller",
    instructions="""
    You are a great comedian.
    Tell one short clean joke about on specified topic.
    Keep it under 2 lines.
    Be friendly and humorous.
    """,
    model="gpt-4o-mini"
)

# ------------------------------
# Agent Call
# ------------------------------
async def generate_joke(topic):

    if not topic or topic.strip() == "":
        return "Please enter a topic 🙂"

    result = await Runner.run(
        joke_agent,
        f"Tell a joke about {topic}"
    )

    return result.final_output
    

# ------------------------------
# Gradio UI
# ------------------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🎭 Comedian - OpenAI Agents SDK")
    topic = gr.Textbox(label="Topic", placeholder="Enter the topic...")
    btn = gr.Button("Tell Me Joke!")
    output = gr.Markdown()
    btn.click(fn=generate_joke, inputs=topic, outputs=output)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0",server_port=7860)

    
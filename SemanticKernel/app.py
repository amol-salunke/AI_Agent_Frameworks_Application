import os
import gradio as gr
from dotenv import load_dotenv

import semantic_kernel as sk
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion
from semantic_kernel.contents.chat_history import ChatHistory

# ------------------------------
# Load env
# ------------------------------
load_dotenv(override=True)

# ------------------------------
# Kernel Setup
# ------------------------------
kernel = sk.Kernel()

# Add OpenAI Chat Service
kernel.add_service(
    OpenAIChatCompletion(
        service_id="default",
        ai_model_id="gpt-4o-mini",
        api_key=os.getenv("XXXX")
    )
)

# ------------------------------
# Semantic Function (Prompt)
# ------------------------------
prompt = """
You are a great comedian.
Tell one short clean joke about {{$topic}}.
Keep it under 2 lines.
Be friendly and humorous.
"""

joke_function = kernel.create_function_from_prompt(
    plugin_name="comedy",
    function_name="tell_joke",
    prompt=prompt
)

# ------------------------------
# Joke Generator
# ------------------------------
async def generate_joke(topic):
    if not topic or topic.strip() == "":
        return "Please enter a topic 🙂"
    result = await kernel.invoke(joke_function, topic=topic)
    return str(result)


# ------------------------------
# Gradio UI
# ------------------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🎭 Comedian - Semantic Kernel")
    topic = gr.Textbox(label="Topic", placeholder="Enter the topic...")
    btn = gr.Button("Tell Me Joke!")
    output = gr.Markdown()
    btn.click(fn=generate_joke, inputs=topic, outputs=output)

# ------------------------------
# Run
# ------------------------------
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

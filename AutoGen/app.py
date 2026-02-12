import os
import gradio as gr
from dotenv import load_dotenv

# AutoGen
import autogen

# Load .env
load_dotenv(override=True)

# -----------------------------
# LLM Config (AutoGen style)
# -----------------------------
config_list = [
    {
        "model": "gpt-4o-mini",
        "api_key": os.getenv("XXXXX"),
    }
]

llm_config = {
    "config_list": config_list,
    "temperature": 0.7,
}

# -----------------------------
# Create Agent
# -----------------------------
assistant = autogen.AssistantAgent(
    name="comedian",
    llm_config=llm_config,
    system_message=(
        "You are a great comedian. "
    ),
)

# -----------------------------
# Function for UI
# -----------------------------
def generate_joke(topic):
    if not topic:
        return "Please enter a topic 🙂"

    prompt = f"""
    Tell a short clean joke about:
    Topic: {topic}
    Keep it under 2 lines.
    """
    
    response = assistant.generate_reply(
        messages=[{"role": "user", "content": prompt}]
    )

    print(response)

    # Fetch last assistant reply
    return response


# -----------------------------
# Gradio UI
# -----------------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🎭 Comedian - AutoGen")
    topic = gr.Textbox(label="Topic", placeholder="Enter the topic...")
    btn = gr.Button("Tell Me Joke!")
    output = gr.Markdown()
    btn.click(fn=generate_joke, inputs=topic, outputs=output)


# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

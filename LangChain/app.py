import gradio as gr
from dotenv import load_dotenv

# LangChain (library/module).
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser

# Load .env
load_dotenv(override=True)

# -----------------------------
# LLM
# -----------------------------
# NOTE: Temperature parameter controls how random (creative) the model’s responses are.
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7
)

# -----------------------------
# Prompt Template
# -----------------------------
prompt = ChatPromptTemplate.from_template(
    """
    You are a great comedian.
    Tell a short clean joke about:

    Topic: {topic}

    Keep it under 2 lines.
    """
)

# -----------------------------
# Chain (LangChain pipeline)
# -----------------------------
# NOTE: StrOutputParser is a LangChain utility that converts the model’s 
# response into a plain Python string.
chain = prompt | llm | StrOutputParser()

# -----------------------------
# Function for UI
# -----------------------------
def generate_joke(topic):
    if not topic:
        return "Please enter a topic 🙂"
    return chain.invoke({"topic": topic})

# -----------------------------
# Gradio UI
# -----------------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🎭 Comedian - LangChain")
    topic = gr.Textbox(label="Topic", placeholder="Enter the topic...")
    btn = gr.Button("Tell Me Joke!")
    output = gr.Markdown()
    btn.click(fn=generate_joke, inputs=topic, outputs=output)

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0",server_port=7860)


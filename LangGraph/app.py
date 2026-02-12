import gradio as gr
from dotenv import load_dotenv
from typing import TypedDict

# LangGraph (library/module).
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

# Load env
load_dotenv(override=True)

# -----------------------------
# 1. Define the State class
# -----------------------------
class JokeState(TypedDict):
    topic: str
    joke: str

# -----------------------------
# 2. Initialize the Graph (Build graph)
# -----------------------------
graph = StateGraph(JokeState)

# -----------------------------
# 3. Create a Node : call LLM to get a joke
# -----------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

def joke_node(state: JokeState) -> dict:
    prompt = f"You are a comedian. Tell a short clean joke about: {state['topic']}"
    resp = llm.invoke(prompt)
    return {"joke": resp.content}

# Add node to graph
graph.add_node("joke_node", joke_node)

# 4. Create Edges
# Connect start → joke_node → end
graph.add_edge(START, "joke_node")
graph.add_edge("joke_node", END)

# 5. Compile the Graph
joke_graph = graph.compile()

# -----------------------------
# Function for UI
# -----------------------------
def run_graph(topic):
    if not topic:
        return "Please enter a topic 🙂"
    # Run graph
    output = joke_graph.invoke({"topic": topic, "joke": ""})
    return str(output["joke"])

# -----------------------------
# Gradio UI
# -----------------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🎭 Comedian - LangGraph")
    topic = gr.Textbox(label="Topic", placeholder="Enter the topic...")
    btn = gr.Button("Tell Me Joke!")
    output = gr.Markdown()
    btn.click(fn=run_graph, inputs=topic, outputs=output)

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0",server_port=7860)


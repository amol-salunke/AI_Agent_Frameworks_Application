import gradio as gr
from dotenv import load_dotenv

# CrewAI (library/module).
from crewai import Agent, Task, Crew, Process

# Load env vars
load_dotenv(override=True)

# -----------------------------
# Define CrewAI Agent
# -----------------------------
joke_agent = Agent(
    role="Comedian",
    goal="Tell funny jokes on specified topic",
    backstory="You are a stand-up comedian who makes short clean jokes."
)

# -----------------------------
# Crew execution function
# -----------------------------
def generate_joke(topic):

    if not topic.strip():
        return "Please enter a topic 🙂"

    # Create task dynamically
    task = Task(
        description=f"Tell one short clean joke about {topic}",
        expected_output="A short joke under 3 lines",
        agent=joke_agent
    )

    # Create crew
    crew = Crew(
        agents=[joke_agent],
        tasks=[task],
        process=Process.sequential
    )

    result = crew.kickoff()

    return str(result)


# -----------------------------
# Gradio UI
# -----------------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🎭 Comedian - CrewAI")
    topic = gr.Textbox(label="Topic", placeholder="Enter the topic...")
    btn = gr.Button("Tell Me Joke!")
    output = gr.Markdown()
    btn.click(fn=generate_joke, inputs=topic, outputs=output)


# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0",server_port=7860)


import gradio as gr

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Local LLM
llm = Ollama(model="llama3")

# Local embeddings (FREE)
embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------------------------------
# Load Resume PDF
# -------------------------------------------------
documents = SimpleDirectoryReader("./resume").load_data()

# Build index
index = VectorStoreIndex.from_documents(
    documents,
    embed_model=embed_model
)

# Query engine
query_engine = index.as_query_engine(llm=llm)

# -------------------------------------------------
# Chat Function
# -------------------------------------------------
def chat_with_resume(message, history):
    if not message:
        return history

    response = query_engine.query(message)
    history.append((message, str(response)))
    return history


# -------------------------------------------------
# Gradio Chat UI
# -------------------------------------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🤖 My (Amol Salunke) virtual resume powered by LlamaIndex")
    chatbot = gr.Chatbot()
    question = gr.Textbox(label="Specify Your Query", placeholder="Ask about my experience, skills...")
    question.submit(chat_with_resume, inputs=[question, chatbot], outputs=chatbot)

# -------------------------------------------------
# Run
# -------------------------------------------------
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

import gradio as gr
from analyst import create_workflow

def research_news(query):
    app = create_workflow()
    result = app.invoke({"query": query})
    return result["summary"]

interface = gr.Interface(
    fn=research_news,
    inputs="text",
    outputs="text",
    title="News Research Agent",
    description="Enter a query to research the latest news"
)

interface.launch()
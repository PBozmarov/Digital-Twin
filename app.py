from openai import OpenAI
from context import TWIN_SYSTEM_PROMPT
from tools import tools, handle_tool_calls
from styles import AVATAR_PATH, CSS, JS, EXAMPLES
from dotenv import load_dotenv
import gradio as gr

load_dotenv(override=True)

MODEL_NAME = "gpt-5.4-mini"

openai = OpenAI()

system = [{"role": "system", "content": TWIN_SYSTEM_PROMPT}]


def create_response(messages):
    return openai.responses.create(
        model=MODEL_NAME,
        input=messages,
        tools=tools,
        store=False,
        include=["reasoning.encrypted_content"],
    )


def to_input(history):
    """Convert Gradio's chat history to Responses API messages."""
    messages = []
    for item in history:
        content = item["content"]
        if not isinstance(content, str):
            content = "\n".join(part["text"] for part in content if part.get("type") == "text")
        message = {"role": item["role"], "content": content}
        if item["role"] == "assistant":
            message["phase"] = "final_answer"
        messages.append(message)
    return messages


def final_text(response):
    """Return the final answer without the model's commentary, which often repeats it."""
    text = "".join(
        part.text
        for item in response.output
        if item.type == "message" and item.phase != "commentary"
        for part in item.content
        if part.type == "output_text"
    )
    return text or response.output_text


def chat(message, history):
    messages = system + to_input(history) + [{"role": "user", "content": message}]
    response = create_response(messages)
    while tool_calls := [item for item in response.output if item.type == "function_call"]:
        messages.extend(response.output)
        messages.extend(handle_tool_calls(tool_calls))
        response = create_response(messages)
    return final_text(response)


if __name__ == "__main__":
    gr.ChatInterface(
        chat,
        examples=EXAMPLES,
        cache_examples=False,
        title="Digital Twin",
        description="Talk to my AI twin about my career",
        chatbot=gr.Chatbot(show_label=False, avatar_images=(None, AVATAR_PATH)),
    ).launch(css=CSS, js=JS, theme=gr.themes.Base())

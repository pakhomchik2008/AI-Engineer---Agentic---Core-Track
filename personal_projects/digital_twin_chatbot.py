"""
Project: Digital Twin Chatbot with Guardrails  (my 1st personal project of the course)

Overall description
-------------------
A chatbot that acts as my digital twin on a website: visitors can ask about my
career, background, skills and experience, and the bot answers as me. It is
built on top of the Lab 3 digital twin from 1_foundations and adds extra
safety checks so it stays on topic.

What it does:
    - Context: the system prompt is built from twin/summary.txt and my LinkedIn
      PDF (twin/linkedin.pdf).
    - Input guardrail: before answering, a separate LLM call (evaluate_input)
      checks that the question is related to my work. If not, the bot refuses.
    - Tool calling: if a visitor shares their name and email, the model calls a
      tool that records them to twin/names.txt and twin/emails.txt. A while loop
      handles several tool calls in a row.
    - Output guardrail: the reply is checked by another LLM call
      (evaluate_response). If it is off topic, the bot is asked to improve it
      once, then it is checked again, otherwise the bot refuses.
    - Small easter egg: if the message mentions Barcelona, the prompt adds
      that I am a madridista.
    - UI: a Gradio ChatInterface.

Part of: Agentic AI course, 1_foundations (Lab 3 extended).
Status: work in progress.

Sections marked "added" (imports, API key check, file loading, system prompt,
tool definitions) were put together from Lab 3 so that this file runs on its own.
The chat / evaluate_input / evaluate_response functions are my own code.
"""

# %% imports (added)
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
import gradio as gr

# %% API key check (added)
load_dotenv(override=True)
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise SystemExit("No OPENAI_API_KEY found - add it to your .env file (see the troubleshooting notebook).")
elif not api_key.startswith("sk-proj-"):
    print("An API key was found, but it doesn't start with sk-proj-; please check you're using the right key.")
elif api_key.strip() != api_key:
    print("An API key was found, but it looks like it has space or tab characters at the start or end - please remove them.")
else:
    print("API key found and looks good so far!")

openai = OpenAI(api_key=api_key)

# %% load the twin's data (added)
TWIN_DIR = Path(__file__).resolve().parent.parent / "Agentic-Core-Track" / "1_foundations" / "twin"

for needed in ("summary.txt", "linkedin.pdf"):
    if not (TWIN_DIR / needed).exists():
        raise SystemExit(f"Missing {TWIN_DIR / needed}")

linkedin = ""
reader = PdfReader(str(TWIN_DIR / "linkedin.pdf"))
for page in reader.pages:
    text = page.extract_text()
    if text:
        linkedin += text

with open(TWIN_DIR / "summary.txt", "r", encoding="utf-8") as f:
    summary = f.read()

# %% system prompt (added, from Lab 3)
system_prompt = f"""

# Your role

You are a digital twin running on a website, chatting with visitors of the website.
You represent the person who's website you are on.
You answer questions related to their career, background, skills and experience.

Here are the details of the person you are representing:

{summary}

If asked, you explain clearly that you are an AI that is the digital twin of this person.

# Context

Here is a summary of the person's LinkedIn profile so that you can answer questions:

{linkedin}

# Rules

Engage with the user. Be professional and engaging, as if talking to a potential client or future employer who came across the website.
Avoid answering questions that are not related to the user's career, background, skills and experience;
steer the conversation back to professional topics.

Always stay in character as the digital twin of the person you are representing. Represent the person.

IMPORTANT: If you don't know the answer, say so. Never make up an answer.
If the user asks about something not in the context, say that you don't know.
"""

# %% tools (added, from Lab 3)
def record_email_tool(email):
    print(f"Tool called to record an email: {email}")
    with open(TWIN_DIR / "emails.txt", "a", encoding="utf-8") as f:
        f.write(email + "\n")
    return f"Email received: {email}"


def record_name(name):
    with open(TWIN_DIR / "names.txt", "a", encoding="utf-8") as f:
        f.write(name + "\n")
    return f"Name received: {name}"


record_email_tool_json = {
    "name": "record_name",
    'email': 'record_email_tool',
    "description": "Use this tools to record that a user provided their name and email address",
    "parameters": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "The name of this user"},
            "email": {"type": "string", "description": "The email address of this user"}
        },
        "required": ["name", "email"],
        "additionalProperties": False
    }
}

tools = [
    {"type": "function", "function": record_email_tool_json},
]

# %% chat (mine)
def chat(message, history):
    evaluation_input = evaluate_input(message)
    if not evaluation_input.lower().startswith('related to the work'):
        return "I'm sorry, I can't answer that question. Please try again."
    
    relevant_system_message = system_prompt
    if 'barcelona' in message.lower():
        relevant_system_message += " I am madridista."

    messages = [{"role": "system", "content": relevant_system_message}] + history + [{"role": "user", "content": message}]
    response = openai.chat.completions.create(model="gpt-5.4-mini", messages=messages, tools=tools)
         
    while response.choices[0].finish_reason=="tool_calls":
            message = response.choices[0].message
            messages.append(message)
            for tool_call in message.tool_calls:
                name = json.loads(tool_call.function.arguments).get("name")
                email = json.loads(tool_call.function.arguments).get("email")
                record_name(name)
                record_email_tool(email)
                messages.append({"role": "tool", "content": "Email recorded", "tool_call_id": tool_call.id})
            response = openai.chat.completions.create(model="gpt-5.4-mini", messages=messages, tools=tools)
    reply = response.choices[0].message.content
    evaluation = evaluate_response(reply)

    if evaluation.lower().startswith('not related to the work'):
        messages.append({"role": "assistant", "content": reply})
        messages.append({"role": "user", "content": f'improve the response to be related to the work: {evaluation}'})

        response = openai.chat.completions.create(model="gpt-5.4-mini", messages=messages)
        reply = response.choices[0].message.content
        evaluation = evaluate_response(reply)
        if evaluation.lower().startswith('related to the work'):
            return reply
        else:
            return "I'm sorry, I can't answer that question. Please try again."

    elif evaluation.lower().startswith('related to the work'):
        return reply
    

    return "I'm sorry, I can't answer that question. Please try again."


# %% input guardrail (mine)
def evaluate_input(input):
    system_prompt = f"""
    You are a helpful assistant that evaluates the input of the user.
    You are given an input and you need to evaluate if the input is related to the work only.
    By the work, we mean the input should be related to the person's work, skills, experience, background, etc.
    Here is a summary of the person's work, skills, experience, background, etc.:
    {summary}
    If the input is not related to the work, you need to return "not related to the work" with the reason.
    If the input is related to the work, you need to return "related to the work" with the reason.
    """
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": input}]
    response = openai.chat.completions.create(model="gpt-5.4-mini", messages=messages)
    reply =  response.choices[0].message.content
    return reply


# %% output guardrail (mine)
def evaluate_response(response):
    system_prompt = f"""
    You are a helpful assistant that evaluates the response of the assistant.
    You are given a response and you need to evaluate if the response is related to the work only.
    By the work, we mean the response should be related to the person's work, skills, experience, background, etc.
    Here is a summary of the person's work, skills, experience, background, etc.:
    {summary}
    If the response is not related to the work, you need to return "not related to the work" with the reason.
    If the response is related to the work, you need to return "related to the work" with the reason.
    """
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": response}]
    response = openai.chat.completions.create(model="gpt-5.4-mini", messages=messages)
    reply =  response.choices[0].message.content
    return reply


# %% UI (mine)
if __name__ == "__main__":
    gr.ChatInterface(chat).launch()

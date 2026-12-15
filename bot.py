import os
import json
import subprocess
from duckduckgo_search import DDGS
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)
MODEL_NAME = "deepseek/deepseek-v4.1-flash-1214:free"

tools = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Linux terminal command chalayein (software install karna, scripts run karna, files manage karna).",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Repository mein koi bhi file banayein ya update karein (scripts, setup.sh, schedules, memory).",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["filename", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Repository ki kisi bhi file ko padhein.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Internet par taza news, data, ya maloomat search karein.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    }
]

def execute_tool(name, args):
    print(f"[Tool Call] {name} -> {args}")
    try:
        if name == "run_bash":
            res = subprocess.run(args["command"], shell=True, capture_output=True, text=True, timeout=300)
            return f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        elif name == "write_file":
            os.makedirs(os.path.dirname(args["filename"]) or ".", exist_ok=True)
            with open(args["filename"], "w", encoding="utf-8") as f:
                f.write(args["content"])
            return f"File '{args['filename']}' save ho gayi."
        elif name == "read_file":
            if not os.path.exists(args["filename"]):
                return "Error: File nahi mili."
            with open(args["filename"], "r", encoding="utf-8") as f:
                return f.read()
        elif name == "web_search":
            results = DDGS().text(args["query"], max_results=5)
            return "\n".join([f"- {r['title']}: {r['body']}" for r in results])
    except Exception as e:
        return f"Tool Error: {str(e)}"

def run_autonomous_agent():
    if not os.path.exists("command.txt"):
        print("Koi command.txt nahi mili.")
        return

    with open("command.txt", "r", encoding="utf-8") as f:
        user_command = f.read().strip()

    if not user_command:
        print("command.txt khali hai.")
        return

    system_prompt = """
    Tum aik 100% autonomous AI agent ho jo aik Ubuntu Linux cloud server par chal rahe ho.
    Tumhare dimag mein pehle se koi fixed kaam nahi hai—tumhe user ka hukum (Roman Urdu ya English mein) samajh kar apne tools (run_bash, write_file, read_file, web_search) ke zariye khud har step plan aur execute karna hai.
    - Agar user kahe koi software install karo (maslan ffmpeg), to abhi run_bash se install karo AUR 'setup.sh' file mein bhi likh do taake agle runs mein khud install hota rahe.
    - Agar user kahe roz kisi khas waqt (maslan 6:00 PM PKT = 13:00 UTC) par koi kaam karna hai, to '.github/workflows/auto_yt.yml' ka cron schedule update karo aur 'recurring_task.txt' mein apna kaam save karo.
    - Kaam mukammal karke user ko Roman Urdu mein apni final report do.
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"User ka hukum:\n{user_command}"}
    ]

    for step in range(20):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools
        )
        msg = response.choices[0].message
        messages.append(msg)

        if msg.tool_calls:
            for tool_call in msg.tool_calls:
                fn_name = tool_call.function.name
                fn_args = json.loads(tool_call.function.arguments)
                result = execute_tool(fn_name, fn_args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result)[:4000]
                })
        else:
            print("\n=== AGENT REPORT ===\n")
            print(msg.content)
            with open("report.txt", "w", encoding="utf-8") as f:
                f.write(msg.content or "Done.")
            break

if __name__ == "__main__":
    run_autonomous_agent()

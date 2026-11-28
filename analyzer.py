"""
Chat Completion API caller with automated token & cost analysis.
"""
import csv
import os
import sys
from datetime import datetime

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PRICING = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}

LOG_FILE = "usage_log.csv"
client = OpenAI()  


def count_tokens(messages, model):
    """Estimate prompt tokens before sending the request (approximate)."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("o200k_base")
    total = 0
    for m in messages:
        total += 4 + len(enc.encode(m["content"]))  
    return total + 2


def calc_cost(model, prompt_tokens, completion_tokens):
    """Return (input_cost, output_cost, total_cost) in USD."""
    if model not in PRICING:
        raise ValueError(f"Model '{model}' is not defined in PRICING")
    in_price, out_price = PRICING[model]
    input_cost = prompt_tokens / 1_000_000 * in_price
    output_cost = completion_tokens / 1_000_000 * out_price
    return input_cost, output_cost, input_cost + output_cost


def log_usage(row):
    """Append one usage record to the CSV log file."""
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "model", "prompt_tokens",
                             "completion_tokens", "total_tokens", "cost_usd"])
        writer.writerow(row)


def chat(prompt, model="gpt-4o-mini", system="You are a helpful assistant."):
    """Send a prompt to the API and print a token & cost report."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    estimated = count_tokens(messages, model)
    print(f"[Pre-request estimate] ~{estimated} prompt tokens")

    response = client.chat.completions.create(model=model, messages=messages)

    usage = response.usage  # Actual numbers reported by the API
    in_cost, out_cost, total_cost = calc_cost(
        model, usage.prompt_tokens, usage.completion_tokens
    )

    print("\n--- Response ---")
    print(response.choices[0].message.content)
    print("\n--- Token & Cost Analysis ---")
    print(f"Prompt tokens     : {usage.prompt_tokens}  (${in_cost:.6f})")
    print(f"Completion tokens : {usage.completion_tokens}  (${out_cost:.6f})")
    print(f"Total tokens      : {usage.total_tokens}")
    print(f"Total cost        : ${total_cost:.6f}")

    log_usage([datetime.now().isoformat(timespec="seconds"), model,
               usage.prompt_tokens, usage.completion_tokens,
               usage.total_tokens, f"{total_cost:.6f}"])
    return response


def summary():
    """Print aggregate stats from the log file."""
    if not os.path.exists(LOG_FILE):
        print("No usage data yet.")
        return
    calls = tokens = 0
    cost = 0.0
    with open(LOG_FILE, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            calls += 1
            tokens += int(row["total_tokens"])
            cost += float(row["cost_usd"])
    print(f"Requests: {calls} | Total tokens: {tokens} | Total cost: ${cost:.6f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--summary":
        summary()
    else:
        user_prompt = " ".join(sys.argv[1:]) or "Explain what an API is in two sentences."
        chat(user_prompt)
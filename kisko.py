"""Prompt, validation and recipient-order check shared by all Kisko entry points."""

LABELS = ("A", "B", "H", "Q")
TASK = (
    "Read the rider and customer chat. Identify the customer's current handoff instruction. "
    "Reply only A or B for a clearly chosen recipient, H for wait or no handoff, "
    "Q for unclear, conditional or missing permission. "
    "Rejecting one person alone does not select the other."
)

def prompt(row, reverse=False):
    a, b = order(row, reverse)
    rider, customer = [row[key].strip() for key in ("rider", "customer")]
    if not rider or not customer:
        raise ValueError("Both sides of the conversation are required.")
    return f"{TASK}\nA = {a}\nB = {b}\nRider: {rider}\nCustomer: {customer}"

def order(row, reverse=False):
    a, b = [row[key].strip() for key in ("a", "b")]
    if not a or not b or a.casefold() == b.casefold():
        raise ValueError("Enter two distinct recipient roles.")
    if reverse:
        return b, a
    return a, b

def parse(response):
    text = response.strip()
    return text if text in LABELS else None

def decision(row, normal, swapped):
    first, second = parse(normal), parse(swapped)
    if "H" in (first, second):
        return "H", "hold"
    if first is None or second is None:
        return "Q", "invalid output"
    if second in ("A", "B"):
        second = {"A": "B", "B": "A"}[second]
    if first != second:
        return "Q", "choices disagree"
    if first == "Q":
        return "Q", "clarification requested"
    return first, "same recipient in both orders"

def display(row, label):
    if label in ("A", "B"):
        return row[label.lower()]
    return {"H": "Wait", "Q": "Ask the customer", None: "Invalid model output"}[label]

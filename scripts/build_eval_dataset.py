"""Build the frozen, self-contained evaluation dataset.

The prompts are synthetic but realistic task-style requests. Procedural generation
keeps ground truth exact and lets us use fresh values in the held-out test split.
Run:  python scripts/build_eval_dataset.py
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "datasets"
FENCE = chr(96) * 3
ALLOWED_LABELS = ["billing", "technical", "account", "shipping"]
NAMES = [
    "Maya Chen", "Liam Patel", "Sofia Alvarez", "Noah Williams", "Aisha Khan", "Mateo Silva",
    "Hana Sato", "Oliver Brown", "Zara Ahmed", "Ethan Kim", "Nora Hassan", "Lucas Weber",
    "Priya Nair", "Diego Torres", "Mei Lin", "Samuel Okafor", "Elena Rossi", "Jonas Berg",
    "Amara Osei", "Ravi Desai", "Chloe Martin", "Tariq Haddad", "Ines Duarte", "Kenji Mori",
    "Leila Farouk", "Tom Becker", "Nia Thompson", "Arjun Mehta", "Sara Lindqvist", "Hugo Laurent",
    "Yuki Tanaka", "Mina Park", "Omar Saleh", "Rosa Garcia", "Theo Nguyen", "Ivy Mensah",
]


def add(items, split, category, code, prompt, grader, expected, *, difficulty, template, max_tokens=32, allowed=None):
    ordinal = sum(1 for item in items if item["category"] == category) + 1
    record = {
        "id": f"{code}-{split}-{ordinal:03d}",
        "split": split,
        "category": category,
        "difficulty": difficulty,
        "template": template,
        "grader": grader,
        "expected": expected,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    if allowed is not None:
        record["allowed"] = allowed
    items.append(record)


def id_number(rng, split, low=1000, high=8999):
    return rng.randint(low, low + (high - low) // 2 - 1) if split == "dev" else rng.randint(low + (high - low) // 2, high)


# ---------------------------------------------------------------------------- extraction
def build_extraction(rng, split):
    items = []
    for i in range(4):
        oid = f"ORD-{id_number(rng, split)}"
        paid = round(rng.uniform(35, 140), 2)
        refund = round(rng.uniform(8, paid * 0.65), 2)
        prompt = (
            f"Customer note: \"My order {oid} arrived damaged. I paid ${paid:.2f} and would like a refund of ${refund:.2f}.\" "
            "Extract the order ID and refund amount as JSON with exactly these keys: order_id (string), "
            "refund_amount (number). Return only the JSON object."
        )
        add(items, split, "extraction", "ext", prompt, "json_fields", {"order_id": oid, "refund_amount": refund},
            difficulty="easy", template="order_refund", max_tokens=128)
    vendors = ["Brightline Supplies", "Cedar Office Co.", "Northstar Equipment", "Harbor Paper Works"]
    products = ["desks", "chairs", "lamps", "cabinets"]
    for i in range(4):
        inv = f"INV-{id_number(rng, split)}"
        vendor = vendors[i]
        product = products[(i + rng.randint(0, 3)) % 4]
        qty = rng.randint(2, 9)
        unit = rng.randint(15, 80)
        total = qty * unit
        prompt = (
            f"Invoice {inv} from {vendor}: {qty} {product} at ${unit} each, for a total of ${total}. "
            "Extract invoice_id, vendor, and total as JSON with exactly these keys. Return only the JSON object."
        )
        add(items, split, "extraction", "ext", prompt, "json_fields", {"invoice_id": inv, "vendor": vendor, "total": total},
            difficulty="easy", template="invoice", max_tokens=128)
    destinations = ["Osaka", "Lisbon", "Nairobi", "Reykjavik", "Seoul", "Cairo", "Perth", "Bogota"]
    for i in range(4):
        name = NAMES[(i * 5 + (0 if split == "dev" else 2)) % len(NAMES)]
        dest = destinations[i + (0 if split == "dev" else 4)]
        departure = date(2026, 4, 2) + timedelta(days=rng.randint(0, 60))
        seat = f"{rng.randint(1, 30)}{rng.choice('ABCDEF')}"
        prompt = (
            f"Flight booking confirmation: passenger {name}; destination {dest}; departure {departure.isoformat()}; seat {seat}. "
            "Extract passenger, destination, and departure_date as JSON with exactly these keys. Return only the JSON object."
        )
        add(items, split, "extraction", "ext", prompt, "json_fields",
            {"passenger": name, "destination": dest, "departure_date": departure.isoformat()},
            difficulty="easy", template="booking", max_tokens=128)
    review_products = ["AeroLamp 300", "BrewMate Mini", "TrailPeak Bottle", "VoltNest Charger"]
    for i in range(4):
        product = review_products[i]
        arrived = date(2026, 3, 1) + timedelta(days=rng.randint(0, 80))
        recommend = i % 2 == 0 or split == "test" and i == 3
        if recommend:
            body = "The product works well, though the build feels a little light. I would still recommend it for daily use."
        else:
            body = "The product stopped working after two days. The support experience was slow. I would not recommend it."
        prompt = (
            f"Review: \"The {product} arrived on {arrived.isoformat()}. {body}\" "
            "Extract product, arrival_date, and recommend as JSON with exactly these keys: product (string), "
            "arrival_date (string), recommend (boolean). Return only the JSON object."
        )
        add(items, split, "extraction", "ext", prompt, "json_fields",
            {"product": product, "arrival_date": arrived.isoformat(), "recommend": recommend},
            difficulty="easy", template="review", max_tokens=128)
    for i in range(4):
        name = NAMES[(i * 7 + (1 if split == "dev" else 3)) % len(NAMES)]
        cid = f"C-{id_number(rng, split, 100, 999)}"
        sid = f"SHP-{id_number(rng, split, 10000, 99999)}"
        boxes = rng.randint(2, 8)
        quoted = round(rng.uniform(12, 45), 2)
        final = round(quoted + rng.uniform(1.5, 14), 2)
        resolution = "replacement" if i % 2 == 0 else "refund"
        other = "refund" if resolution == "replacement" else "replacement"
        contacted = date(2026, 6, 1) + timedelta(days=rng.randint(0, 25))
        prompt = (
            f"Email: On {contacted.isoformat()}, customer {name} (customer ID {cid}) contacted us about shipment {sid} "
            f"containing {boxes} boxes. The carrier initially quoted ${quoted:.2f}, but the final invoice was ${final:.2f}. "
            f"{name} accepted a {resolution} rather than a {other}. Extract these fields as JSON with exactly these keys: "
            "customer_id (string), shipment_id (string), boxes (number), quoted_amount (number), final_amount (number), "
            "resolution (string). Return only the JSON object."
        )
        add(items, split, "extraction", "ext", prompt, "json_fields",
            {"customer_id": cid, "shipment_id": sid, "boxes": boxes, "quoted_amount": quoted,
             "final_amount": final, "resolution": resolution},
            difficulty="hard", template="shipment_resolution", max_tokens=128)
    return items


# ---------------------------------------------------------------------------- classification
CLASSIFICATION_MESSAGES = {
    "billing": [
        "I was charged twice for my monthly subscription. Please refund the duplicate charge.",
        "Why is my latest invoice $18 instead of the $12 plan price I signed up for?",
        "I need a copy of last month's receipt for my expense report.",
        "My card was declined, but the payment still shows as pending on my bank statement.",
        "Please update the billing address on my next invoice; the street name is misspelled.",
        "I cancelled my plan last week, yet I just received an invoice for another month.",
        "The tax line on my invoice looks wrong: I was charged sales tax even though my organization is tax-exempt.",
        "I upgraded to the annual plan, but the receipt only shows the old monthly amount.",
        "Can you explain the extra $5 'processing fee' that appeared on my invoice this month?",
        "My company reimburses me only with itemized invoices, and the PDF I downloaded only shows a total.",
    ],
    "technical": [
        "The mobile app crashes every time I try to upload a photo.",
        "I cannot connect to the VPN from my laptop; the connection times out.",
        "After the latest update, the export button does nothing when I click it.",
        "The dashboard loads forever and then shows a blank white page in Chrome.",
        "My headset microphone works in other apps, but your video call tool never detects it.",
        "I can sign in without any trouble, but opening a shared document freezes the browser tab.",
        "The report downloads correctly as a CSV, but every date in the file appears one day early.",
        "Whenever I paste text containing emoji into the editor, the rest of the paragraph disappears.",
        "The search bar returns no results even for the exact title of a document I created this morning.",
        "Sync finishes on my phone, but the same notes never appear on my desktop browser.",
    ],
    "account": [
        "I forgot my password and the reset email never arrives. I am locked out.",
        "How do I change the email address linked to my account?",
        "Please delete my profile and all of the personal data associated with it.",
        "I want to enable two-factor authentication for my login.",
        "Our office manager left the company. Please transfer ownership of the workspace to me.",
        "The login page says my account is suspended, but I have not received any email explaining why.",
        "Can I merge my personal workspace with the team account I use at work?",
        "Please send me a copy of all the personal information your company holds about me.",
        "I never received the verification email when I created my account this morning, so I cannot activate it.",
        "Please remove the old phone number from my profile; I no longer have access to it for security codes.",
    ],
    "shipping": [
        "My package was marked delivered yesterday, but nothing arrived at my door.",
        "Can I change the delivery address for order #4821 before it ships?",
        "The tracking page has not updated in four days.",
        "My order was supposed to arrive on Monday, but the courier now says Thursday.",
        "The box arrived badly crushed and the ceramic bowl inside is broken.",
        "I received a notification that my parcel is waiting at the pickup point, but I never chose that option.",
        "The tracking number in my confirmation email belongs to a different city entirely.",
        "I paid for express delivery, yet the order still took nine days to arrive.",
        "The courier left my package with a neighbor without asking me first.",
        "I need to schedule a new delivery attempt because nobody was home when the courier came.",
    ],
}


def build_classification(rng, split):
    items = []
    current = []
    for label in ALLOWED_LABELS:
        current.extend((label, text) for text in CLASSIFICATION_MESSAGES[label])
    # First half of every label's messages is dev, second half is test. Deterministic order.
    start = 0 if split == "dev" else 5
    chosen = []
    for label_index, label in enumerate(ALLOWED_LABELS):
        block = current[label_index * 10 : (label_index + 1) * 10]
        chosen.extend(block[start : start + 5])
    rng.shuffle(chosen)
    for index, (label, text) in enumerate(chosen):
        # The messages in positions 5-9 of each original list tend to be more nuanced;
        # retain that metadata only for analysis, never for routing.
        original_position = CLASSIFICATION_MESSAGES[label].index(text)
        difficulty = "easy" if original_position < 3 else "hard"
        prompt = (
            "Classify the customer message into exactly one label: billing, technical, account, or shipping.\n"
            "Return only the label.\n\n"
            f"Message: \"{text}\""
        )
        add(items, split, "classification", "cls", prompt, "label", label, difficulty=difficulty,
            template="support_ticket", max_tokens=16, allowed=list(ALLOWED_LABELS))
    return items


# ---------------------------------------------------------------------------- grounded QA
def build_grounded_qa(rng, split):
    items = []
    offset = 0 if split == "dev" else 6

    def add_g(prompt, expected, difficulty, template):
        acceptable = [expected] if isinstance(expected, str) else expected
        add(items, split, "grounded_qa", "gqa", prompt, "short_text", {"acceptable": acceptable},
            difficulty=difficulty, template=template, max_tokens=64)

    branches = ["Northside", "Riverside", "Oakwood", "Summit", "Harbor", "Maple", "Brookfield", "Highland", "Lakeside", "Fairview", "Hillcrest", "Westgate"]
    for i in range(4):
        branch = branches[(offset + i) % len(branches)]
        received = rng.randint(42, 96)
        lent1 = rng.randint(8, 25)
        lent2 = rng.randint(5, 18)
        magazines = rng.randint(5, 24)
        passage = (
            f"The {branch} branch library received {received} new books on Monday. It lent out {lent1} of those new books on Tuesday "
            f"and {lent2} more on Wednesday. The library also received {magazines} donated magazines, which are not books."
        )
        if i % 2 == 0:
            question = "How many new books did the library receive on Monday?"
            expected = str(received)
        else:
            question = "How many of the new books are still available at the end of Wednesday?"
            expected = str(received - lent1 - lent2)
        add_g(f"Use the passage to answer the question. Answer with only a short answer.\n\nPassage: {passage}\n\nQuestion: {question}",
              expected, "easy" if i < 2 else "hard", "library_inventory")

    workshops = ["grant writing", "data ethics", "public speaking", "research methods", "project planning", "academic writing", "photo editing", "budgeting"]
    for i in range(4):
        workshop = workshops[(offset + i) % len(workshops)]
        base_times = [("9:00", 9, 0), ("9:30", 9, 30), ("10:00", 10, 0), ("10:30", 10, 30), ("11:00", 11, 0), ("13:00", 13, 0), ("14:00", 14, 0)]
        start_label, hour, minute = base_times[(offset + i * 2) % len(base_times)]
        room = rng.randint(101, 459)
        start_dt = datetime(2026, 5, 12, hour, minute)
        end_dt = start_dt + timedelta(minutes=45)
        def fmt_clock(dt):
            h12 = dt.hour % 12 or 12
            suffix = "a.m." if dt.hour < 12 else "p.m."
            return f"{h12}:{dt.minute:02d} {suffix}"
        passage = (
            f"The {workshop} workshop begins at {start_label} in Room {room}. The registration desk opens 30 minutes before the workshop begins. "
            "The orientation talk lasts 45 minutes and starts immediately when the workshop begins."
        )
        if i == 0:
            question, expected = "Which room hosts the workshop?", [f"Room {room}", str(room)]
        elif i == 1:
            question, expected = "How many minutes before the workshop does the registration desk open?", "30"
        else:
            question, expected = "What time does the orientation talk end?", [fmt_clock(end_dt), fmt_clock(end_dt).replace("a.m.", "am").replace("p.m.", "pm")]
        add_g(f"Use the passage to answer the question. Answer with only a short answer.\n\nPassage: {passage}\n\nQuestion: {question}",
              expected, "easy" if i < 2 else "hard", "workshop_schedule")

    for i in range(4):
        base = (offset + i * 4) % len(NAMES)
        manager, engineer, designer, marketer = (NAMES[(base + j * 5) % len(NAMES)] for j in range(4))
        passage = (
            f"{manager} manages the design team. {engineer} leads engineering and reports to {manager}. "
            f"{designer} is the newest designer on {manager}'s design team. {marketer} leads marketing and reports to {engineer}."
        )
        name_forms = lambda name: [name, name.split()[0]]
        if i == 0:
            question, expected = "Who leads engineering?", name_forms(engineer)
        elif i == 1:
            question, expected = "Who manages the design team?", name_forms(manager)
        elif i == 2:
            question, expected = f"Who is {designer}'s manager?", name_forms(manager)
        else:
            question, expected = f"Who does {marketer} report to?", name_forms(engineer)
        add_g(f"Use the passage to answer the question. Answer with only a short answer.\n\nPassage: {passage}\n\nQuestion: {question}",
              expected, "easy" if i < 2 else "hard", "team_roles")

    return_window = 30 if split == "dev" else 45
    for i in range(4):
        passage = (
            f"Orders placed online may be returned within {return_window} days of delivery if they are unworn and in original packaging. "
            "Final-sale items cannot be returned, regardless of condition."
        )
        if i == 0:
            question, expected = "How many days after delivery may online orders be returned?", str(return_window)
        elif i == 1:
            question, expected = "Can final-sale items be returned?", "No"
        else:
            item = ["jacket", "sweater", "coat", "backpack"][(offset + i) % 4]
            delivered = date(2026, 3, 1) + timedelta(days=rng.randint(0, 14))
            final_sale = i == 3
            if i == 2:
                # Boundary cases: one day past the dev window, exactly on the test window.
                offset_days = 31 if split == "dev" else return_window
                condition = "is unworn and still in its original packaging"
                final_text = ""
            else:
                offset_days = rng.randint(10, 26)
                condition = "is unworn and still in its original packaging"
                final_text = " It was marked final sale when purchased."
            return_day = delivered + timedelta(days=offset_days)
            allowed = not final_sale and offset_days <= return_window
            question = (
                f"A customer received a {item} on {delivered.strftime('%B')} {delivered.day}, {delivered.year}. The {item} {condition}.{final_text} "
                f"The customer wants to return it on {return_day.strftime('%B')} {return_day.day}, {return_day.year}. Is the return allowed under the policy?"
            )
            expected = "Yes" if allowed else "No"
        add_g(f"Use the passage to answer the question. Answer with only a short answer.\n\nPassage: {passage}\n\nQuestion: {question}",
              expected, "easy" if i < 2 else "hard", "return_policy")

    products = ["Orbit", "Nova", "Vortex", "Terra", "Lumen", "Atlas", "Echo", "Pulse", "Zephyr", "Onyx", "Cinder", "Halcyon"]
    for i in range(4):
        product = products[(offset + i) % len(products)]
        watts = rng.choice([600, 750, 900, 1000, 1200])
        litres = rng.choice(["1.2", "1.5", "1.8", "2.0"])
        motor_months = rng.choice([18, 24, 36])
        pitcher_months = rng.choice([6, 12, 18])
        passage = (
            f"The {product} blender has a {watts}-watt motor and a {litres}-litre pitcher. Its warranty covers the motor for {motor_months} months "
            f"and the pitcher for {pitcher_months} months. The warranty does not cover damage caused by dropping the appliance."
        )
        if i == 0:
            question, expected = f"How many watts is the {product} blender's motor?", str(watts)
        elif i == 1:
            question, expected = f"How many months is the {product} blender's pitcher warranty?", [f"{pitcher_months} months", f"{pitcher_months} month"]
        elif i == 2:
            age = motor_months - 2
            question = f"A customer bought the {product} blender {age} months ago. Its motor has stopped working, and the customer never dropped it. Is the motor repair covered by the warranty?"
            expected = "Yes"
        else:
            age = max(1, pitcher_months - 3)
            question = f"A customer bought the {product} blender {age} months ago. The pitcher cracked after the customer accidentally dropped it. Is a replacement pitcher covered by the warranty?"
            expected = "No"
        add_g(f"Use the passage to answer the question. Answer with only a short answer.\n\nPassage: {passage}\n\nQuestion: {question}",
              expected, "easy" if i < 2 else "hard", "product_warranty")
    return items


# ---------------------------------------------------------------------------- math
def build_math(rng, split):
    items = []
    def add_m(prompt, answer, difficulty, template, *, numeric=True, grader="number"):
        expected = answer if numeric else answer
        add(items, split, "math", "math", prompt + " Give only the final number.", grader, expected,
            difficulty=difficulty, template=template, max_tokens=128)

    for _ in range(2):
        a, b = (rng.randint(6, 10) if split == "dev" else rng.randint(11, 15)), (rng.randint(3, 5) if split == "dev" else rng.randint(6, 9))
        add_m(f"A bakery packs {a} muffins in each box. How many muffins are in {b} boxes?", a * b, "easy", "muffin_boxes")
    for _ in range(2):
        a = rng.randint(45, 69) if split == "dev" else rng.randint(72, 98)
        b = rng.randint(10, 21) if split == "dev" else rng.randint(22, 34)
        add_m(f"A shelf has {a} books. {b} of them are borrowed by students. How many books remain on the shelf?", a - b, "easy", "books_remaining")
    for _ in range(2):
        b = rng.randint(3, 5) if split == "dev" else rng.randint(6, 9)
        each = rng.randint(4, 7) if split == "dev" else rng.randint(8, 12)
        add_m(f"{b * each} stickers are shared equally among {b} friends. How many stickers does each friend get?", each, "easy", "equal_sharing")
    for _ in range(2):
        a = (rng.randint(150, 599) if split == "dev" else rng.randint(600, 1100)) / 100
        b = (rng.randint(120, 449) if split == "dev" else rng.randint(450, 800)) / 100
        add_m(f"Maya buys a notebook for ${a:.2f} and a pen for ${b:.2f}. How much does she spend in total?", round(a + b, 2), "easy", "money_addition")
    for _ in range(2):
        crates = rng.randint(12, 17) if split == "dev" else rng.randint(18, 24)
        per = rng.randint(15, 22) if split == "dev" else rng.randint(23, 30)
        leaked = rng.randint(30, 64) if split == "dev" else rng.randint(65, 100)
        add_m(f"A truck carries {crates} crates. Each crate holds {per} bottles. {leaked} bottles leak and are removed. How many good bottles remain?", crates * per - leaked, "hard", "truck_bottles")
    for _ in range(2):
        weekly = rng.randint(8, 13) if split == "dev" else rng.randint(14, 20)
        weeks = rng.randint(4, 6) if split == "dev" else rng.randint(7, 9)
        spent = rng.randint(15, weekly * weeks - 10)
        add_m(f"Lena saves ${weekly} each week for {weeks} weeks. She then spends ${spent} on a gift. How much money does she have left?", weekly * weeks - spent, "hard", "savings")
    for _ in range(2):
        original = rng.choice([40, 60, 80]) if split == "dev" else rng.choice([100, 120, 160, 200])
        percent = rng.choice([10, 20, 25, 50])
        shipping = rng.randint(4, 12)
        total = original * (100 - percent) // 100 + shipping
        add_m(f"A jacket costs ${original}. It is discounted by {percent}%. A shipping fee of ${shipping} is then added. What is the total price?", total, "hard", "discount_shipping")
    for _ in range(2):
        daily = rng.randint(8, 13) if split == "dev" else rng.randint(14, 20)
        days = rng.randint(5, 8) if split == "dev" else rng.randint(9, 12)
        total_pages = daily * days + rng.randint(15, 70)
        add_m(f"Emma reads {daily} pages each day. After {days} days, how many pages does she have left to finish a {total_pages}-page book?", total_pages - daily * days, "hard", "reading_pages")
    for _ in range(2):
        blue = rng.randint(5, 9) if split == "dev" else rng.randint(10, 15)
        k = rng.randint(2, 4)
        total = (k + 1) * blue
        add_m(f"A box contains {total} marbles. There are {k} times as many red marbles as blue marbles, and every marble is red or blue. How many red marbles are there?", k * blue, "hard", "ratio_marbles")
    for _ in range(2):
        base = rng.choice([25, 50, 75]) if split == "dev" else rng.choice([100, 125, 150, 175, 200])
        rate = 8
        add_m(f"A desk lamp costs ${base} before tax. Sales tax is {rate}%, charged on the full price of the lamp. What is the total price including tax?", round(base * (100 + rate) / 100, 2), "hard", "tax_total")
    return items


# ---------------------------------------------------------------------------- code trace
def build_code(rng, split):
    items = []
    def add_c(code, output, difficulty, template):
        prompt = f"What does the following Python code print? Reply with only the printed result, with no explanation.\n\n{FENCE}python\n{code}\n{FENCE}"
        add(items, split, "code", "code", prompt, "exact", str(output), difficulty=difficulty, template=template, max_tokens=64)

    for _ in range(2):
        a = rng.randint(2, 6) if split == "dev" else rng.randint(7, 12)
        b, c = rng.randint(2, 9), rng.randint(2, 9)
        add_c(f"print({a} + {b} * {c})", a + b * c, "easy", "precedence")
    for _ in range(2):
        word = rng.choice(["go", "ha", "no"]) if split == "dev" else rng.choice(["la", "tap", "yo"])
        times = rng.randint(2, 5)
        add_c(f"print({word!r} * {times})", word * times, "easy", "string_repeat")
    for _ in range(2):
        nums = rng.sample(range(1, 45), 6) if split == "dev" else rng.sample(range(50, 100), 6)
        idx = rng.randint(0, 5)
        add_c(f"nums = {nums!r}\nprint(nums[{idx}])", nums[idx], "easy", "list_index")
    length_words = ["gateway", "python", "model", "router", "cache", "tensor"] if split == "dev" else ["rocket", "garden", "planet", "window", "signal", "bridge"]
    for word in rng.sample(length_words, 2):
        add_c(f"word = {word!r}\nprint(len(word))", len(word), "easy", "string_length")
    for _ in range(2):
        start = rng.randint(1, 3) if split == "dev" else rng.randint(4, 6)
        end = start + rng.randint(3, 7)
        factor = rng.randint(2, 4)
        code = f"total = 0\nfor i in range({start}, {end}):\n    total += i * {factor}\nprint(total)"
        add_c(code, factor * sum(range(start, end)), "hard", "loop_accumulator")
    for _ in range(2):
        start = rng.randint(1, 2) if split == "dev" else rng.randint(3, 5)
        end = start + rng.randint(4, 8)
        code = f"count = 0\nfor n in range({start}, {end}):\n    if n % 2 == 0:\n        count += n\nprint(count)"
        add_c(code, sum(n for n in range(start, end) if n % 2 == 0), "hard", "conditional_loop")
    x_pool = [3, 5, 6, 8] if split == "dev" else [4, 7, 9, 10, 11]
    for x in rng.sample(x_pool, 2):
        code = f"def transform(x):\n    if x % 2 == 0:\n        return x * 3\n    return x + 5\nprint(transform({x}))"
        add_c(code, 3 * x if x % 2 == 0 else x + 5, "hard", "function_conditional")
    reverse_words = ["gateway", "python", "model"] if split == "dev" else ["router", "tensor", "garden", "planet"]
    for word in rng.sample(reverse_words, 2):
        add_c(f"s = {word!r}\nprint(s[::-1])", word[::-1], "hard", "string_reverse")
    pairs = [("banana", "a"), ("gateway", "a"), ("tensor", "t"), ("mississippi", "s"), ("bookkeeper", "o"), ("banana", "n"), ("avocado", "a"), ("parallel", "l")]
    for i in range(2):
        word, target = pairs[((0 if split == "dev" else 4) + i) % len(pairs)]
        code = f"word = {word!r}\ncount = 0\nfor ch in word:\n    if ch == {target!r}:\n        count += 1\nprint(count)"
        add_c(code, word.count(target), "hard", "count_characters")
    n_pool = [3, 4, 5] if split == "dev" else [6, 7, 8]
    for n in rng.sample(n_pool, 2):
        add_c(f"print(sum(x * x for x in range(1, {n} + 1)))", sum(x * x for x in range(1, n + 1)), "hard", "sum_of_squares")
    return items


def build_split(split):
    base = 20261217 + (0 if split == "dev" else 9173)
    items = []
    for offset, builder in enumerate([build_extraction, build_classification, build_grounded_qa, build_math, build_code]):
        items.extend(builder(random.Random(base + offset * 101), split))
    return items


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_items = []
    manifest = {"dataset_version": "1.0", "description": "Self-contained verifiable gateway evaluation suite.", "splits": {}}
    for split in ["dev", "test"]:
        items = build_split(split)
        all_items.extend(items)
        path = OUT / f"{split}.jsonl"
        text = "".join(json.dumps(item, ensure_ascii=False, sort_keys=False) + "\n" for item in items)
        path.write_text(text, encoding="utf-8", newline="\n")
        counts = {}
        for item in items:
            counts[item["category"]] = counts.get(item["category"], 0) + 1
        manifest["splits"][split] = {
            "file": path.name,
            "count": len(items),
            "categories": counts,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    ids = [item["id"] for item in all_items]
    if len(ids) != len(set(ids)):
        raise SystemExit("Duplicate item ids generated")
    prompts = [item["messages"][0]["content"] for item in all_items]
    if len(prompts) != len(set(prompts)):
        raise SystemExit("Duplicate prompts generated across splits")
    manifest["total_items"] = len(all_items)
    manifest["unique_prompts"] = len(set(prompts))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

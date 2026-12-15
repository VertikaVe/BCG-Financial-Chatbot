"""
Global Finance Corp. (GFC) - Rule-Based Financial Chatbot Prototype
BCG GenAI Consulting Virtual Experience - Task 2

This is a SIMPLIFIED rule-based chatbot. It is NOT a generative-AI system.
It understands questions with if / elif / else rules, string matching and
keyword detection, and it answers ONLY from the dataset BCG_Financial_Data.csv
(Microsoft, Tesla and Apple, FY2023 - FY2025, all figures in USD millions).

How the code is organised
-------------------------
1. Helper functions   : load_data, normalize, pct_change, direction, formatting
2. FinancialChatbot   : the chatbot class
       parse()          -> detects company / metric / year / intent keywords
       respond()        -> the main if / elif / else decision chain
       _..._reply()     -> one function per kind of question
3. run_chat() / main  : the command-line loop that uses input()

Run it with:   python chatbot.py
Demo mode:     python chatbot.py --demo
"""

import re
import sys
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# 1. CONSTANTS AND SMALL HELPER FUNCTIONS
# --------------------------------------------------------------------------

DEFAULT_CSV = Path(__file__).resolve().parent / "BCG_Financial_Data.csv"

METRIC_COLUMNS = [
    "Total Revenue",
    "Net Income",
    "Total Assets",
    "Total Liabilities",
    "Operating Cash Flow",
]
REQUIRED_COLUMNS = ["Company", "Fiscal Year"] + METRIC_COLUMNS

# Words used in sentences for each metric.
METRIC_LABELS = {
    "Total Revenue": "total revenue",
    "Net Income": "net income",
    "Total Assets": "total assets",
    "Total Liabilities": "total liabilities",
    "Operating Cash Flow": "operating cash flow",
}

PLURAL_METRICS = {"Total Assets", "Total Liabilities"}      # "were" instead of "was"

# Keyword patterns (regular expressions) that identify each metric.
METRIC_PATTERNS = {
    "Total Revenue": r"\b(revenues?|net sales|sales|turnover)\b",
    "Net Income": r"\b(net income|net profit|net earnings|profits?|earnings|income)\b",
    "Total Assets": r"\b(assets?)\b",
    "Total Liabilities": r"\b(liabilit(?:y|ies))\b",
    "Operating Cash Flow": r"\b(operating cash flows?|operating cash|cash flows?|ocf)\b",
}

# Alternative names for the companies (lower case).
COMPANY_ALIASES = {
    "Microsoft": ["microsoft", "msft"],
    "Tesla": ["tesla", "tsla"],
    "Apple": ["apple", "aapl"],
}

# Well-known companies that are NOT in the dataset. Used only to give a clear
# "unsupported company" message instead of guessing.
OTHER_COMPANY_HINTS = [
    "google", "alphabet", "amazon", "meta", "facebook", "nvidia", "netflix",
    "intel", "amd", "ibm", "oracle", "samsung", "sony", "toyota", "ford",
    "general motors", "walmart", "jpmorgan", "coca cola", "pepsi", "disney",
    "nike", "adobe", "salesforce", "uber", "airbnb", "spotify", "twitter",
    "tcs", "infosys", "reliance", "wipro", "boeing", "paypal", "visa",
    "mastercard", "berkshire", "exxon", "pfizer", "huawei", "xiaomi", "byd",
]

# Words that can follow "of / for / about / on" but are not company names.
GENERIC_WORDS = {
    "all", "each", "every", "the", "fy", "fiscal", "year", "years", "my", "our",
    "me", "this", "last", "a", "an", "company", "companies", "three", "both",
    "any", "financial", "total", "net", "operating", "revenue", "income",
    "assets", "liabilities", "cash", "i", "you", "it", "gfc", "bcg", "global",
}

# Intent keyword patterns (applied to the normalised text).
INTENT_PATTERNS = {
    "change": r"\b(chang\w*|growth|grow\w*|grew|increase\w*|decrease\w*|rise|rose|risen|fall|fell|drop\w*|decline\w*|yoy|year[- ]over[- ]year)\b",
    "trend": r"\b(trend\w*|over the years|all years|every year|each year|history|historical|year by year|across years|all three years|three years|over time)\b",
    "high": r"\b(highest|largest|biggest|greatest|maximum|max|top|best|most)\b",
    "low": r"\b(lowest|smallest|least|minimum|min|worst|fewest)\b",
    "compare": r"\b(compar\w*|versus|vs|side by side|all companies|every company|each company|all the companies|three companies|all three(?! years)|difference between|against)\b",
    "all_metrics": r"\b(all (the )?(financial )?(metrics|figures|data|details|numbers|indicators)|everything|summary|overview|snapshot|key figures|key metrics|financial profile|full (report|profile|picture))\b",
    "source": r"\b(source|sources|url|link|filing|10-k)\b",
}

EXIT_WORDS = {
    "exit", "quit", "bye", "goodbye", "good bye", "q", "see you",
    "exit chatbot", "quit chatbot", "i want to exit", "i want to quit",
}
RESET_WORDS = {"reset", "clear", "start over", "new chat", "restart"}
HELP_WORDS = {
    "help", "menu", "commands", "examples", "suggestions", "options",
    "what can you do", "what can i ask", "how to use", "how do i use you",
}

FOLLOWUP_PATTERN = r"^(what about|how about|and|also|what of|then|same for)\b"
ABOUT_PATTERN = r"\b(tell me about|about|info on|information on|information about|overview of|details of|details about|profile of|know about|give me|show me|i want to know|i would like to know)\b"
GREETING_PATTERN = r"^(hi+|hello+|hey+|hola|namaste|good (morning|afternoon|evening))\b"
LIST_INFO_PATTERN = (
    r"\b((which|what) (companies|years|metrics)|list (of )?(companies|years|metrics)|"
    r"available (companies|years|data|metrics)|what data|what do you (have|know))\b"
)

GOODBYE = "Goodbye! Thank you for using the GFC Financial Chatbot."


def load_data(path=DEFAULT_CSV):
    """Read the CSV with Pandas, check it, and clean the data types.

    Raises FileNotFoundError if the file is missing and ValueError if the
    columns / values are not what the chatbot needs. Blank metric cells become
    NaN (missing) - they are never filled with invented numbers.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError("Dataset is missing required column(s): " + ", ".join(missing_cols))

    df["Company"] = df["Company"].astype(str).str.strip()
    df["Fiscal Year"] = pd.to_numeric(df["Fiscal Year"], errors="coerce")
    if df["Fiscal Year"].isna().any():
        raise ValueError("Dataset has a row with a missing or non-numeric Fiscal Year.")
    df["Fiscal Year"] = df["Fiscal Year"].astype(int)
    for col in METRIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df.duplicated(["Company", "Fiscal Year"]).any():
        raise ValueError("Dataset has duplicate Company / Fiscal Year rows.")
    return df


def normalize(text):
    """Lower-case, remove punctuation, collapse extra spaces.

    "  What's  the REVENUE of Microsoft?? " -> "what the revenue of microsoft"
    """
    t = str(text).lower().replace("\u2019", "'").replace("\u2018", "'")
    t = re.sub(r"'s\b", "", t)                      # microsoft's -> microsoft
    t = re.sub(r"[^a-z0-9%\s\-/&]", " ", t)         # drop punctuation
    t = re.sub(r"\s+", " ", t).strip()
    return t


def has(pattern, text):
    """True if the regular-expression pattern is found in the text."""
    return re.search(pattern, text) is not None


def pct_change(current, previous):
    """Year-over-year percentage change.

    Percentage Change = ((Current - Previous) / Previous) * 100
    Returns None if a value is missing or the previous value is zero
    (division by zero is avoided safely).
    """
    if current is None or previous is None:
        return None
    if pd.isna(current) or pd.isna(previous):
        return None
    if previous == 0:
        return None
    return (current - previous) / previous * 100


def direction(current, previous):
    """Return 'increased', 'decreased' or 'unchanged'."""
    if current > previous:
        return "increased"
    if current < previous:
        return "decreased"
    return "unchanged"


def fmt_money(value):
    """Format a USD-millions value, e.g. $281,724 million (about $281.72 billion)."""
    sign = "-" if value < 0 else ""
    v = abs(value)
    return f"{sign}${v:,.0f} million (about {sign}${v / 1000:,.2f} billion)"


def find_years(text):
    """Return all years mentioned: 2025, fy2025, fy 25, fy'25 (in order, no repeats)."""
    years = [int(y) for y in re.findall(r"\b(?:fy\s?)?((?:19|20)\d{2})\b", text)]
    years += [2000 + int(y) for y in re.findall(r"\bfy\s?'?(\d{2})\b", text)]
    seen, result = set(), []
    for y in years:
        if y not in seen:
            seen.add(y)
            result.append(y)
    return result


def find_metrics(text):
    """Return the metric column names mentioned, in the order they appear."""
    found = []
    for metric, pattern in METRIC_PATTERNS.items():
        m = re.search(pattern, text)
        if m:
            found.append((m.start(), metric))
    return [metric for _, metric in sorted(found)]


# --------------------------------------------------------------------------
# 2. THE CHATBOT
# --------------------------------------------------------------------------

class FinancialChatbot:
    """Rule-based chatbot that answers from a Pandas DataFrame."""

    def __init__(self, df):
        self.df = df
        self.companies = list(dict.fromkeys(df["Company"]))      # keeps file order
        self.years = sorted(int(y) for y in df["Fiscal Year"].unique())
        self.latest_year = max(self.years)
        # Aliases only for companies that really exist in the dataset.
        self.alias_map = {}
        for company in self.companies:
            names = COMPANY_ALIASES.get(company, [company.lower()])
            self.alias_map[company] = [n.lower() for n in names]
        self.known_aliases = {a for names in self.alias_map.values() for a in names}
        # State management: remembers the conversation between questions.
        self.ctx = {"company": None, "metric": None, "year": None,
                    "awaiting": None, "pending_text": None}

    # ----- data access ----------------------------------------------------

    def get_value(self, company, metric, year):
        """Look up one number. Returns (value, status).

        status is 'ok', 'no_row' (company/year not in dataset) or
        'missing' (row exists but the cell is empty).
        """
        rows = self.df[(self.df["Company"] == company) & (self.df["Fiscal Year"] == year)]
        if rows.empty:
            return None, "no_row"
        value = rows.iloc[0][metric]
        if pd.isna(value):
            return None, "missing"
        return float(value), "ok"

    def fiscal_year_end(self, company, year):
        """Fiscal year end date (text) if the dataset has that column."""
        if "Fiscal Year End" not in self.df.columns:
            return None
        rows = self.df[(self.df["Company"] == company) & (self.df["Fiscal Year"] == year)]
        if rows.empty or pd.isna(rows.iloc[0]["Fiscal Year End"]):
            return None
        return str(rows.iloc[0]["Fiscal Year End"])

    def unavailable_text(self, company, metric, year, status):
        """Honest message when a figure cannot be provided."""
        label = METRIC_LABELS[metric]
        if status == "no_row":
            return f"The dataset has no record for {company} in FY{year}, so I cannot give its {label}."
        return (f"The dataset has no value for {company}'s {label} in FY{year} "
                f"(missing data), so I cannot answer that.")

    # ----- parsing (keyword detection) --------------------------------------

    def find_companies(self, text):
        """Return supported companies mentioned, in the order they appear."""
        found = []
        for company, aliases in self.alias_map.items():
            positions = [m.start() for a in aliases
                         for m in [re.search(rf"\b{re.escape(a)}\b", text)] if m]
            if positions:
                found.append((min(positions), company))
        return [c for _, c in sorted(found)]

    def find_unsupported(self, raw, text):
        """Detect company names that are NOT in the dataset."""
        found = []
        hints = OTHER_COMPANY_HINTS + [a for names in COMPANY_ALIASES.values() for a in names]
        for name in hints:
            if name not in self.known_aliases and re.search(rf"\b{re.escape(name)}\b", text):
                found.append(name.title())
        # Capitalised word(s) after of / for / about / on, e.g. "revenue of Zomato".
        for m in re.finditer(r"\b(?:of|for|about|on)\s+([A-Z][\w&.\-]*(?:\s+[A-Z][\w&.\-]*)*)", raw):
            cand = normalize(m.group(1))
            words = cand.split()
            if not words or words[0] in GENERIC_WORDS:
                continue
            if find_metrics(cand) or find_years(cand):
                continue
            if any(w in self.known_aliases for w in words):
                continue
            if cand.title() not in found and not any(cand == f.lower() for f in found):
                found.append(m.group(1).strip())
        return found

    def parse(self, raw):
        """Turn the user's text into a dictionary of detected 'slots' and flags."""
        text = normalize(raw)
        flag_text = re.sub(r"\bmost recent\b", "latest", text)     # 'most' != 'highest'
        flag_text = re.sub(r"\b(what|how) about\b", "", flag_text)
        years_all = find_years(text)
        flags = {name: has(pattern, flag_text) for name, pattern in INTENT_PATTERNS.items()}
        has_intent = any(flags.values())
        companies = self.find_companies(text)
        metrics = find_metrics(text)
        followup = has(FOLLOWUP_PATTERN, text)
        short_slot_only = (len(text.split()) <= 4 and not has_intent and
                           not has(ABOUT_PATTERN, flag_text) and
                           bool(companies or metrics or years_all))
        return {
            "raw": raw,
            "text": text,
            "companies": companies,
            "unsupported": self.find_unsupported(raw, text),
            "metrics": metrics,
            "years": [y for y in years_all if y in self.years],
            "bad_years": [y for y in years_all if y not in self.years],
            "latest": has(r"\b(last year|latest|most recent|current year|this year|recent)\b", text),
            "flags": flags,
            "has_intent": has_intent,
            "about": has(ABOUT_PATTERN, flag_text),
            "followup": followup or short_slot_only,
            "all_word": text in ("all", "everything", "all of them"),
        }

    # ----- fixed replies ----------------------------------------------------

    def is_exit(self, text):
        return normalize(text) in EXIT_WORDS

    def help_text(self):
        names = ", ".join(self.companies)
        years = ", ".join(f"FY{y}" for y in self.years)
        return (
            f"I can answer questions about {names} for {years} (all figures in USD millions).\n"
            "Examples you can type:\n"
            "  - What is the total revenue of Microsoft in 2025?\n"
            "  - What is the net income of Apple in 2024?\n"
            "  - What are the total assets of Tesla in 2025?\n"
            "  - What are the total liabilities of Microsoft in 2025?\n"
            "  - What is the operating cash flow of Apple in 2025?\n"
            "  - Compare the revenue of Microsoft, Tesla, and Apple in 2025.\n"
            "  - Which company generated the highest revenue in 2025?\n"
            "  - Which company generated the highest net income in 2025?\n"
            "  - Which company generated the highest operating cash flow in 2025?\n"
            "  - How has Microsoft's revenue changed from 2024 to 2025?\n"
            "  - How has Tesla's net income changed from 2024 to 2025?\n"
            "  - Compare the net income of all three companies in 2025.\n"
            "  - Show all financial metrics for Microsoft in 2025.\n"
            "  - Show Apple's revenue trend over all years.\n"
            "  - What is the source of Tesla's 2025 data?\n"
            "Commands: 'help' shows this list, 'reset' clears the conversation, 'exit' or 'quit' ends the chat.\n"
            "Metrics I know: " + ", ".join(METRIC_LABELS[m] for m in METRIC_COLUMNS) + "."
        )

    def info_text(self):
        return (
            "Companies: " + ", ".join(self.companies) + ".\n"
            "Fiscal years: " + ", ".join(f"FY{y}" for y in self.years) + ".\n"
            "Metrics: " + ", ".join(METRIC_LABELS[m] for m in METRIC_COLUMNS) + " (USD millions)."
        )

    def unknown_reply(self):
        self.ctx.update(awaiting=None, pending_text=None)
        return ("Sorry, I can only provide information on the predefined financial queries "
                "(revenue, net income, assets, liabilities, operating cash flow, comparisons, "
                "rankings and year-over-year changes).\n" + self._suggest(None, None, None))

    def _unsupported_company_reply(self, names):
        self.ctx.update(awaiting=None, pending_text=None)
        return (f"Sorry, I do not have data for {names}. My dataset covers only "
                f"{self._join(self.companies)} for {self._join([f'FY{y}' for y in self.years])}.\n"
                + self._suggest(None, None, None))

    def _unavailable_year_reply(self, bad_years):
        self.ctx.update(awaiting=None, pending_text=None)
        bad = self._join([f"FY{y}" for y in bad_years])
        ok = self._join([f"FY{y}" for y in self.years])
        return f"Sorry, {bad} is not available in my dataset. I only have data for {ok}."

    @staticmethod
    def _join(items):
        """['a','b','c'] -> 'a, b and c'"""
        items = list(items)
        if len(items) <= 1:
            return "".join(items)
        return ", ".join(items[:-1]) + " and " + items[-1]

    # ----- the main decision chain ------------------------------------------

    def respond(self, user_text):
        """Main entry point: takes the user's text, returns the bot's reply."""
        if user_text is None or not str(user_text).strip():
            return "Please type a question, or type 'help' to see what I can answer."
        raw = str(user_text)
        p = self.parse(raw)
        t = p["text"]

        # --- simple commands (if / elif / else chain) ---
        if self.is_exit(raw):
            return GOODBYE
        elif t in RESET_WORDS:
            self.ctx.update(company=None, metric=None, year=None, awaiting=None, pending_text=None)
            return "Okay, I have cleared the conversation context. What would you like to know?"
        elif t in HELP_WORDS or raw.strip() == "?" or t.startswith("help"):
            return self.help_text()
        elif has(GREETING_PATTERN, t) and not (p["companies"] or p["metrics"] or p["years"]):
            return ("Hello! I am the GFC Financial Chatbot. Ask me about Microsoft, Tesla or Apple "
                    "(FY2023-FY2025), or type 'help' for examples.")
        elif has(LIST_INFO_PATTERN, t) and not (p["companies"] or p["metrics"]):
            return self.info_text()
        elif not t:
            return self.unknown_reply()

        # --- state management: is this answer to my previous question? ---
        if self.ctx["awaiting"]:
            p, reply = self._merge_with_pending(p)
            if reply is not None:
                return reply
        return self._answer_data_query(p)

    def _merge_with_pending(self, p):
        """If the bot asked a question last turn, merge the user's short answer
        into the unfinished question. Returns (parsed_query, reply_or_None)."""
        awaiting = self.ctx["awaiting"]
        pending = self.ctx["pending_text"] or ""
        no_intent = not p["has_intent"]
        merge = False
        if awaiting == "metric":
            merge = no_intent and not p["companies"] and (bool(p["metrics"]) or p["all_word"])
        elif awaiting == "company":
            merge = no_intent and bool(p["companies"])
        if merge:
            extra = "all metrics" if p["all_word"] else p["raw"]
            merged = f"{pending} {extra}"
            self.ctx.update(awaiting=None, pending_text=None)
            return self.parse(merged), None
        # Only a year was given: remember it and ask the same question again.
        if no_intent and p["years"] and not p["companies"] and not p["metrics"]:
            self.ctx["pending_text"] = f"{pending} {p['raw']}"
            years = self._join([f"FY{y}" for y in p["years"]])
            return p, f"Got it ({years}). " + self._question_for(awaiting)
        # Otherwise it is a brand-new question.
        self.ctx.update(awaiting=None, pending_text=None)
        return p, None

    def _question_for(self, awaiting):
        if awaiting == "metric":
            return ("Which financial metric would you like to know about? Choose from: "
                    + ", ".join(METRIC_LABELS[m] for m in METRIC_COLUMNS) + " (or say 'all').")
        return "Which company do you mean? Choose from: " + ", ".join(self.companies) + "."

    def _ask_metric(self, p, companies):
        self.ctx.update(awaiting="metric", pending_text=p["raw"], company=companies[0] if len(companies) == 1 else None)
        about = f" to know about {self._join(companies)}" if companies else ""
        return (f"Which financial metric would you like{about}? Choose from: "
                + ", ".join(METRIC_LABELS[m] for m in METRIC_COLUMNS)
                + " (or say 'all'). You can add a year, for example 'revenue in 2025'.")

    def _ask_company(self, p):
        self.ctx.update(awaiting="company", pending_text=p["raw"])
        return "Which company do you mean? Choose from: " + ", ".join(self.companies) + "."

    def _answer_data_query(self, p):
        """Decide which kind of financial question this is."""
        ctx = self.ctx
        f = p["flags"]
        companies, metrics, years = list(p["companies"]), list(p["metrics"]), list(p["years"])
        pre = []

        # ---- error handling first: unsupported company / unavailable year ----
        if p["unsupported"]:
            names = self._join(p["unsupported"])
            if not companies:
                return self._unsupported_company_reply(names)
            pre.append(f"Note: I have no data for {names}, so I left it out.")
        if p["bad_years"]:
            return self._unavailable_year_reply(p["bad_years"])

        # ---- follow-up questions ("What about Tesla?") use remembered context ----
        used_ctx_year = False
        if p["followup"]:
            if not companies and ctx["company"]:
                companies = [ctx["company"]]
            if not metrics and ctx["metric"]:
                metrics = [ctx["metric"]]
            if not years and ctx["year"]:
                years, used_ctx_year = [ctx["year"]], True

        # ---- the if / elif / else chain that picks the answer type ----
        if f["source"]:
            reply = self._source_reply(companies, years)
        elif f["change"]:
            reply = self._change_reply(p, companies, metrics, years, pre)
        elif f["trend"]:
            reply = self._trend_reply(p, companies, metrics, years, pre)
        elif f["high"] or f["low"]:
            reply = self._extreme_reply(p, companies, metrics, years, f["low"] and not f["high"], pre)
        elif f["compare"]:
            reply = self._compare_reply(p, companies, metrics, years, pre)
        elif f["all_metrics"]:
            reply = self._all_metrics_reply(p, companies, years, pre)
        elif companies and metrics:
            reply = self._lookup_reply(p, companies, metrics, years, used_ctx_year, pre)
        elif companies and (p["about"] or p["followup"] or len(p["text"].split()) <= 4):
            # e.g. "Tell me about Microsoft" -> ask which metric (conversation state)
            reply = self._ask_metric(p, companies)
        elif metrics:
            # metric without company: use remembered company, else show all companies
            if ctx["company"]:
                reply = self._lookup_reply(p, [ctx["company"]], metrics, years, used_ctx_year, pre)
            else:
                reply = self._compare_reply(p, [], metrics, years, pre, auto=True)
        elif years and ctx["company"] and ctx["metric"]:
            reply = self._lookup_reply(p, [ctx["company"]], [ctx["metric"]], years, True, pre)
        else:
            reply = self.unknown_reply()
        return reply

    # ----- answer builders ----------------------------------------------------

    def _pick_year(self, p, years, used_ctx_year=False):
        """Return (year, note). Uses the latest year when none was given."""
        if years:
            return years[-1], None
        note = None
        if not p["latest"] and not used_ctx_year:
            note = (f"(You did not mention a year, so I used the latest year in the "
                    f"dataset, FY{self.latest_year}.)")
        return self.latest_year, note

    def _notes(self, companies, metrics, years):
        """Accounting notes taken from the dataset's own documentation."""
        notes = []
        if "Net Income" in metrics and "Tesla" in companies:
            n = "Note: Tesla's net income is net income attributable to common stockholders."
            if len(companies) > 1:
                n += " Accounting definitions may not be identical across companies."
            notes.append(n)
        if "Total Revenue" in metrics and "Apple" in companies:
            notes.append("Note: Apple's revenue is reported as 'Total net sales'.")
        if len(companies) > 1 and years and "Fiscal Year End" in self.df.columns:
            ends = {c: self.fiscal_year_end(c, years[-1]) for c in companies}
            ends = {c: e for c, e in ends.items() if e}
            if len({e[5:] for e in ends.values()}) > 1:
                parts = "; ".join(f"{c} {e}" for c, e in ends.items())
                notes.append(f"Note: fiscal years end on different dates ({parts}), "
                             "so the figures do not cover identical calendar periods.")
        return notes

    def _finish(self, lines, companies, metrics, years, pre=(), post=(), kind=None):
        """Remember the context, add notes and follow-up suggestions."""
        c = companies[0] if len(companies) == 1 else None
        m = metrics[0] if len(metrics) == 1 else None
        y = years[-1] if years else None
        self.ctx.update(company=c, metric=m, year=y, awaiting=None, pending_text=None)
        text = "\n".join(list(pre) + list(lines) + list(post) + self._notes(companies, metrics, years))
        return text + "\n" + self._suggest(c, m, y, skip=kind)

    def _suggest(self, company, metric, year, skip=None):
        """Suggested follow-up questions (never repeats the kind just answered)."""
        names = self._join(self.companies)
        cands = []                                   # list of (kind, question)
        if metric and year:
            label = METRIC_LABELS[metric]
            who = company or self.companies[0]
            if year - 1 in self.years:
                cands.append(("change", f"How has {who}'s {label} changed from {year - 1} to {year}?"))
            elif year + 1 in self.years:
                cands.append(("change", f"How has {who}'s {label} changed from {year} to {year + 1}?"))
            cands.append(("compare", f"Compare the {label} of {names} in {year}."))
            cands.append(("extreme", f"Which company generated the highest {label} in {year}?"))
            cands.append(("all", f"Show all financial metrics for {who} in {year}."))
        elif company and year:
            cands.append(("lookup", f"What is the total revenue of {company} in {year}?"))
            cands.append(("trend", f"Show {company}'s net income trend over all years."))
            cands.append(("extreme", f"Which company generated the highest revenue in {year}?"))
        else:
            c0, y = self.companies[0], self.latest_year
            cands += [("lookup", f"What is the total revenue of {c0} in {y}?"),
                      ("compare", f"Compare the net income of {names} in {y}."),
                      ("extreme", f"Which company generated the highest operating cash flow in {y}?")]
        picks = [q for k, q in cands if k != skip][:3]
        return "Suggested follow-up questions:\n" + "\n".join(f"  - {q}" for q in picks)

    # --- single value lookup ---

    def _lookup_reply(self, p, companies, metrics, years, used_ctx_year, pre):
        if len(companies) > 1:
            return self._compare_reply(p, companies, metrics, years, pre)
        company = companies[0]
        if len(years) > 1:
            if re.search(r"\bfrom\b.*\bto\b|\bbetween\b", p["text"]):
                years = [y for y in self.years if min(years) <= y <= max(years)]   # fill in the middle years
            return self._trend_reply(p, companies, metrics, years, pre)
        year, ynote = self._pick_year(p, years, used_ctx_year)
        lines = []
        for metric in metrics:
            value, status = self.get_value(company, metric, year)
            if status == "ok":
                verb = "were" if metric in PLURAL_METRICS else "was"
                lines.append(f"{company}'s {METRIC_LABELS[metric]} in FY{year} {verb} {fmt_money(value)}.")
            else:
                lines.append(self.unavailable_text(company, metric, year, status))
        if ynote:
            lines.append(ynote)
        return self._finish(lines, [company], metrics, [year], pre)

    # --- comparison of companies ---

    def _compare_reply(self, p, companies, metrics, years, pre, auto=False):
        if not metrics:
            return self._ask_metric(p, companies)
        if len(companies) < 2:
            companies = list(self.companies)
        ys = years if years else None
        year, ynote = self._pick_year(p, years)
        year_list = ys if ys else [year]
        lines = []
        for metric in metrics:
            for y in year_list:
                lines += self._ranking_lines(companies, metric, y)
        if ynote:
            lines.append(ynote)
        return self._finish(lines, companies, metrics, year_list, pre, kind="compare")

    def _ranking_lines(self, companies, metric, year):
        """Lines listing companies from highest to lowest for one metric/year."""
        label = METRIC_LABELS[metric]
        values, problems = [], []
        for c in companies:
            v, status = self.get_value(c, metric, year)
            if status == "ok":
                values.append((c, v))
            else:
                problems.append(self.unavailable_text(c, metric, year, status))
        lines = [f"Comparison of {label} in FY{year} (USD millions):"]
        for i, (c, v) in enumerate(sorted(values, key=lambda x: -x[1]), start=1):
            lines.append(f"  {i}. {c}: {fmt_money(v)}")
        if not values:
            lines.append("  No values are available for this comparison.")
        lines += [f"  {x}" for x in problems]
        return lines

    # --- highest / lowest ---

    def _extreme_reply(self, p, companies, metrics, years, lowest, pre):
        word = "lowest" if lowest else "highest"
        if p["flags"]["change"]:
            return self._change_reply(p, companies, metrics, years, pre)
        if not metrics:
            return self._ask_metric(p, companies)
        lines = []
        # One company and no year -> "in which year was it highest?"
        if len(companies) == 1 and not years:
            company = companies[0]
            for metric in metrics:
                vals = [(y, self.get_value(company, metric, y)) for y in self.years]
                ok = [(y, v) for y, (v, s) in vals if s == "ok"]
                label = METRIC_LABELS[metric]
                if not ok:
                    lines.append(f"No {label} values are available for {company}.")
                    continue
                target = min(v for _, v in ok) if lowest else max(v for _, v in ok)
                best = [y for y, v in ok if v == target]
                yrs = self._join([f"FY{y}" for y in best])
                lines.append(f"{company}'s {word} {label} was in {yrs}: {fmt_money(target)}.")
                lines.append("  All years: " + "; ".join(f"FY{y}: {v:,.0f}" for y, v in ok) + " (USD millions)")
                missing = [f"FY{y}" for y, (v, s) in vals if s != "ok"]
                if missing:
                    lines.append(f"  Not available: {', '.join(missing)}.")
            return self._finish(lines, [company], metrics, [], pre, kind="extreme")
        # Otherwise: compare companies in a year.
        comp = companies if len(companies) > 1 else list(self.companies)
        year, ynote = self._pick_year(p, years)
        year_list = years if years else [year]
        for metric in metrics:
            for y in year_list:
                label = METRIC_LABELS[metric]
                vals = [(c, self.get_value(c, metric, y)) for c in comp]
                ok = [(c, v) for c, (v, s) in vals if s == "ok"]
                bad = [self.unavailable_text(c, metric, y, s) for c, (v, s) in vals if s != "ok"]
                if not ok:
                    lines.append(f"No {label} values are available for FY{y}.")
                    lines += [f"  {b}" for b in bad]
                    continue
                target = min(v for _, v in ok) if lowest else max(v for _, v in ok)
                winners = [c for c, v in ok if v == target]
                lines.append(f"{self._join(winners)} reported the {word} {label} in FY{y}: {fmt_money(target)}.")
                ranking = " > ".join(f"{c} ({v:,.0f})" for c, v in sorted(ok, key=lambda x: -x[1]))
                lines.append(f"  Ranking (USD millions): {ranking}")
                if bad:
                    lines.append("  Excluded from the ranking: " + " ".join(bad))
        if ynote:
            lines.append(ynote)
        return self._finish(lines, comp, metrics, year_list, pre, kind="extreme")

    # --- year-over-year change ---

    def change_sentence(self, company, metric, y0, y1):
        """Describe the change between two years. Returns (sentence, pct_or_None)."""
        label = METRIC_LABELS[metric]
        cur, s1 = self.get_value(company, metric, y1)
        prev, s0 = self.get_value(company, metric, y0)
        if s1 != "ok" or s0 != "ok":
            bad = [f"FY{y}" for y, s in ((y0, s0), (y1, s1)) if s != "ok"]
            return (f"I cannot calculate the change in {company}'s {label}: the value for "
                    f"{' and '.join(bad)} is not available in the dataset.", None)
        diff = cur - prev
        d = direction(cur, prev)
        if d == "unchanged":
            return (f"{company}'s {label} remained unchanged at {fmt_money(cur)} "
                    f"between FY{y0} and FY{y1} (0.00% change).", 0.0)
        change_txt = f"{'+' if diff > 0 else '-'}${abs(diff):,.0f} million"
        pct = pct_change(cur, prev)
        if pct is None:
            return (f"{company}'s {label} {d} from {fmt_money(prev)} in FY{y0} to {fmt_money(cur)} "
                    f"in FY{y1} (absolute change {change_txt}). A percentage change cannot be "
                    f"calculated because the FY{y0} value is zero.", None)
        sentence = (f"{company}'s {label} {d} by {abs(pct):.2f}% from {fmt_money(prev)} in FY{y0} "
                    f"to {fmt_money(cur)} in FY{y1} (absolute change {change_txt}).")
        if prev < 0:
            sentence += f" Note: the FY{y0} value is negative, so interpret the percentage with care."
        return sentence, pct

    def _change_reply(self, p, companies, metrics, years, pre):
        f = p["flags"]
        if not metrics:
            if p["companies"]:
                metrics = list(METRIC_COLUMNS)          # "How has Microsoft changed?" -> all metrics
            else:
                return self._ask_metric(p, companies)
        comp = companies if companies else list(self.companies)
        ys = sorted(set(years))
        if len(ys) >= 3:
            return self._trend_reply(p, companies, metrics, ys, pre)
        note = None
        if len(ys) == 2:
            y0, y1 = ys
        elif len(ys) == 1:
            y1 = ys[0]
            y0 = y1 - 1
        else:
            y1 = self.latest_year
            y0 = y1 - 1
            if not p["latest"]:
                note = f"(No years were mentioned, so I compared the two most recent years: FY{y0} to FY{y1}.)"
        if y0 not in self.years:
            return (f"I cannot calculate a year-over-year change for FY{y1} because the dataset has "
                    f"no FY{y0} data. Try asking about the change from FY{self.years[0]} to FY{self.years[0] + 1}.")
        lines = []
        wants_rank = (f["high"] or f["low"]) and len(comp) > 1
        for metric in metrics:
            if wants_rank:
                results = []
                for c in comp:
                    sentence, pct = self.change_sentence(c, metric, y0, y1)
                    results.append((c, pct, sentence))
                ok = [(c, pct) for c, pct, _ in results if pct is not None]
                label = METRIC_LABELS[metric]
                if ok:
                    pick = min(ok, key=lambda x: x[1]) if (f["low"] and not f["high"]) else max(ok, key=lambda x: x[1])
                    word = "lowest" if (f["low"] and not f["high"]) else "highest"
                    lines.append(f"{pick[0]} had the {word} {label} growth from FY{y0} to FY{y1}: {pick[1]:+.2f}%.")
                    lines.append("  " + "; ".join(f"{c} {pct:+.2f}%" for c, pct in sorted(ok, key=lambda x: -x[1])))
                else:
                    lines.append(f"I cannot calculate {label} growth for FY{y0} to FY{y1} from the dataset.")
                lines += [f"  {s}" for _, pct, s in results if pct is None]
            else:
                for c in comp:
                    lines.append(self.change_sentence(c, metric, y0, y1)[0])
        if note:
            lines.append(note)
        return self._finish(lines, comp, metrics, [y1], pre, kind="change")

    # --- trend over several years ---

    def _trend_reply(self, p, companies, metrics, years, pre):
        comp = companies if companies else list(self.companies)
        if not metrics:
            metrics = list(METRIC_COLUMNS)
        ys = sorted(set(years)) if len(set(years)) >= 2 else list(self.years)
        lines = []
        for metric in metrics:
            label = METRIC_LABELS[metric]
            for c in comp:
                parts, prev_y, prev_v = [], None, None
                for y in ys:
                    v, status = self.get_value(c, metric, y)
                    if status != "ok":
                        parts.append(f"FY{y}: not available")
                        prev_y, prev_v = None, None
                        continue
                    text = f"FY{y}: {v:,.0f}"
                    pct = pct_change(v, prev_v) if prev_y == y - 1 else None
                    if pct is not None:
                        text += f" ({pct:+.2f}%)"
                    parts.append(text)
                    prev_y, prev_v = y, v
                lines.append(f"{c} - {label} (USD millions; % = change vs previous year): " + "; ".join(parts))
        return self._finish(lines, comp, metrics, ys, pre, kind="trend")

    # --- all metrics for one company ---

    def _all_metrics_reply(self, p, companies, years, pre):
        if not companies:
            if self.ctx["company"]:
                companies = [self.ctx["company"]]
            else:
                return self._ask_company(p)
        year, ynote = self._pick_year(p, years)
        year_list = years if years else [year]
        lines = []
        for c in companies:
            for y in year_list:
                end = self.fiscal_year_end(c, y)
                header = f"All financial metrics for {c}, FY{y}" + (f" (fiscal year ended {end})" if end else "") + " - USD millions:"
                lines.append(header)
                for metric in METRIC_COLUMNS:
                    v, status = self.get_value(c, metric, y)
                    if status == "ok":
                        lines.append(f"  - {METRIC_LABELS[metric].title()}: {v:,.0f}")
                    elif status == "no_row":
                        lines.append(f"  - {METRIC_LABELS[metric].title()}: no record in the dataset for FY{y}")
                    else:
                        lines.append(f"  - {METRIC_LABELS[metric].title()}: not available (missing value)")
        if ynote:
            lines.append(ynote)
        return self._finish(lines, companies, list(METRIC_COLUMNS), year_list, pre, kind="all")

    # --- data source ---

    def _source_reply(self, companies, years):
        if not companies:
            if self.ctx["company"]:
                companies = [self.ctx["company"]]
            else:
                return ("Which company's data source do you want? For example: "
                        "'What is the source of Tesla's 2025 data?'")
        year = years[-1] if years else self.latest_year
        lines = []
        for c in companies:
            rows = self.df[(self.df["Company"] == c) & (self.df["Fiscal Year"] == year)]
            if rows.empty:
                lines.append(f"The dataset has no record for {c} in FY{year}.")
                continue
            row = rows.iloc[0]
            lines.append(f"Source for {c}, FY{year}:")
            if "Source URL" in rows.columns and not pd.isna(row["Source URL"]):
                for url in str(row["Source URL"]).splitlines():
                    lines.append(f"  URL: {url.strip()}")
            if "Notes" in rows.columns and not pd.isna(row["Notes"]):
                lines.append(f"  Notes: {row['Notes']}")
        self.ctx.update(company=companies[0] if len(companies) == 1 else None, year=year,
                        awaiting=None, pending_text=None)
        return "\n".join(lines)


# --------------------------------------------------------------------------
# 3. COMMAND-LINE INTERFACE
# --------------------------------------------------------------------------

BANNER = (
    "=" * 64 + "\n"
    "  GFC Financial Chatbot  (rule-based prototype, BCG Task 2)\n"
    "  Data: Microsoft, Tesla, Apple | FY2023-FY2025 | USD millions\n"
    "  Type 'help' for examples, 'reset' to clear context, 'exit' to quit.\n"
    + "=" * 64
)

DEMO_QUERIES = [
    "What is the total revenue of Microsoft in 2025?",
    "What is the net income of Apple in 2024?",
    "What are the total assets of Tesla in 2025?",
    "What are the total liabilities of Microsoft in 2025?",
    "What is the operating cash flow of Apple in 2025?",
    "Compare the revenue of Microsoft, Tesla, and Apple in 2025.",
    "Which company generated the highest revenue in 2025?",
    "Which company generated the highest net income in 2025?",
    "Which company generated the highest operating cash flow in 2025?",
    "How has Microsoft's revenue changed from 2024 to 2025?",
    "How has Tesla's net income changed from 2024 to 2025?",
    "Compare the net income of all three companies in 2025.",
    "Show all financial metrics for Tesla in 2025.",
    "Tell me about Microsoft.",
    "Revenue in 2025",
    "what about Tesla?",
    "What is the revenue of Google in 2025?",
    "What is the revenue of Apple in 2022?",
    "What is the weather today?",
    "exit",
]


def run_chat(bot, input_fn=input, output_fn=print):
    """Interactive loop. Many questions per session; 'exit' / 'quit' ends it."""
    output_fn(BANNER)
    while True:
        try:
            user_text = input_fn("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nBot: " + GOODBYE)
            break
        if bot.is_exit(user_text):
            output_fn("\nBot: " + GOODBYE)
            break
        output_fn("\nBot: " + bot.respond(user_text))


def run_demo(bot, output_fn=print):
    """Non-interactive demo: runs the sample questions and prints the answers."""
    for q in DEMO_QUERIES:
        output_fn(f"You: {q}")
        if bot.is_exit(q):
            output_fn("Bot: " + GOODBYE)
            break
        output_fn("Bot: " + bot.respond(q))
        output_fn("-" * 64)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    demo = "--demo" in argv
    argv = [a for a in argv if a != "--demo"]
    csv_path = argv[0] if argv else DEFAULT_CSV
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        df = load_data(csv_path)
    except (FileNotFoundError, ValueError) as err:
        print(f"Error: {err}")
        print("Make sure BCG_Financial_Data.csv is in the same folder as chatbot.py.")
        return 1
    bot = FinancialChatbot(df)
    if demo:
        run_demo(bot)
    else:
        run_chat(bot)
    return 0


if __name__ == "__main__":
    sys.exit(main())

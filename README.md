# GFC Financial Chatbot - Rule-Based Prototype

BCG GenAI Consulting Virtual Experience (Forage) - **Task 2: AI-Powered Financial Chatbot**
Role: **Rule-Based Logic** (foundation layer of the chatbot)

> This is a **simplified rule-based financial chatbot prototype**. It is **not** a generative-AI system and does not use any machine-learning model or external API.

## 1. Project Overview
Global Finance Corp. (GFC) wants a chatbot that helps users understand financial information. This project is the first, rule-based building block: a command-line chatbot that answers questions about **Microsoft, Tesla and Apple** for **FY2023 - FY2025**, using the dataset created in Task 1 (figures from SEC Form 10-K filings, in USD millions).

## 2. Problem Statement
Financial statements are long and hard to scan. Users need quick, correct answers such as "What was Microsoft's revenue in 2025?" or "Which company earned the most?" without opening spreadsheets or filings.

## 3. Project Objective
Build, test and document a Python chatbot that
- reads the Task 1 dataset with Pandas (no hard-coded answers),
- recognises predefined financial questions with `if / elif / else`, string matching and keyword detection,
- calculates year-over-year changes dynamically,
- handles errors honestly (it never invents a number), and
- remembers a little conversation context.

## 4. Technologies Used
Python 3, Pandas, regular expressions (`re`, standard library), `unittest` (standard library). No paid APIs, no API keys, no internet access needed.

## 5. Dataset Description
`BCG_Financial_Data.csv` - 9 rows (3 companies x 3 fiscal years), no missing values, no duplicates.

| Column | Meaning |
|---|---|
| Company, Fiscal Year, Fiscal Year End | Company, fiscal year, fiscal year-end date |
| Total Revenue, Net Income, Total Assets, Total Liabilities, Operating Cash Flow | USD millions |
| Source URL, Notes | SEC filing links and notes, kept from Task 1 |

Important accounting notes (the chatbot repeats them where relevant):
- Tesla's net income is **net income attributable to common stockholders**.
- Apple's revenue is its **Total net sales**.
- Fiscal years end on different dates (Microsoft 30 Jun, Apple late Sep, Tesla 31 Dec), so companies are not compared over identical calendar periods. Accounting definitions are not claimed to be identical across companies.

Dataset provenance: the CSV was produced from the Task 1 workbook `BCG_Financial_Data_Completed.xlsx` (sheet "Financial Data"). All 45 figures were checked against the Task 1 values. The "Source / Notes" column became `Notes`, and `Fiscal Year End` was taken from the "FY ended YYYY-MM-DD" text in those notes. No figure was changed.

## 6. Chatbot Features
- Looks up any metric for any company and year (45 data points)
- Compares companies, finds the highest / lowest, ranks growth
- Year-over-year percentage change with increased / decreased / unchanged wording
- Trends over several years, all metrics for one company and year, data sources
- Conversation context ("Tell me about Microsoft" -> asks for a metric -> "Revenue in 2025")
- Error handling for unknown companies, unavailable years, missing values and unknown questions
- Case-insensitive, extra spaces ignored, suggested follow-up questions, `exit` / `quit`

## 7. Rule-Based Logic Explanation
1. **Normalise** the text (lower-case, remove punctuation and extra spaces).
2. **Detect** companies, metrics and years with keyword / regular-expression matching, and detect the intent (change, compare, highest, lowest, trend, all metrics, source).
3. **Decide** with an `if / elif / else` chain in `respond()` and `_answer_data_query()`.
4. **Retrieve** the value from the Pandas DataFrame (`get_value`) and **calculate** where needed (`pct_change`).
5. **Reply** in plain English with notes and suggested follow-up questions.

The decision chain is deliberately simple so every answer can be traced to a rule and a row of the dataset. See `documentation/chatbot_documentation.md` for details.

## 8. Project Structure
```
BCG_Financial_Chatbot/
|-- chatbot.py                      # the chatbot (run this)
|-- BCG_Financial_Data.csv          # dataset from Task 1
|-- requirements.txt
|-- README.md
|-- test_chatbot.py                 # automated tests (unittest)
|-- documentation/
|   `-- chatbot_documentation.md    # how it works, limitations, sample chats
`-- test_results/
    |-- test_report.txt             # real output of the test run
    `-- sample_interactions.txt     # real output of `python chatbot.py --demo`
```

## 9. Installation
```
pip install -r requirements.txt
```
Tested with Python 3.12 and pandas 2.2.3 and 3.0.6.

## 10. Execution
```
python chatbot.py            # interactive chat (type 'help' for examples, 'exit' to quit)
python chatbot.py --demo     # runs the sample questions automatically
```
Run the command from inside the project folder so the CSV is found (or pass a path: `python chatbot.py path/to/file.csv`).

## 11. Supported Queries
| # | Example question |
|---|---|
| 1 | What is the total revenue of Microsoft in 2025? |
| 2 | What is the net income of Apple in 2024? |
| 3 | What are the total assets of Tesla in 2025? |
| 4 | What are the total liabilities of Microsoft in 2025? |
| 5 | What is the operating cash flow of Apple in 2025? |
| 6 | Compare the revenue of Microsoft, Tesla, and Apple in 2025. |
| 7 | Which company generated the highest revenue in 2025? |
| 8 | Which company generated the highest net income in 2025? |
| 9 | Which company generated the highest operating cash flow in 2025? |
| 10 | How has Microsoft's revenue changed from 2024 to 2025? |
| 11 | How has Tesla's net income changed from 2024 to 2025? |
| 12 | Compare the net income of all three companies in 2025. |
| 13 | Show all financial metrics for Microsoft in 2025. |

Extras: lowest values, "in which year did Microsoft have the highest revenue?", "which company had the highest revenue growth in 2025?", "Show Apple's revenue trend over all years", "What is the source of Tesla's 2025 data?", follow-ups such as "What about Tesla?", and the commands `help`, `reset`, `exit`, `quit`.

## 12. Sample Chatbot Interaction
(Real output from the program.)
```
You: What is the total revenue of Microsoft in 2025?
Bot: Microsoft's total revenue in FY2025 was $281,724 million (about $281.72 billion).
Suggested follow-up questions:
  - How has Microsoft's total revenue changed from 2024 to 2025?
  - Compare the total revenue of Microsoft, Tesla and Apple in 2025.
  - Which company generated the highest total revenue in 2025?

You: How has Tesla's net income changed from 2024 to 2025?
Bot: Tesla's net income decreased by 46.50% from $7,091 million (about $7.09 billion) in FY2024 to $3,794 million (about $3.79 billion) in FY2025 (absolute change -$3,297 million).
Note: Tesla's net income is net income attributable to common stockholders.
Suggested follow-up questions:
  - Compare the net income of Microsoft, Tesla and Apple in 2025.
  - Which company generated the highest net income in 2025?
  - Show all financial metrics for Tesla in 2025.

You: Tell me about Apple.
Bot: Which financial metric would you like to know about Apple? Choose from: total revenue, net income, total assets, total liabilities, operating cash flow (or say 'all'). You can add a year, for example 'revenue in 2025'.

You: Net income in 2024
Bot: Apple's net income in FY2024 was $93,736 million (about $93.74 billion).
Suggested follow-up questions:
  - How has Apple's net income changed from 2023 to 2024?
  - Compare the net income of Microsoft, Tesla and Apple in 2024.
  - Which company generated the highest net income in 2024?

You: What is the revenue of Google in 2025?
Bot: Sorry, I do not have data for Google. My dataset covers only Microsoft, Tesla and Apple for FY2023, FY2024 and FY2025.
Suggested follow-up questions:
  - What is the total revenue of Microsoft in 2025?
  - Compare the net income of Microsoft, Tesla and Apple in 2025.
  - Which company generated the highest operating cash flow in 2025?
```

## 13. Testing
```
python -m unittest -v test_chatbot
```
(`python -m pytest -v test_chatbot.py` also works if pytest is installed.) The suite has 75 tests, including retrieval of every metric, all 45 company/metric/year combinations, comparison, highest/lowest, year-over-year change (checked against the Task 1 growth table), invalid company, unavailable year, unsupported question, missing data, state management and the interactive loop. The output of the run included in this submission is in `test_results/test_report.txt`.

## 14. Limitations
- It recognises **keywords and patterns**, not meaning. Unusual wording, spelling mistakes and questions outside its rules get a polite "unsupported" reply with suggestions.
- Only 3 companies, FY2023-FY2025 and 5 metrics. The data is a fixed snapshot, **not real-time**.
- It reports numbers only; it does not explain causes, forecast, or give investment advice.
- Conversation memory is basic (last company / metric / year and one pending question).
- "Last year" means the most recent year in the dataset (FY2025).
- English, command-line only.
- Comparisons across companies are affected by different fiscal year-ends and accounting definitions (see section 5).

## 15. Conclusion
The prototype shows that a transparent rule-based design, backed by a Pandas dataset, can answer common financial questions correctly and safely. It is the foundation on which the team's NLP (better language understanding), machine-learning, data-integration and UX work can be added.

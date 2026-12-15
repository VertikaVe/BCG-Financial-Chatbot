# GFC Financial Chatbot - Documentation (Functionality and Limitations)

**What this is:** a simplified, rule-based financial chatbot prototype for BCG GenAI Consulting Task 2. It is **not** a fully developed generative-AI system: there is no language model, no machine learning and no external API. Every answer comes from a rule in `chatbot.py` and a row in `BCG_Financial_Data.csv`.

## 1. How the chatbot works
`python chatbot.py` loads the CSV, creates a `FinancialChatbot` object and starts a loop: read a question with `input()`, call `bot.respond(question)`, print the reply, repeat until the user types `exit` or `quit`.

## 2. How financial data is retrieved
- `load_data()` reads the CSV with `pandas.read_csv`, checks the required columns, converts numbers to numeric types (blank cells become `NaN`) and rejects duplicate Company / Year rows.
- `get_value(company, metric, year)` filters the DataFrame for that company and year and returns the value with a status: `ok`, `missing` (empty cell) or `no_row` (not in the dataset).
- The list of companies and years is read from the data itself. No financial figure is typed into the code, so changing the CSV changes the answers.

## 3. How the if-else logic is implemented
1. `respond()` first checks simple commands with an `if / elif / else` chain: exit, reset, help, greeting, "what data do you have".
2. Otherwise `parse()` detects the company, metric and year using keyword matching and regular expressions, plus intent flags (change, trend, highest, lowest, compare, all metrics, source).
3. `_answer_data_query()` runs a second `if / elif / else` chain that picks the answer type: source, year-over-year change, trend, highest / lowest, comparison, all metrics, single lookup, ask a clarifying question, or "unsupported".
4. Each branch calls one function that builds the reply text.

## 4. How user input is processed
`normalize()` lower-cases the text, removes punctuation and extra spaces and removes possessives ("Tesla's" -> "tesla"), so "  WHAT is the Revenue of   MICROSOFT?? " works. Aliases such as MSFT, TSLA and AAPL, year formats such as `2025`, `FY2025` and `fy25`, and words such as sales / profit / cash flow are understood. If a question has no year, the latest year (FY2025) is used and the reply says so.

**State management:** the bot stores the last company, metric and year (`self.ctx`). If it asks a question ("Which financial metric would you like to know about Microsoft?"), the user's short answer is merged with the unfinished question. Follow-ups such as "What about Tesla?" reuse the remembered metric and year. `reset` clears the memory.

## 5. How errors are handled
| Situation | Behaviour |
|---|---|
| Unknown question | "Sorry, I can only provide information on the predefined financial queries..." plus suggested questions |
| Company not in dataset (e.g. Google) | Says it has no data and lists the supported companies; no figures are invented |
| Year not in dataset (e.g. 2022, 2026) | Lists the available years |
| Empty cell or missing row | Says the value is not available (missing data) |
| Missing value in a ranking | The company is excluded from the ranking and the reply says so |
| No previous year (e.g. change in FY2023) | Explains that there is no FY2022 data |
| Zero previous value | Percentage change is not calculated; the absolute change is shown |
| Missing CSV / wrong columns | Clear error message when the program starts |
| Empty input, `Ctrl+C`, end of input | Handled without crashing |

## 6. How calculations are performed
Year-over-year change = ((Current Year Value - Previous Year Value) / Previous Year Value) x 100.
The chatbot says **increased**, **decreased** or **remained unchanged** and also shows the absolute change in USD millions. Values come from the dataset only; the bot never gives reasons for a change because the dataset does not contain reasons. Example: Tesla net income FY2024 7,091 -> FY2025 3,794 gives (3,794 - 7,091) / 7,091 x 100 = -46.50%.

## 7. Supported queries
All 13 required questions plus lowest values, best year for a company, growth ranking, multi-year trends, data sources and follow-up questions. The complete list is in `README.md` and in the bot's `help` command.

## 8. Testing
75 automated `unittest` tests (`python -m unittest -v test_chatbot`). Requirement-to-test mapping:

| Required test | Test(s) in `test_chatbot.py` |
|---|---|
| Revenue / net income / assets / liabilities / operating cash flow retrieval | `test_1_...` to `test_5_...`, `test_all_45_company_metric_year_combinations` |
| Company comparison | `test_6_company_comparison_revenue`, `test_6b_comparison_net_income_all_three` |
| Year-over-year percentage change | `test_7_...`, `test_7b_...`, `test_all_task1_growth_rates_match`, `test_chatbot_reports_every_task1_growth_rate` |
| Highest revenue / operating cash flow | `test_8_highest_revenue`, `test_9_highest_operating_cash_flow` |
| Invalid company | `test_10_invalid_company`, `test_10b_...` |
| Unsupported query | `test_11_unsupported_query` |
| Missing data | `test_12_...`, `test_12b_...`, `test_12c_...`, `test_12d_...` |

The real output of the test run is saved in `test_results/test_report.txt`.

## 9. Sample interactions (real output)
**Comparison and ranking**
```
You: Compare the revenue of Microsoft, Tesla, and Apple in 2025.
Bot: Comparison of total revenue in FY2025 (USD millions):
  1. Apple: $416,161 million (about $416.16 billion)
  2. Microsoft: $281,724 million (about $281.72 billion)
  3. Tesla: $94,827 million (about $94.83 billion)
Note: Apple's revenue is reported as 'Total net sales'.
Note: fiscal years end on different dates (Microsoft 2025-06-30; Tesla 2025-12-31; Apple 2025-09-27), so the figures do not cover identical calendar periods.
Suggested follow-up questions:
  - How has Microsoft's total revenue changed from 2024 to 2025?
  - Which company generated the highest total revenue in 2025?
  - Show all financial metrics for Microsoft in 2025.

You: Which company generated the highest operating cash flow in 2025?
Bot: Microsoft reported the highest operating cash flow in FY2025: $136,162 million (about $136.16 billion).
  Ranking (USD millions): Microsoft (136,162) > Apple (111,482) > Tesla (14,747)
Note: fiscal years end on different dates (Microsoft 2025-06-30; Tesla 2025-12-31; Apple 2025-09-27), so the figures do not cover identical calendar periods.
Suggested follow-up questions:
  - How has Microsoft's operating cash flow changed from 2024 to 2025?
  - Compare the operating cash flow of Microsoft, Tesla and Apple in 2025.
  - Show all financial metrics for Microsoft in 2025.
```
**Conversation context**
```
You: Tell me about Microsoft.
Bot: Which financial metric would you like to know about Microsoft? Choose from: total revenue, net income, total assets, total liabilities, operating cash flow (or say 'all'). You can add a year, for example 'revenue in 2025'.

You: Revenue in 2025
Bot: Microsoft's total revenue in FY2025 was $281,724 million (about $281.72 billion).
Suggested follow-up questions:
  - How has Microsoft's total revenue changed from 2024 to 2025?
  - Compare the total revenue of Microsoft, Tesla and Apple in 2025.
  - Which company generated the highest total revenue in 2025?

You: What about Tesla?
Bot: Tesla's total revenue in FY2025 was $94,827 million (about $94.83 billion).
Suggested follow-up questions:
  - How has Tesla's total revenue changed from 2024 to 2025?
  - Compare the total revenue of Microsoft, Tesla and Apple in 2025.
  - Which company generated the highest total revenue in 2025?
```
**All metrics, unavailable year, unsupported question**
```
You: Show all financial metrics for Tesla in 2025.
Bot: All financial metrics for Tesla, FY2025 (fiscal year ended 2025-12-31) - USD millions:
  - Total Revenue: 94,827
  - Net Income: 3,794
  - Total Assets: 137,806
  - Total Liabilities: 54,941
  - Operating Cash Flow: 14,747
Note: Tesla's net income is net income attributable to common stockholders.
Suggested follow-up questions:
  - What is the total revenue of Tesla in 2025?
  - Show Tesla's net income trend over all years.
  - Which company generated the highest revenue in 2025?

You: What is the revenue of Apple in 2022?
Bot: Sorry, FY2022 is not available in my dataset. I only have data for FY2023, FY2024 and FY2025.

You: What is the weather today?
Bot: Sorry, I can only provide information on the predefined financial queries (revenue, net income, assets, liabilities, operating cash flow, comparisons, rankings and year-over-year changes).
Suggested follow-up questions:
  - What is the total revenue of Microsoft in 2025?
  - Compare the net income of Microsoft, Tesla and Apple in 2025.
  - Which company generated the highest operating cash flow in 2025?
```
More examples: `test_results/sample_interactions.txt`.

## 10. What the prototype cannot do
- Understand free-form language, synonyms outside its keyword lists, or spelling mistakes (that is the NLP team's role in the wider project).
- Learn from conversations or give more complex responses (machine-learning team).
- Use data beyond the 3 companies, 3 fiscal years and 5 metrics, or real-time data (data-integration team).
- Provide a graphical interface (UX team).
- Explain why a number changed, forecast the future or give investment advice.
- Treat the companies' accounting definitions as identical: Tesla's net income is attributable to common stockholders, Apple's revenue is "Total net sales", and fiscal year-ends differ.

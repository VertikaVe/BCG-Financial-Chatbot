"""
Automated tests for the GFC rule-based financial chatbot (chatbot.py).

Run with:      python -m unittest -v test_chatbot
or (pytest):   python -m pytest -v test_chatbot.py

The EXPECTED_* tables below are an independent copy of the figures from the
Task 1 analysis (SEC 10-K data, USD millions). The tests compare the chatbot's
answers with them, so a wrong lookup or wrong calculation will be caught.
"""

import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import chatbot
from chatbot import FinancialChatbot, fmt_money, load_data, pct_change

CSV_PATH = Path(__file__).resolve().parent / "BCG_Financial_Data.csv"

COLS = ["Total Revenue", "Net Income", "Total Assets", "Total Liabilities", "Operating Cash Flow"]
EXPECTED = {
    ("Microsoft", 2023): (211915, 72361, 411976, 205753, 87582),
    ("Microsoft", 2024): (245122, 88136, 512163, 243686, 118548),
    ("Microsoft", 2025): (281724, 101832, 619003, 275524, 136162),
    ("Tesla", 2023): (96773, 14997, 106618, 43009, 13256),
    ("Tesla", 2024): (97690, 7091, 122070, 48390, 14923),
    ("Tesla", 2025): (94827, 3794, 137806, 54941, 14747),
    ("Apple", 2023): (383285, 96995, 352583, 290437, 110543),
    ("Apple", 2024): (391035, 93736, 364980, 308030, 118254),
    ("Apple", 2025): (416161, 112010, 359241, 285508, 111482),
}
# FY2024 and FY2025 year-over-year growth (%), revenue and net income (Task 1 results)
EXPECTED_GROWTH = {
    ("Apple", "Total Revenue", 2024): 2.02, ("Apple", "Total Revenue", 2025): 6.43,
    ("Apple", "Net Income", 2024): -3.36, ("Apple", "Net Income", 2025): 19.50,
    ("Microsoft", "Total Revenue", 2024): 15.67, ("Microsoft", "Total Revenue", 2025): 14.93,
    ("Microsoft", "Net Income", 2024): 21.80, ("Microsoft", "Net Income", 2025): 15.54,
    ("Tesla", "Total Revenue", 2024): 0.95, ("Tesla", "Total Revenue", 2025): -2.93,
    ("Tesla", "Net Income", 2024): -52.72, ("Tesla", "Net Income", 2025): -46.50,
}


def num(value):
    """Number as it appears in chatbot replies, e.g. 281724 -> '281,724'."""
    return f"{value:,.0f}"


def make_df(rows):
    """Build a small DataFrame for tests that need special data (missing / zero values)."""
    return pd.DataFrame(rows, columns=["Company", "Fiscal Year"] + COLS)


class ChatbotTestCase(unittest.TestCase):
    """Base class: loads the real CSV and gives every test a fresh chatbot."""

    @classmethod
    def setUpClass(cls):
        cls.df = load_data(CSV_PATH)

    def setUp(self):
        self.bot = FinancialChatbot(self.df.copy())

    def ask(self, text):
        return self.bot.respond(text)


class TestDataLoading(ChatbotTestCase):
    def test_csv_readable_and_shape(self):
        self.assertEqual(len(self.df), 9)
        for col in ["Company", "Fiscal Year", "Fiscal Year End", "Source URL", "Notes"] + COLS:
            self.assertIn(col, self.df.columns)

    def test_no_missing_values_or_duplicates(self):
        self.assertEqual(int(self.df.isna().sum().sum()), 0)
        self.assertFalse(self.df.duplicated(["Company", "Fiscal Year"]).any())

    def test_every_figure_matches_task1_values(self):
        for (company, year), values in EXPECTED.items():
            for col, expected in zip(COLS, values):
                got, status = self.bot.get_value(company, col, year)
                self.assertEqual(status, "ok")
                self.assertEqual(got, expected, f"{company} {year} {col}")

    def test_missing_file_gives_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            load_data(Path(tempfile.gettempdir()) / "this_file_does_not_exist.csv")

    def test_missing_column_gives_clear_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.csv"
            p.write_text("Company,Fiscal Year\nApple,2025\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_data(p)


class TestRetrieval(ChatbotTestCase):
    """Tests 1-5: retrieve each metric."""

    def test_1_revenue_retrieval(self):
        r = self.ask("What is the total revenue of Microsoft in 2025?")
        self.assertIn("Microsoft's total revenue in FY2025 was", r)
        self.assertIn("$281,724 million", r)

    def test_2_net_income_retrieval(self):
        r = self.ask("What is the net income of Apple in 2024?")
        self.assertIn("Apple's net income in FY2024 was", r)
        self.assertIn("$93,736 million", r)

    def test_3_assets_retrieval(self):
        r = self.ask("What are the total assets of Tesla in 2025?")
        self.assertIn("Tesla's total assets in FY2025 were", r)
        self.assertIn("$137,806 million", r)

    def test_4_liabilities_retrieval(self):
        r = self.ask("What are the total liabilities of Microsoft in 2025?")
        self.assertIn("$275,524 million", r)

    def test_5_operating_cash_flow_retrieval(self):
        r = self.ask("What is the operating cash flow of Apple in 2025?")
        self.assertIn("$111,482 million", r)

    def test_all_45_company_metric_year_combinations(self):
        """Every combination returns exactly the dataset value (nothing invented)."""
        phrases = {
            "Total Revenue": "revenue", "Net Income": "net income", "Total Assets": "total assets",
            "Total Liabilities": "total liabilities", "Operating Cash Flow": "operating cash flow",
        }
        for (company, year), values in EXPECTED.items():
            for col, expected in zip(COLS, values):
                with self.subTest(company=company, year=year, metric=col):
                    reply = self.ask(f"What is the {phrases[col]} of {company} in {year}?")
                    self.assertIn(f"${num(expected)} million", reply)

    def test_multiple_metrics_in_one_question(self):
        r = self.ask("revenue and net income of Microsoft in 2025")
        self.assertIn("$281,724 million", r)
        self.assertIn("$101,832 million", r)

    def test_all_metrics_for_company_and_year(self):
        r = self.ask("Show all financial metrics for Microsoft in 2025")
        for value in EXPECTED[("Microsoft", 2025)]:
            self.assertIn(num(value), r)

    def test_source_question_returns_url_from_dataset(self):
        r = self.ask("What is the source of Tesla's 2025 data?")
        self.assertIn("sec.gov", r)
        self.assertIn("tsla-20251231", r)


class TestComparisonAndRanking(ChatbotTestCase):
    def test_6_company_comparison_revenue(self):
        r = self.ask("Compare the revenue of Microsoft, Tesla, and Apple in 2025.")
        for company in ("Microsoft", "Tesla", "Apple"):
            self.assertIn(company, r)
        self.assertLess(r.index("Apple:"), r.index("Microsoft:"))      # highest first
        self.assertLess(r.index("Microsoft:"), r.index("Tesla:"))
        self.assertIn("$416,161 million", r)

    def test_6b_comparison_net_income_all_three(self):
        r = self.ask("Compare the net income of all three companies in 2025.")
        for value in (112010, 101832, 3794):
            self.assertIn(num(value), r)

    def test_8_highest_revenue(self):
        r = self.ask("Which company generated the highest revenue in 2025?")
        self.assertIn("Apple reported the highest total revenue in FY2025", r)
        self.assertIn("416,161", r)

    def test_8b_highest_net_income(self):
        r = self.ask("Which company generated the highest net income in 2025?")
        self.assertIn("Apple reported the highest net income", r)

    def test_9_highest_operating_cash_flow(self):
        r = self.ask("Which company generated the highest operating cash flow in 2025?")
        self.assertIn("Microsoft reported the highest operating cash flow in FY2025", r)
        self.assertIn("136,162", r)

    def test_lowest_revenue(self):
        r = self.ask("Which company had the lowest revenue in 2025?")
        self.assertIn("Tesla reported the lowest total revenue", r)

    def test_best_year_for_one_company(self):
        r = self.ask("In which year did Microsoft have the highest revenue?")
        self.assertIn("FY2025", r)

    def test_fiscal_year_end_note_on_comparisons(self):
        r = self.ask("Compare the revenue of Microsoft, Tesla, and Apple in 2025.")
        self.assertIn("fiscal years end on different dates", r)

    def test_tesla_net_income_definition_note(self):
        r = self.ask("Compare the net income of all three companies in 2025.")
        self.assertIn("attributable to common stockholders", r)


class TestYearOverYear(ChatbotTestCase):
    """Test 7: year-over-year percentage change."""

    def test_7_pct_change_formula(self):
        self.assertAlmostEqual(pct_change(110, 100), 10.0)
        self.assertAlmostEqual(pct_change(90, 100), -10.0)
        self.assertEqual(pct_change(100, 100), 0.0)

    def test_pct_change_zero_denominator_is_safe(self):
        self.assertIsNone(pct_change(50, 0))

    def test_pct_change_missing_inputs_are_safe(self):
        self.assertIsNone(pct_change(None, 100))
        self.assertIsNone(pct_change(100, None))
        self.assertIsNone(pct_change(float("nan"), 100))

    def test_7_microsoft_revenue_change(self):
        r = self.ask("How has Microsoft's revenue changed from 2024 to 2025?")
        self.assertIn("increased by 14.93%", r)
        self.assertIn("+$36,602 million", r)

    def test_7b_tesla_net_income_change(self):
        r = self.ask("How has Tesla's net income changed from 2024 to 2025?")
        self.assertIn("decreased by 46.50%", r)
        self.assertIn("-$3,297 million", r)

    def test_all_task1_growth_rates_match(self):
        for (company, col, year), expected in EXPECTED_GROWTH.items():
            cur = EXPECTED[(company, year)][COLS.index(col)]
            prev = EXPECTED[(company, year - 1)][COLS.index(col)]
            self.assertAlmostEqual(round(pct_change(cur, prev), 2), expected, places=2,
                                   msg=f"{company} {col} FY{year}")

    def test_chatbot_reports_every_task1_growth_rate(self):
        names = {"Total Revenue": "revenue", "Net Income": "net income"}
        for (company, col, year), expected in EXPECTED_GROWTH.items():
            with self.subTest(company=company, metric=col, year=year):
                r = self.ask(f"How has {company}'s {names[col]} changed from {year - 1} to {year}?")
                word = "increased" if expected > 0 else "decreased"
                self.assertIn(f"{word} by {abs(expected):.2f}%", r)

    def test_change_without_years_uses_latest_two_years(self):
        r = self.ask("How has Microsoft's net income changed over the last year?")
        self.assertIn("FY2024", r)
        self.assertIn("FY2025", r)
        self.assertIn("15.54%", r)

    def test_change_with_no_company_covers_all_companies(self):
        r = self.ask("How has net income changed over the last year?")
        for company in ("Microsoft", "Tesla", "Apple"):
            self.assertIn(company, r)

    def test_highest_growth(self):
        r = self.ask("Which company had the highest revenue growth in 2025?")
        self.assertIn("Microsoft had the highest total revenue growth", r)
        self.assertIn("+14.93%", r)

    def test_no_prior_year_is_handled(self):
        r = self.ask("How has Microsoft's revenue changed in 2023?")
        self.assertIn("no FY2022 data", r)

    def test_unchanged_value_is_reported_as_unchanged(self):
        df = make_df([["A", 2024, 100, 10, 10, 10, 10], ["A", 2025, 100, 10, 10, 10, 10]])
        bot = FinancialChatbot(df)
        r = bot.respond("How has A's revenue changed from 2024 to 2025?")
        self.assertIn("remained unchanged", r)

    def test_increase_and_decrease_wording(self):
        df = make_df([["A", 2024, 100, 10, 10, 10, 10], ["A", 2025, 150, 5, 10, 10, 10]])
        bot = FinancialChatbot(df)
        self.assertIn("increased by 50.00%", bot.respond("How has A's revenue changed from 2024 to 2025?"))
        self.assertIn("decreased by 50.00%", bot.respond("How has A's net income changed from 2024 to 2025?"))

    def test_zero_denominator_in_chatbot(self):
        df = make_df([["A", 2024, 0, 10, 10, 10, 10], ["A", 2025, 150, 10, 10, 10, 10]])
        r = FinancialChatbot(df).respond("How has A's revenue changed from 2024 to 2025?")
        self.assertIn("cannot be calculated because the FY2024 value is zero", r)
        self.assertNotIn("inf", r.lower().replace("information", ""))

    def test_trend_over_all_years(self):
        r = self.ask("Show Apple's revenue trend over all years")
        for year in (2023, 2024, 2025):
            self.assertIn(f"FY{year}", r)
        self.assertIn("+2.02%", r)
        self.assertIn("+6.43%", r)


class TestRangesAndPrompts(ChatbotTestCase):
    def test_from_to_range_includes_middle_year(self):
        r = self.ask("microsoft revenue from 2023 to 2025")
        self.assertIn("FY2024: 245,122", r)

    def test_compare_without_anything_asks_for_metric_politely(self):
        r = self.ask("compare")
        self.assertIn("Which financial metric would you like?", r)
        self.assertNotIn("them", r)

    def test_company_only_non_financial_question_is_unsupported(self):
        self.assertIn("Sorry, I can only provide information", self.ask("Who is the CEO of Apple?"))


class TestErrorHandling(ChatbotTestCase):
    def test_10_invalid_company(self):
        r = self.ask("What is the revenue of Google in 2025?")
        self.assertIn("do not have data for Google", r)
        self.assertIn("Microsoft, Tesla and Apple", r)
        self.assertNotIn("$", r.split("Suggested")[0])               # no figures invented

    def test_10b_invalid_company_lowercase_and_unknown_name(self):
        self.assertIn("do not have data for", self.ask("net income of amazon in 2024"))
        self.assertIn("do not have data for", self.ask("What is the revenue of Zomato in 2025?"))

    def test_unsupported_company_mixed_with_supported(self):
        r = self.ask("Compare the revenue of Microsoft and Google in 2025")
        self.assertIn("no data for Google", r)
        self.assertIn("$281,724 million", r)

    def test_unavailable_year(self):
        for year in (2022, 2026):
            r = self.ask(f"What is the revenue of Apple in {year}?")
            self.assertIn(f"FY{year} is not available", r)
            self.assertIn("FY2023, FY2024 and FY2025", r)

    def test_11_unsupported_query(self):
        for q in ("What is the weather today?", "asdf qwerty", "Who is the CEO of Apple?"):
            with self.subTest(q=q):
                r = self.ask(q)
                self.assertIn("Sorry, I can only provide information on the predefined financial queries", r)
                self.assertIn("Suggested follow-up questions", r)

    def test_empty_and_symbol_only_input(self):
        self.assertIn("Please type a question", self.ask("   "))
        self.assertIn("predefined", self.ask("???"))
        self.assertIn("predefined", self.ask("!!!"))

    def test_12_missing_value_in_a_cell(self):
        df = make_df([["Tesla", 2025, 94827, 3794, float("nan"), 54941, 14747]])
        r = FinancialChatbot(df).respond("What are the total assets of Tesla in 2025?")
        self.assertIn("no value for Tesla's total assets in FY2025", r)
        self.assertNotIn("$", r.split("Suggested")[0])

    def test_12b_missing_row(self):
        df = make_df([["Tesla", 2025, 1, 1, 1, 1, 1], ["Apple", 2024, 1, 1, 1, 1, 1]])
        r = FinancialChatbot(df).respond("What is the revenue of Apple in 2025?")
        self.assertIn("no record for Apple in FY2025", r)

    def test_12c_ranking_skips_missing_values_and_says_so(self):
        df = make_df([
            ["A", 2025, 500, 1, 1, 1, 1],
            ["B", 2025, float("nan"), 1, 1, 1, 1],
            ["C", 2025, 300, 1, 1, 1, 1],
        ])
        r = FinancialChatbot(df).respond("Which company generated the highest revenue in 2025?")
        self.assertIn("A reported the highest total revenue", r)
        self.assertIn("no value for B", r)

    def test_12d_change_with_missing_previous_year(self):
        df = make_df([["A", 2024, float("nan"), 1, 1, 1, 1], ["A", 2025, 100, 1, 1, 1, 1]])
        r = FinancialChatbot(df).respond("How has A's revenue changed from 2024 to 2025?")
        self.assertIn("cannot calculate the change", r)
        self.assertIn("FY2024", r)

    def test_all_metrics_with_missing_cell(self):
        df = make_df([["A", 2025, 100, float("nan"), 1, 1, 1]])
        r = FinancialChatbot(df).respond("Show all financial metrics for A in 2025")
        self.assertIn("Net Income: not available (missing value)", r)

    def test_replies_are_plain_ascii(self):
        """Replies must print safely on any console (e.g. Windows)."""
        for q in chatbot.DEMO_QUERIES + ["help", "source of apple 2024"]:
            with self.subTest(q=q):
                self.bot.respond(q).encode("ascii")


class TestInputHandling(ChatbotTestCase):
    def test_capitalisation_and_extra_spaces(self):
        normal = self.ask("What is the total revenue of Microsoft in 2025?")
        messy = FinancialChatbot(self.df.copy()).respond("   WHAT   is THE total   REVENUE of    microsoft   IN 2025 ???  ")
        self.assertEqual(normal, messy)

    def test_different_phrasings_and_fy_formats(self):
        for q in ("microsoft revenue 2025", "Revenue of MSFT FY2025", "microsoft's revenue in fy25",
                  "How much sales did Microsoft make in 2025?"):
            with self.subTest(q=q):
                self.assertIn("$281,724 million", self.ask(q))

    def test_help_command(self):
        for q in ("help", "HELP", "?"):
            self.assertIn("Examples you can type", self.ask(q))

    def test_greeting(self):
        self.assertIn("Hello", self.ask("Hi"))

    def test_list_what_is_available(self):
        r = self.ask("Which companies do you have?")
        self.assertIn("Microsoft, Tesla, Apple", r)

    def test_follow_up_suggestions_are_present(self):
        r = self.ask("What is the total revenue of Microsoft in 2025?")
        self.assertIn("Suggested follow-up questions", r)

    def test_exit_and_quit_detection(self):
        for word in ("exit", "QUIT", " Exit ", "bye"):
            self.assertTrue(self.bot.is_exit(word))
        self.assertFalse(self.bot.is_exit("What is the revenue of Apple?"))


class TestStateManagement(ChatbotTestCase):
    def test_company_first_then_metric(self):
        r1 = self.ask("Tell me about Microsoft.")
        self.assertIn("Which financial metric would you like to know about Microsoft?", r1)
        r2 = self.ask("Revenue in 2025.")
        self.assertIn("Microsoft's total revenue in FY2025 was $281,724 million", r2)

    def test_company_first_then_all(self):
        self.ask("Tell me about Tesla")
        r = self.ask("all")
        self.assertIn("All financial metrics for Tesla", r)

    def test_year_only_answer_keeps_asking_for_metric(self):
        self.ask("Tell me about Apple")
        r = self.ask("2024")
        self.assertIn("Which financial metric", r)
        r = self.ask("net income")
        self.assertIn("Apple's net income in FY2024 was $93,736 million", r)

    def test_follow_up_what_about_another_company(self):
        self.ask("What is the total revenue of Microsoft in 2025?")
        r = self.ask("What about Tesla?")
        self.assertIn("Tesla's total revenue in FY2025 was $94,827 million", r)

    def test_follow_up_other_year(self):
        self.ask("What is the net income of Apple in 2024?")
        r = self.ask("and in 2025?")
        self.assertIn("Apple's net income in FY2025 was $112,010 million", r)

    def test_follow_up_other_metric_uses_remembered_company(self):
        self.ask("What is the total revenue of Microsoft in 2025?")
        r = self.ask("net income in 2024")
        self.assertIn("Microsoft's net income in FY2024 was $88,136 million", r)

    def test_new_question_overrides_pending_question(self):
        self.ask("Tell me about Microsoft")
        r = self.ask("Which company generated the highest revenue in 2025?")
        self.assertIn("Apple reported the highest total revenue", r)

    def test_reset_clears_context(self):
        self.ask("What is the total revenue of Microsoft in 2025?")
        self.ask("reset")
        r = self.ask("and in 2024?")
        self.assertNotIn("Microsoft", r.split("Suggested")[0])

    def test_metric_without_company_shows_all_companies(self):
        r = self.ask("What is the total revenue in 2025?")
        for company in ("Microsoft", "Tesla", "Apple"):
            self.assertIn(company, r)


class TestInteractiveLoop(ChatbotTestCase):
    def run_session(self, inputs):
        feed = iter(inputs)
        out = []
        chatbot.run_chat(self.bot, input_fn=lambda prompt="": next(feed), output_fn=out.append)
        return "\n".join(out)

    def test_multiple_questions_then_quit(self):
        out = self.run_session([
            "What is the total revenue of Microsoft in 2025?",
            "  what is the NET INCOME of apple in 2024 ",
            "quit",
            "this line must never be read",
        ])
        self.assertIn("$281,724 million", out)
        self.assertIn("$93,736 million", out)
        self.assertIn("Goodbye", out)

    def test_exit_command_ends_session(self):
        out = self.run_session(["exit"])
        self.assertIn("Goodbye", out)

    def test_end_of_input_ends_session_cleanly(self):
        def raising_input(prompt=""):
            raise EOFError
        out = []
        chatbot.run_chat(self.bot, input_fn=raising_input, output_fn=out.append)
        self.assertIn("Goodbye", "\n".join(out))

    def test_main_runs_demo_mode(self):
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = chatbot.main(["--demo"])
        self.assertEqual(code, 0)
        self.assertIn("$281,724 million", buf.getvalue())

    def test_main_reports_missing_dataset(self):
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = chatbot.main([str(Path(tempfile.gettempdir()) / "no_such_file.csv")])
        self.assertEqual(code, 1)
        self.assertIn("Error", buf.getvalue())


class TestFormatting(unittest.TestCase):
    def test_fmt_money(self):
        self.assertEqual(fmt_money(281724), "$281,724 million (about $281.72 billion)")
        self.assertEqual(fmt_money(-1500), "-$1,500 million (about -$1.50 billion)")


if __name__ == "__main__":
    unittest.main(verbosity=2)

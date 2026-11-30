"""Curated Indian-market reference knowledge for the RAG index (doc_type="knowledge").

Short, factual notes on how the Indian equity market works (NSE and BSE), Indian tax rules for
investors, and the financial ratios the dashboard uses, each with the official source it comes
from. They let the agent explain concepts from a retrievable source instead of from memory.
Rules change: each note states the rule as published by the cited authority.
"""
from __future__ import annotations

KNOWLEDGE = [
    ("NSE and BSE: India's two stock exchanges",
     "India has two national stock exchanges for equities: the National Stock Exchange (NSE) and BSE (formerly the "
     "Bombay Stock Exchange, founded in 1875 and the oldest in Asia). Most large companies are listed on both, under an "
     "NSE symbol (e.g. RELIANCE) and a six-digit BSE scrip code (e.g. 500325); the ISIN identifies the same share on "
     "both. Many small companies are listed only on BSE. NSE's headline index is the NIFTY 50 (50 large companies); "
     "BSE's is the SENSEX (30 large companies). Both exchanges are regulated by SEBI.", "NSE; BSE; SEBI"),
    ("Trading hours and settlement (T+1)",
     "Indian equity markets trade Monday to Friday. The pre-open session runs 9:00-9:15 am IST and normal trading "
     "9:15 am-3:30 pm IST on both NSE and BSE. Equity trades settle on T+1: shares bought today reach the demat account "
     "on the next trading day, which is why a broker shows a fresh delivery purchase under 'positions' on the day of "
     "purchase and under 'holdings' after settlement. SEBI completed the move to T+1 in January 2023.", "SEBI; NSE; BSE"),
    ("Capital gains tax on listed shares",
     "For listed equity shares on which STT is paid, gains on shares held for 12 months or less are short-term capital "
     "gains taxed at 20% (Section 111A), and gains on shares held for more than 12 months are long-term capital gains "
     "taxed at 12.5% on the amount above Rs 1.25 lakh in a financial year (Section 112A). These rates apply to transfers "
     "on or after 23 July 2024 (Finance (No. 2) Act, 2024). The gain is sale value minus purchase cost and brokerage; STT is "
     "not deductible when computing these gains (Section 48). Short-term losses can be set off against short- or "
     "long-term gains, long-term losses only against long-term gains, and unused losses can be carried forward for "
     "eight years.",
     "Income-tax Act, 1961 as amended by the Finance (No. 2) Act, 2024"),
    ("Tax on dividends and buybacks",
     "Dividends are taxed in the investor's hands at the investor's income-tax slab rate; the company deducts TDS when "
     "dividends from it exceed the threshold in a year. From 1 October 2024 the amount received in a share buyback is "
     "taxed as a dividend in the shareholder's hands, and the cost of the shares becomes a capital loss.",
     "Income-tax Act, 1961; Finance (No. 2) Act, 2024"),
    ("Securities Transaction Tax and trading costs",
     "Securities Transaction Tax (STT) is charged on equity trades in India. For delivery trades it is 0.1% on both "
     "the buy and the sell value. Other costs are exchange transaction charges, SEBI turnover fees, stamp duty on the "
     "buy side, GST on brokerage and charges, and depository (DP) charges when shares are sold from the demat account.",
     "Finance Act (STT); SEBI; NSE; BSE"),
    ("Circuit limits (price bands)",
     "To curb extreme moves, the exchanges set daily price bands of 2%, 5%, 10% or 20% for stocks that are not in the "
     "derivatives segment; a stock 'hits the upper/lower circuit' when it reaches that limit. Stocks with futures and "
     "options have dynamic bands instead. Market-wide index circuit breakers halt trading if the NIFTY 50 or SENSEX "
     "moves 10%, 15% or 20% in a day.", "SEBI; NSE; BSE"),
    ("NSE series and BSE groups",
     "On NSE, 'EQ' is the normal rolling-settlement series where intraday trading is allowed; 'BE' is trade-for-trade "
     "(every trade must be settled by delivery, no intraday), used for surveillance; 'BZ' is for companies that have not "
     "complied with listing rules; 'SM'/'ST' are SME platform series. On BSE, scrips are grouped as A (most liquid large "
     "companies), B, T (trade-for-trade), X, XT, Z (companies that have not complied with listing requirements) and "
     "others. A stock in BE, T or Z warrants extra caution.", "NSE; BSE"),
    ("ASM and GSM surveillance",
     "The exchanges place stocks with unusual price or volume moves under the Additional Surveillance Measure (ASM) "
     "framework, and companies with weak fundamentals under the Graded Surveillance Measure (GSM). These can impose "
     "100% margins, trade-for-trade settlement or limits on trading frequency. Being on such a list is a warning sign, "
     "not a recommendation.", "NSE; BSE; SEBI"),
    ("Results deadlines and disclosures (SEBI LODR)",
     "Under SEBI's Listing Obligations and Disclosure Requirements (LODR) Regulations, 2015, listed companies must "
     "publish quarterly results within 45 days of the end of each quarter, and annual audited results within 60 days of "
     "the end of the financial year (Regulation 33). Material events such as orders, acquisitions, defaults or "
     "management changes must be disclosed to the exchanges promptly (Regulation 30). These filings appear on NSE and "
     "BSE as corporate announcements.", "SEBI (LODR) Regulations, 2015"),
    ("Retail F&O losses",
     "SEBI's September 2024 study found that 93% of more than one crore individual traders in equity futures and "
     "options lost money between FY22 and FY24, with aggregate losses exceeding Rs 1.8 lakh crore. Long-term investing "
     "in diversified holdings carries very different risk from leveraged derivatives trading.", "SEBI (2024)"),
    ("Demat accounts and depositories",
     "Shares in India are held electronically in a demat account at one of two depositories, NSDL or CDSL, opened "
     "through a depository participant such as a broker. The same demat holding can be sold on either NSE or BSE.",
     "SEBI; NSDL; CDSL"),
    ("Price-to-earnings ratio (P/E)",
     "P/E = share price / earnings per share over the last 12 months. It says how many rupees investors pay for one "
     "rupee of yearly profit. A P/E far above its industry peers can mean high growth expectations or overvaluation; "
     "a negative or missing P/E means the company made a loss. Compare P/E only within the same industry.",
     "Standard definition; dashboard method"),
    ("Price-to-book ratio (P/B)",
     "P/B = share price / book value per share (net worth per share). It is most meaningful for banks and other "
     "asset-heavy companies. A P/B below 1 means the market values the company below its accounting net worth, often "
     "because investors doubt the quality of its assets.", "Standard definition"),
    ("Return on equity (ROE)",
     "ROE = net profit / shareholders' equity. It measures how much profit the company earns on the owners' money. "
     "An ROE consistently above about 15% is usually considered strong for Indian companies; a high ROE driven by "
     "heavy debt is less attractive.", "Standard definition; dashboard method"),
    ("Debt-to-equity ratio",
     "Debt-to-equity = total borrowings / shareholders' equity. A ratio below 0.5 indicates low leverage; above 1-2 "
     "means the company depends heavily on borrowed money, which raises risk when interest rates rise or profits "
     "fall. The ratio is not meaningful for banks, whose business is borrowing and lending.", "Standard definition"),
    ("Bank metrics: NPA, NIM, CASA, capital adequacy",
     "For banks, gross NPA (non-performing assets) is the share of loans on which interest or principal is overdue for "
     "more than 90 days; net NPA deducts provisions already made. Net interest margin (NIM) is the interest earned "
     "minus interest paid, as a share of assets. CASA is the share of low-cost current and savings deposits. The "
     "capital adequacy ratio (CRAR) measures capital against risk-weighted assets and must stay above RBI's minimum.",
     "Reserve Bank of India definitions"),
    ("Volatility, drawdown and beta",
     "Annualised volatility is the standard deviation of daily returns scaled to a year; ±40% means the price typically "
     "swings about 40% over a year. Maximum drawdown is the largest fall from a peak to a later low. Beta measures how "
     "much a stock moves with the market index (beta 1.5 = moves 1.5 times the NIFTY on average).",
     "Standard definitions; dashboard method"),
    ("Sharpe ratio",
     "Sharpe ratio = (portfolio return - risk-free return) / volatility (Sharpe, 1966). It is the return earned per unit "
     "of risk; a higher Sharpe ratio means better risk-adjusted performance.", "Sharpe (1966)"),
    ("Tax-free bonds and yield to maturity",
     "Tax-free bonds issued by public-sector entities such as NHAI, IRFC, PFC, REC and HUDCO pay interest that is exempt "
     "from income tax under Section 10(15)(iv)(h); they trade on NSE and BSE. Yield to maturity (YTM) is the annual "
     "return if the bond is bought at today's price and held to maturity. The tax-equivalent yield = YTM / (1 - tax "
     "slab) shows what a taxable investment would have to pay to match it.", "Income-tax Act, 1961; Fabozzi (2007)"),
    ("Stock splits, bonus issues and record dates",
     "A stock split divides each share into several (e.g. Rs 10 face value into two Rs 5 shares) and a bonus issue "
     "gives free extra shares; neither changes the value of a holding, only the number of shares and the price per "
     "share. The record date decides which shareholders are entitled to a dividend, bonus or split; the ex-date is "
     "when the share starts trading without that entitlement.", "SEBI; NSE; BSE"),
    ("Promoter holding and pledges",
     "Promoters are the founders or controlling shareholders. Companies disclose shareholding patterns every quarter. "
     "A high share of promoter shares pledged with lenders is a risk: if the price falls, lenders may sell the pledged "
     "shares, pushing the price down further.", "SEBI (SAST) Regulations; quarterly shareholding disclosures"),
    ("How this dashboard decides (dual-key rule)",
     "The dashboard gives every stock two independent assessments. The scorecard is a transparent rule-based score "
     "out of 100: sentiment 40%, business health 20%, price vs value 15%, risk 15%, price trend 10%; 62 or more is BUY "
     "and below 45 is SELL. The AI analyst reads the same numbered evidence plus peer and bond alternatives and gives "
     "its own call, citing evidence. The final decision is BUY or SELL only when both agree; otherwise it is HOLD, "
     "leaning towards the other view.", "Dashboard method"),
    ("How sentiment is measured here (finance-specialist models)",
     "Each text type is scored by the finance model trained on that kind of text: news headlines and price statements "
     "by ProsusAI/finbert (financial news), company filings, results and analyst views by yiyanghkust/finbert-tone "
     "(10-K filings, earnings calls, analyst reports), and retail-investor posts by FinTwitBERT (finance tweets). Each "
     "score is P(positive) - P(negative), from -1 to +1, and sources are fused with fixed weights.", "Dashboard method"),
    ("Grounding and fact-checking",
     "Every number the AI writes is checked against the data it was given, with units: a percentage only matches a "
     "percentage and rupee amounts are compared in rupees, so '₹145 crore' cannot match ₹145. Numbers that cannot be "
     "traced are flagged under the answer.", "Dashboard method"),
]


def documents() -> list[dict]:
    return [{"text": text, "title": title, "symbol": None, "doc_type": "knowledge", "source": src, "date": None}
            for title, text, src in KNOWLEDGE]

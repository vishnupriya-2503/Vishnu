"""
Northbridge Bank - Credit Risk Natural-Language Query Engine (Streamlit app)

Converted from: Learner_Notebook_Project_3_Credit_Risk_Query_Engine.ipynb

Pipeline (unchanged from the notebook):
    classify_intent -> (verified template | generate_query) -> validate_query
    -> (retry_generation once, generated track only) -> execute_query
    -> generate_response, or escalate to a human analyst.

Files expected next to this app.py:
    credit_risk_portfolio.db   (required, opened read-only)
    test_queries.csv           (optional, used for example questions + evaluation tab)
    config.json                (optional fallback for credentials, see load_openai_credentials)
"""

import json
import os
import re
import sqlite3
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import sqlparse
import streamlit as st
from langchain_openai import ChatOpenAI

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "credit_risk_portfolio.db"
TEST_QUERIES_PATH = BASE_DIR / "test_queries.csv"
CONFIG_PATH = BASE_DIR / "config.json"
AUDIT_LOG_PATH = BASE_DIR / "audit_log.jsonl"

EXAMPLE_PLACEHOLDER = "-- Select an example question --"
FALLBACK_EXAMPLES = [
    "What is the total outstanding and NPA exposure for each sector?",
    "Show the DPD bucket distribution of the portfolio.",
    "Who are the top 10 borrowers by outstanding exposure?",
    "How has total ECL changed across reporting quarters?",
]

# LLM handles (initialised in main() once credentials are available).
# The tool functions below use these module-level names, exactly like the notebook.
llm = None
evaluator_llm = None


# ---------------------------------------------------------------------------
# Credentials, LLMs and database
# ---------------------------------------------------------------------------
def load_openai_credentials() -> bool:
    """
    Resolve OPENAI_API_KEY / OPENAI_API_BASE and export them as environment
    variables (OPENAI_API_KEY, OPENAI_BASE_URL), as the notebook did.

    Lookup order:
      1. Streamlit secrets  (.streamlit/secrets.toml or the Streamlit Cloud secrets UI)
      2. Environment variables (OPENAI_API_KEY, OPENAI_API_BASE or OPENAI_BASE_URL)
      3. config.json next to app.py (same format as the notebook)

    Returns True if an API key was found.
    """
    api_key, api_base = None, None

    try:
        api_key = st.secrets.get("OPENAI_API_KEY")
        api_base = st.secrets.get("OPENAI_API_BASE")
    except Exception:
        pass  # no secrets file configured

    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    api_base = api_base or os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL")

    if CONFIG_PATH.exists() and not (api_key and api_base):
        try:
            with open(CONFIG_PATH, "r") as file:
                config = json.load(file)
            api_key = api_key or config.get("OPENAI_API_KEY")
            api_base = api_base or config.get("OPENAI_API_BASE")
        except (OSError, json.JSONDecodeError):
            pass

    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    if api_base:
        os.environ["OPENAI_BASE_URL"] = api_base
    return bool(api_key)


@st.cache_resource(show_spinner=False)
def build_llms():
    """Set up the LLM(s): a fast model for routing/SQL/narrative, a stronger one for validation."""
    primary = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    evaluator = ChatOpenAI(model="gpt-4o", temperature=0)
    return primary, evaluator


@st.cache_resource(show_spinner=False)
def get_connection(db_path: str):
    """Read-only SQLite connection (mode=ro prevents any write operation)."""
    uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


@st.cache_data(show_spinner=False)
def load_ground_truth(path: str) -> Optional[pd.DataFrame]:
    if not Path(path).exists():
        return None
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Database schema supplied to the LLM
# ---------------------------------------------------------------------------
database_schema = """
sector_master:
  sector_code (TEXT, PK): internal sector identifier (e.g., SEC_RE, SEC_INFRA)
  sector_name (TEXT): human-readable sector name (e.g., Real Estate, Infrastructure)
  naics_code (TEXT): NAICS industry classification code
  naics_description (TEXT): NAICS code description
  is_sensitive_sector (INTEGER): 1 if sensitive sector, 0 otherwise

loan_master:
  loan_account_number (TEXT, PK): unique loan identifier
  borrower_id (TEXT): borrower identifier (joins to borrower_rating.borrower_id)
  borrower_name (TEXT): registered legal name of the borrower
  borrower_type (TEXT): entity type (C-Corporation, S-Corporation, LLC, LP, Partnership, Sole Proprietorship)
  group_name (TEXT): business group affiliation, NULL if standalone
  state (TEXT): state of registered office
  product_type (TEXT): Term Loan, Working Capital, Cash Credit, Overdraft, Bill Discounting, Letter of Credit
  loan_category (TEXT): Corporate, Mid-Corporate, SME
  sector_code (TEXT, FK): joins to sector_master.sector_code
  sanctioned_amount (REAL): original approved loan amount in USD
  disbursed_amount (REAL): total amount disbursed in USD
  outstanding_principal (REAL): current principal outstanding in USD
  outstanding_interest (REAL): accrued interest outstanding in USD
  total_outstanding (REAL): outstanding_principal + outstanding_interest in USD
  interest_rate (REAL): current interest rate as percentage
  rate_type (TEXT): Fixed, Floating, MCLR-linked, Repo-linked
  sanction_date (DATE): date of original sanction
  maturity_date (DATE): contractual maturity date
  repayment_frequency (TEXT): Monthly, Quarterly, Bullet
  branch_code (TEXT): originating branch identifier
  branch_name (TEXT): originating branch name
  relationship_manager (TEXT): assigned relationship manager name
  is_consortium (INTEGER): 1 if consortium loan, 0 otherwise
  is_restructured (INTEGER): 1 if restructured, 0 otherwise
  restructuring_date (DATE): date of last restructuring, NULL if not restructured
  is_secured (INTEGER): 1 if secured, 0 if unsecured
  days_past_due (INTEGER): current maximum days past due for the loan
  asset_classification (TEXT): Pass, Special Mention, Substandard, Doubtful, Loss
  classification_date (DATE): date current classification was assigned

borrower_rating:
  rating_id (INTEGER, PK): auto-increment identifier
  borrower_id (TEXT, FK): joins to loan_master.borrower_id
  rating_date (DATE): date of rating assessment
  internal_rating (TEXT): bank's internal rating grade (AAA through D, 18-grade scale)
  previous_rating (TEXT): rating grade from prior assessment
  rating_direction (TEXT): Upgraded, Downgraded, Maintained
  external_rating_agency (TEXT): S&P, Moody's, Fitch, DBRS Morningstar, Kroll, or NULL
  external_rating (TEXT): external agency rating
  pd_estimate (REAL): probability of default (decimal, e.g., 0.02 for 2%)
  rating_model_version (TEXT): internal rating model version

provisioning:
  provision_id (INTEGER, PK): auto-increment identifier
  loan_account_number (TEXT, FK): joins to loan_master.loan_account_number
  reporting_date (DATE): quarter-end reporting date
  ifrs9_stage (INTEGER): IFRS 9 stage (1, 2, or 3)
  stage_rationale (TEXT): reason for stage assignment
  pd_12_month (REAL): 12-month probability of default
  pd_lifetime (REAL): lifetime probability of default
  lgd_estimate (REAL): loss given default (decimal)
  ead_amount (REAL): exposure at default in USD
  ecl_amount (REAL): expected credit loss in USD
  provision_held (REAL): provision amount held in USD
  provision_coverage_ratio (REAL): provision_held / total_outstanding * 100
  is_individually_assessed (INTEGER): 1 if individually assessed, 0 if modeled

Available reporting_date values in provisioning: 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Available rating_date values in borrower_rating: 2024-09-30, 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Latest reporting_date: 2025-09-30
Latest rating_date: 2025-09-30
NPA definition: asset_classification IN ('Substandard', 'Doubtful', 'Loss')
"""

# ---------------------------------------------------------------------------
# Verified Query Template Library
# ---------------------------------------------------------------------------

# VQ1: Sector-wise Outstanding and NPA Breakdown
sql_1 = """SELECT s.sector_name,
       ROUND(SUM(total_outstanding)/ 1000000.0,2) AS total_outstanding,
       ROUND(SUM(CASE WHEN l.asset_classification IN ('Substandard', 'Doubtful', 'Loss') THEN l.total_outstanding ELSE 0 END)/ 1000000.0,2) AS npa_exposure
FROM loan_master l
JOIN sector_master s ON l.sector_code=s.sector_code
GROUP BY s.sector_name
ORDER BY total_outstanding DESC
 """

# VQ2: Portfolio Outstanding by Loan Category
sql_2 = """
SELECT loan_category,
       ROUND(SUM(total_outstanding)/ 1000000.0,2) AS total_outstanding,
       COUNT(*) AS loan_count
FROM loan_master
GROUP BY loan_category
ORDER BY total_outstanding DESC
"""

# VQ3: IFRS 9 Stage-wise ECL Summary
sql_3 = """
SELECT ifrs9_stage,
       COUNT(*) AS loan_count,
       ROUND(SUM(ead_amount)/ 1000000.0,2) AS ead_amount,
       ROUND(SUM(ecl_amount)/ 1000000.0,2) AS ecl_amount
FROM provisioning
WHERE reporting_date = '2025-09-30'
GROUP BY ifrs9_stage
ORDER BY ifrs9_stage
"""

# VQ4: Provision Coverage Ratio by Sector
sql_4 = """
SELECT s.sector_name,
       AVG(p.provision_coverage_ratio) AS avg_coverage_ratio
FROM provisioning p
JOIN loan_master l ON p.loan_account_number = l.loan_account_number
JOIN sector_master s ON l.sector_code = s.sector_code
WHERE p.reporting_date = '2025-09-30'
GROUP BY s.sector_name
ORDER BY avg_coverage_ratio DESC
"""

# VQ5: Top 10 Loan Exposures
sql_5 = """
SELECT borrower_name, sector_name, ROUND(total_outstanding/ 1000000.0,2) AS total_outstanding, asset_classification
FROM loan_master
JOIN sector_master ON loan_master.sector_code = sector_master.sector_code
ORDER BY total_outstanding DESC
LIMIT 10
"""

# VQ6: Top 5 Business Group Exposures
sql_6 = """
SELECT group_name, COUNT(*) AS loan_count, ROUND(SUM(total_outstanding)/ 1000000.0,2) AS total_outstanding
FROM loan_master
WHERE group_name IS NOT NULL
GROUP BY group_name
ORDER BY total_outstanding DESC
LIMIT 5
"""

# VQ7: All Overdue Loan Accounts
sql_7 = """
SELECT loan_account_number, borrower_name, sector_name, ROUND(total_outstanding/ 1000000.0,2) AS total_outstanding, days_past_due, asset_classification
FROM loan_master
JOIN sector_master ON loan_master.sector_code = sector_master.sector_code
WHERE days_past_due > 0
ORDER BY days_past_due DESC
"""

# VQ8: DPD Bucket Distribution
sql_8 = """
SELECT CASE
WHEN days_past_due = 0 THEN '0 (Current)'
WHEN days_past_due >= 1 AND days_past_due <=30 THEN '1-30'
WHEN days_past_due >= 31 AND days_past_due <=60 THEN '31-60'
WHEN days_past_due >= 61 AND days_past_due <=90 THEN '61-90'
WHEN days_past_due > 90 THEN '90+'
END AS days_past_due_bucket,
COUNT(*) AS loan_count,
       ROUND(SUM(total_outstanding)/ 1000000.0,2) AS total_outstanding
FROM loan_master
GROUP BY days_past_due_bucket
ORDER BY days_past_due_bucket
"""

# VQ9: Latest Rating Downgrades
sql_9 = """
SELECT borrower_id, previous_rating, internal_rating, pd_estimate
FROM borrower_rating
WHERE rating_date = '2025-09-30' AND rating_direction = 'Downgraded'
ORDER BY pd_estimate DESC
"""

# VQ10: ECL Trend Across Reporting Quarters
sql_10 = """
SELECT reporting_date, ROUND(SUM(ecl_amount)/ 1000000.0,2) AS total_ecl
FROM provisioning
GROUP BY reporting_date
ORDER BY reporting_date
"""

verified_query_library = {
    'VQ1': {
        'description': 'Sector-wise total outstanding and NPA amount breakdown across all sectors',
        'sql': sql_1
    },


    'VQ2': {
        'description': 'Total portfolio outstanding broken down by loan category (Corporate, Mid-Corporate, SME)',
        'sql': sql_2
    },


    'VQ3': {
        'description': 'IFRS 9 stage-wise summary showing loan count, exposure at default, and expected credit loss for the latest quarter',
        'sql': sql_3
    },


    'VQ4': {
        'description': 'Average provision coverage ratio by sector for the latest reporting quarter',
        'sql': sql_4
    },


    'VQ5': {
        'description': 'Top 10 largest loan exposures by outstanding amount at the borrower level',
        'sql': sql_5
    },


    'VQ6': {
        'description': 'Top 5 largest exposures aggregated at the business group level',
        'sql': sql_6
    },


    'VQ7': {
        'description': 'All overdue loan accounts with their days past due and asset classification',
        'sql': sql_7
    },


    'VQ8': {
        'description': 'Distribution of loans across days-past-due buckets showing aging profile of the portfolio',
        'sql': sql_8
    },


    'VQ9': {
        'description': 'Borrowers whose internal rating was downgraded in the latest rating cycle',
        'sql': sql_9
    },


    'VQ10': {
        'description': 'Expected credit loss trend across all reporting quarters showing provisioning movement over time',
        'sql': sql_10
    }
}


# ---------------------------------------------------------------------------
# Tool 1: Intent Classification
# ---------------------------------------------------------------------------
def classify_intent(user_question, query_library):
    '''
    Classifies the user question and decides which route to take.

    Parameters:
    - user_question (str): The natural language question from the user.
    - query_library (dict): The verified query template library.

    Returns:
    - dict: Contains 'route' (verified or generated),
                     'query_id' (template ID or None),
                     'match_reason' (short explanation of the decision).
    '''

    library_descriptions = '\n'.join(
        [f"{qid}: {entry['description']}" for qid, entry in query_library.items()]
    )

    classification_prompt = f"""
### ROLE
You are a query router for a loan and credit analytics system. Your job is to decide whether a business user's question can be answered by one of the pre-approved query templates, or whether it needs fresh SQL generation.
### INPUT
{user_question}
### VERIFIED QUERY LIBRARY
{library_descriptions}
### Instructions
1. Read the user question carefully and identify the analytical intent.
2. Compare the intent against each template description.
3. Match on semantic meaning, not exact wording.
4. If a template genuinely answers the question, return that template ID.
5. If no template covers the question, return null for the query_id and set the route to generated.
6. Be careful about shape of answer: a question asking for row-level detail

### OUTPUT

Return ONLY a valid JSON dictionary with these exact keys:
{{
  "route": "verified" or "generated",
  "query_id": "VQ1" or "VQ2" ... "VQ10" or null,
  "match_reason": "one short sentence explaining the decision"
}}
Do not include any other text.
"""

    response = llm.invoke(classification_prompt).content.strip()
    # Extract JSON from potential markdown blocks
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        return json.loads(json_match.group())
    return {"route": "generated", "query_id": None, "match_reason": "Could not parse classification"}


# ---------------------------------------------------------------------------
# Tool 2: Query Generation
# ---------------------------------------------------------------------------
def generate_query(user_question, schema_context):
    '''
    Generates a candidate SQL query for a novel question using the database schema.

    Parameters:
    - user_question (str): The natural language question.
    - schema_context (str): Full database schema description.

    Returns:
    - str: Candidate SQL query as a string.
    '''

    generation_prompt = f"""
### ROLE
You are a senior SQL developer specializing in loan and credit analytics on a SQLite database.
### INPUT
User Question:
{user_question}

Database Schema (single source of truth):
{schema_context}

### INSTRUCTIONS
1. Write a single SQL query that answers the user question using only the provided schema.
2. The query must be read-only. Use SELECT (or WITH ... SELECT). Never use DROP, DELETE, UPDATE, INSERT, ALTER, or TRUNCATE.
3. Use only the tables and columns listed in the schema. Do not invent columns.
4. Resolve named entities correctly.
5. Ensure the query is SQLite compatible.
6. In SQLite, never subtract DATE() or date columns directly (e.g. DATE(a)-DATE(b)) — it silently returns 0; always use julianday(a)-julianday(b) for day differences.
7. Alias every numeric column with a suffix that states its unit, so the result is self-describing. Use _usd for dollar amounts, _pct or _percent for percentages, _count for counts, _hours for hour values, and _days for day values. Avoid bare aliases like "value", "amount", or "total".
8. Convert the dollar amounts to millions.

### OUTPUT

"""
    sql = llm.invoke(generation_prompt).content.strip()
    # Strip markdown fences if present
    sql = re.sub(r'^```sql\s*|\s*```$', '', sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    sql = re.sub(r'^```\s*|\s*```$', '', sql, flags=re.MULTILINE).strip()
    return sql


# ---------------------------------------------------------------------------
# Tool 3: Query Validation
# ---------------------------------------------------------------------------
def _result_columns(cursor, sql):
    '''
    Returns the output column names of a SQL statement without fetching rows.

    The statement is wrapped in a sub-select before LIMIT 0 is applied. The notebook
    appended " LIMIT 0" directly, which raises a syntax error for templates that
    already end in a LIMIT clause (VQ5 and VQ6) and would wrongly escalate them.
    '''
    inner = sql.strip().rstrip(';').rstrip()
    return [d[0] for d in cursor.execute(f"SELECT * FROM ({inner}) LIMIT 0").description]


def validate_query(user_question, candidate_sql, db_connection, query_library, query_id=None):
    '''
    Validates a candidate SQL query through five checks before execution.

    Parameters:
    - user_question (str): The original user question.
    - candidate_sql (str): The SQL query to validate.
    - db_connection: SQLite connection object.
    - query_library (dict): Verified query library (for integrity check).
    - query_id (str, optional): Template ID if from verified track.

    Returns:
    - dict: Contains 'passed' (bool), 'failed_check' (str or None), 'details' (str),
            and 'relevance_confidence' (int, 0-1).
    '''

    result = {
        'passed': False,
        'failed_check': None,
        'details': '',
        'relevance_confidence': None
    }

    # Check 1: Read-only shape check
    sql_upper = candidate_sql.upper().strip()
    forbidden_keywords = ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'TRUNCATE', 'REPLACE', 'ATTACH']
    if not (sql_upper.startswith('SELECT') or sql_upper.startswith('WITH')):
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Query must start with SELECT or WITH'
        return result
    for kw in forbidden_keywords:
        if re.search(r'\b' + kw + r'\b', sql_upper):
            result['failed_check'] = 'read_only_shape'
            result['details'] = f'Forbidden keyword detected: {kw}'
            return result
    if ';' in candidate_sql.rstrip(';').rstrip():
        result['failed_check'] = 'read_only_shape'
        result['details'] = 'Multiple statements are not allowed'
        return result

    # Check 2: Schema conformance check
    cur = db_connection.cursor()
    real_tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    real_columns = set()
    for t in real_tables:
        for col_info in cur.execute(f"PRAGMA table_info({t})").fetchall():
            real_columns.add(col_info[1].lower())
    parsed = sqlparse.parse(candidate_sql)[0]
    tokens = [str(t).strip().lower() for t in parsed.flatten() if t.ttype is None or 'Name' in str(t.ttype)]
    referenced_identifiers = re.findall(r'\b[a-z_][a-z0-9_]*\b', candidate_sql.lower())
    sql_keywords = {'select', 'from', 'where', 'and', 'or', 'group', 'by', 'order', 'having', 'limit', 'join', 'on', 'as', 'case',
                    'when', 'then', 'else', 'end', 'sum', 'count', 'avg', 'min', 'max', 'round', 'desc', 'asc', 'left', 'right',
                    'inner', 'outer', 'distinct', 'null', 'is', 'not', 'in', 'like', 'with', 'union', 'all', 'between', 'coalesce'}
    unknown = [tok for tok in referenced_identifiers
               if tok not in sql_keywords and tok not in real_columns and tok not in real_tables
               and not tok.isdigit() and tok not in ('s', 'l', 'p', 'r', 'e6')]

    # Check 3: Parse-and-plan dry run using EXPLAIN
    try:
        cur.execute(f"EXPLAIN {candidate_sql}")
        cur.fetchall()
    except sqlite3.Error as e:
        result['failed_check'] = 'parse_plan_dry_run'
        result['details'] = f'SQL failed to parse or plan: {str(e)}'
        return result

    # Check 4: LLM relevance check
    is_verified_track = query_id is not None and query_id in query_library
    track_context = (
        "This SQL is a pre-approved VERIFIED TEMPLATE. It is intentionally broad "
        "(e.g., it may return all sectors/categories/stages rather than filtering to "
        "just what the user asked). A separate response-generation step will filter and "
        "highlight the relevant rows afterward. Do NOT fail this query for lacking a "
        "WHERE clause that narrows to the user's specific sector/category/stage — judge "
        "only whether the underlying metric, tables, and aggregation logic match the "
        "question's intent."
        if is_verified_track else
        "This SQL was freshly generated for this specific question and should be "
        "appropriately scoped/filtered to answer it directly."
    )

    relevance_prompt = f"""

### CONTEXT
{track_context}

### INPUT
{user_question}

Candidate SQL:
{candidate_sql}

### INSTRUCTIONS
Assess whether the SQL genuinely answers what the user asked, considering:

1. Does it query the correct tables and columns?
2. Does it apply the right aggregations and groupings?
3. Does it handle the requested business definitions correctly?
4. Does it resolve named entities correctly?
5. Does it return the right shape of answer?
6. If this is a verified template, do not penalize it for returning
   a broader result set than the question's scope.

### OUTPUT
Return ONLY a JSON dictionary:
{{
  "verdict": "yes" or "no",
  "confidence": 0.0 to 1.0,
  "reason": "one short sentence"
}}

"""
    relevance_response = evaluator_llm.invoke(relevance_prompt).content.strip()
    json_match = re.search(r'\{.*\}', relevance_response, re.DOTALL)
    if json_match:
        relevance_json = json.loads(json_match.group())
        result['relevance_confidence'] = relevance_json.get('confidence', 0.0)
        if relevance_json.get('verdict') == 'no' or relevance_json.get('confidence', 0.0) < 0.6:
            result['failed_check'] = 'llm_relevance'
            result['details'] = f"Relevance check failed: {relevance_json.get('reason', 'unknown')}"
            return result

    # Check 5: Verified template integrity check (verified track only)
    if query_id and query_id in query_library:
        expected_sql = query_library[query_id]['sql']
        try:
            expected_cols = _result_columns(cur, expected_sql)
            actual_cols = _result_columns(cur, candidate_sql)
            if len(expected_cols) != len(actual_cols):
                result['failed_check'] = 'template_integrity'
                result['details'] = f'Expected {len(expected_cols)} columns, got {len(actual_cols)}'
                return result
        except sqlite3.Error as e:
            result['failed_check'] = 'template_integrity'
            result['details'] = f'Template integrity check failed: {str(e)}'
            return result

    result['passed'] = True
    result['details'] = 'All validation checks passed'
    return result


# ---------------------------------------------------------------------------
# Tool 4: Retry Generation
# ---------------------------------------------------------------------------
def retry_generation(user_question, failed_sql, error_message, schema_context):
    '''
    Regenerates SQL after a validation failure, feeding the error back to the LLM.

    Parameters:
    - user_question (str): The original user question.
    - failed_sql (str): The SQL that failed validation.
    - error_message (str): The specific failure reason.
    - schema_context (str): Database schema description.

    Returns:
    - str: Revised SQL as a string.
    '''

    retry_prompt = f"""

User Question:
{user_question}

Failed SQL:
{failed_sql}

Validation Error:
{error_message}

Database Schema:
{schema_context}

### INSTRUCTIONS
1. Fix only the specific issue identified by the validation error.
2. Preserve the original intent of the query.
3. The revised SQL must be read-only SELECT (or WITH ... SELECT).
4. Use only tables and columns from the schema.
5. Ensure the query is SQLite compatible.

### OUTPUT

"""

    revised_sql = llm.invoke(retry_prompt).content.strip()
    revised_sql = re.sub(r'^```sql\s*|\s*```$', '', revised_sql, flags=re.IGNORECASE | re.MULTILINE).strip()
    revised_sql = re.sub(r'^```\s*|\s*```$', '', revised_sql, flags=re.MULTILINE).strip()
    return revised_sql


# ---------------------------------------------------------------------------
# Tool 5: Query Execution
# ---------------------------------------------------------------------------
def execute_query(validated_sql, db_connection):
    '''
    Executes a gate-passed SQL query and returns the result as a DataFrame.

    Parameters:
    - validated_sql (str): SQL query that has passed all validation checks.
    - db_connection: Read-only SQLite connection object.

    Returns:
    - dict: Contains 'dataframe' (pandas DataFrame), 'reasonable' (bool),
            and 'warnings' (list of warning strings).
    '''

    result = {
        'dataframe': None,
        'reasonable': True,
        'warnings': []
    }

    df = pd.read_sql_query(validated_sql, db_connection)
    result['dataframe'] = df

    # Reasonableness checks
    if df.empty:
        result['warnings'].append('Query returned an empty result')

    for col in df.select_dtypes(include='number').columns:
        if (df[col] < 0).any() and 'deviation' not in col.lower() and 'change' not in col.lower():
            result['warnings'].append(f'Column {col} contains negative values')
        if df[col].isnull().any():
            null_count = df[col].isnull().sum()
            if null_count > len(df) * 0.5:
                result['warnings'].append(f'Column {col} has {null_count} null values')

    if len(result['warnings']) > 2:
        result['reasonable'] = False

    return result


# ---------------------------------------------------------------------------
# Tool 6: Response Generation
# ---------------------------------------------------------------------------
def generate_response(user_question, dataframe, route, query_id=None):
    '''
    Generates a focused natural language response from the query result.

    Parameters:
    - user_question (str): The original user question.
    - dataframe (pd.DataFrame): The full query result.
    - route (str): 'verified' or 'generated'.
    - query_id (str, optional): Template ID if from verified track.

    Returns:
    - str: Natural language response focused on what the user asked.
    '''

    response_prompt = f"""

### ROLE
You are a loan and credit analyst writing a concise business response for a fulfillment or inventory question.

### INPUT
User Question: {user_question}

Query Result Data:
{dataframe.to_string()}

### INSTRUCTIONS
1. Answer the user's specific question directly. Do not dump the entire table.
2. If the user asked about a specific region, warehouse, carrier, or category, highlight only those rows.
3. Provide context from other rows only when it adds value (for example, ranking or comparison).
4. State exact numbers from the data. Do not round beyond what is shown.
5. Flag anything notable, such as a warehouse close to a capacity threshold or a carrier significantly worse than peers.
6. Use clear, professional language suitable for a fulfillment operations memo.
7. Keep the response focused. Two to four sentences for simple questions, up to a short paragraph for complex ones.
8. State the unit for every number, inferred from its column name: _usd as "$X", _pct or _percent as "X%", _count as a plain count, _hours as "X hours". Never state a bare number when the source column implies a unit.

### OUTPUT

"""

    narrative = llm.invoke(response_prompt).content.strip()
    return narrative


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------
def run_pipeline(user_question, db_connection, query_library, schema_context, verbose=True, progress=None):
    '''
    Runs the complete query engine pipeline for a single user question.

    Parameters:
    - user_question (str): The natural language question.
    - db_connection: SQLite connection object.
    - query_library (dict): Verified query template library.
    - schema_context (str): Database schema description.
    - verbose (bool): If True, emits intermediate pipeline stages.
    - progress (callable, optional): Receives each stage message (Streamlit passes st.text).
                                     Falls back to print() when not supplied.

    Returns:
    - dict: Complete pipeline output including narrative, SQL, data, and log.
    '''

    log = {
        'user_question': user_question,
        'route': None,
        'query_id': None,
        'match_reason': None,
        'candidate_sql': None,
        'gate_result': None,
        'retry_used': False,
        'escalated': False,
        'executed_sql': None,
        'row_count': None,
        'confidence': None,
        'narrative': None,
        'warnings': [],
        'trace': []
    }

    def emit(message):
        log['trace'].append(message.strip())
        if verbose:
            (progress or print)(message)

    # Step 1: Intent classification
    classification = classify_intent(user_question, query_library)
    log['route'] = classification['route']
    log['query_id'] = classification.get('query_id')
    log['match_reason'] = classification.get('match_reason')

    emit(f"[1] Intent Classification: route={log['route']}, query_id={log['query_id']}")
    emit(f"    Reason: {log['match_reason']}")

    # Step 2: Query construction
    if log['route'] == 'verified' and log['query_id'] in query_library:
        candidate_sql = query_library[log['query_id']]['sql']
    else:
        candidate_sql = generate_query(user_question, schema_context)
    log['candidate_sql'] = candidate_sql

    emit(f"[2] Query Construction: {'loaded from library' if log['route'] == 'verified' else 'generated fresh SQL'}")

    # Step 3: Validation gate
    gate = validate_query(user_question, candidate_sql, db_connection, query_library, log['query_id'])
    log['gate_result'] = gate

    emit(f"[3] Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
    if not gate['passed']:
        emit(f"    Failed check: {gate.get('failed_check')}")
        emit(f"    Details: {gate.get('details')}")

    # Step 4: Retry once on generated track if validation fails
    if not gate['passed'] and log['route'] == 'generated':
        emit(f"    Retrying: {gate['details']}")
        candidate_sql = retry_generation(user_question, candidate_sql, gate['details'], schema_context)
        log['candidate_sql'] = candidate_sql
        log['retry_used'] = True
        gate = validate_query(user_question, candidate_sql, db_connection, query_library, None)
        log['gate_result'] = gate

        emit(f"    Retry Validation Gate: passed={gate['passed']}, relevance_confidence={gate.get('relevance_confidence')}")
        if not gate['passed']:
            emit(f"    Retry failed check: {gate.get('failed_check')}")
            emit(f"    Retry details: {gate.get('details')}")

    # Step 5: Escalate if still failing
    if not gate['passed']:
        log['escalated'] = True
        log['narrative'] = f"Query could not be reliably resolved. Escalated to human analyst. Failure: {gate['details']}"
        log['confidence'] = 'ESCALATED'
        emit(f"[!] Escalated to human: {gate['details']}")
        return {'log': log, 'dataframe': None, **log}

    # Step 6: Execute
    log['executed_sql'] = candidate_sql
    exec_result = execute_query(candidate_sql, db_connection)
    df = exec_result['dataframe']
    log['row_count'] = len(df)
    log['warnings'] = exec_result['warnings']

    emit(f"[4] Execute: {len(df)} rows returned")
    if exec_result['warnings']:
        emit(f"    Warnings: {exec_result['warnings']}")

    # Step 7: Response generation
    narrative = generate_response(user_question, df, log['route'], log['query_id'])
    log['narrative'] = narrative

    # Confidence: carried directly from the validation gate's relevance check (0-1)
    log['confidence'] = gate.get('relevance_confidence')

    emit(f"[6] Response Generation: confidence={log['confidence']}")

    return {'log': log, 'dataframe': df, **log}


# ---------------------------------------------------------------------------
# Evaluation against ground truth (from the notebook's evaluation section)
# ---------------------------------------------------------------------------
def run_evaluation(ground_truth, db_connection, progress_bar=None):
    evaluation_rows = []
    test_results = []
    total = len(ground_truth)

    for i, (_, gt) in enumerate(ground_truth.iterrows()):
        tr = run_pipeline(gt['User Query'], db_connection, verified_query_library, database_schema, verbose=False)
        test_results.append(tr)

        evaluation_rows.append({
            'Test Case': gt['Test Case'],
            'Expected Route': gt['Expected Route'],
            'Actual Route': tr['route'],
            'Route Match': tr['route'] == gt['Expected Route'],
            'Expected Query ID': gt['Expected Query ID'],
            'Actual Query ID': tr['query_id'],
            'Query ID Match': (
                pd.isna(gt['Expected Query ID']) and pd.isna(tr['query_id'])
            ) or tr['query_id'] == gt['Expected Query ID'],
            'Confidence': tr['confidence'],
            'Rows Returned': tr['row_count']
        })
        if progress_bar is not None:
            progress_bar.progress((i + 1) / total, text=f"Completed test case {i + 1} of {total}")

    evaluation_df = pd.DataFrame(evaluation_rows)

    path_accuracy = evaluation_df['Route Match'].mean() * 100

    verified = evaluation_df['Expected Route'].str.strip().str.lower() == 'verified'
    query_accuracy = evaluation_df.loc[verified, 'Query ID Match'].mean() * 100

    # Escalated cases carry the string 'ESCALATED'; coerce so the average ignores them
    average_confidence = pd.to_numeric(evaluation_df['Confidence'], errors='coerce').mean()

    return {
        'evaluation_df': evaluation_df,
        'test_results': test_results,
        'path_accuracy': path_accuracy,
        'query_accuracy': query_accuracy,
        'average_confidence': average_confidence,
    }


# ---------------------------------------------------------------------------
# Streamlit UI helpers
# ---------------------------------------------------------------------------
def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def write_audit_record(record: dict) -> None:
    """Append one JSON line per answered question. Failure to write never blocks the app."""
    try:
        with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except OSError:
        pass


def _apply_example() -> None:
    choice = st.session_state.get("example_choice")
    if choice and choice != EXAMPLE_PLACEHOLDER:
        st.session_state["question_input"] = choice


def _format_confidence(conf) -> str:
    if isinstance(conf, (int, float)):
        return f"{conf:.2f}"
    return str(conf) if conf is not None else "—"


def render_result(result: dict, key_prefix: str) -> None:
    """Show narrative, confidence, SQL used, raw data and the audit details for one answer."""
    log = result['log']
    df = result['dataframe']

    if log['escalated']:
        st.warning("🚨 This question could not be reliably resolved and has been escalated to a human analyst.")
        st.write(log['narrative'])
    else:
        st.subheader("Answer")
        st.write(log['narrative'])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Route", str(log['route']).title())
    c2.metric("Query ID", log['query_id'] or "—")
    c3.metric("Confidence", _format_confidence(log['confidence']))
    c4.metric("Rows returned", "—" if log['row_count'] is None else log['row_count'])

    conf = log['confidence']
    if isinstance(conf, (int, float)):
        st.progress(max(0.0, min(1.0, float(conf))))

    if log.get('match_reason'):
        st.caption(f"Routing reason: {log['match_reason']}")
    if log.get('retry_used'):
        st.info("The first generated SQL failed validation; the query was regenerated once.")
    for warning in log.get('warnings') or []:
        st.warning(warning)

    sql_label = "SQL used" if not log['escalated'] else "SQL attempted (not executed)"
    sql_text = log['executed_sql'] or log['candidate_sql']
    with st.expander(sql_label, expanded=True):
        st.code((sql_text or "").strip(), language="sql")

    if df is not None:
        with st.expander("Raw data returned", expanded=True):
            st.dataframe(df)
            st.download_button(
                "Download data as CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="query_result.csv",
                mime="text/csv",
                key=f"{key_prefix}_csv",
            )

    with st.expander("Validation details"):
        st.json(log['gate_result'])

    with st.expander("Pipeline trace"):
        st.text("\n".join(log.get('trace', [])))

    with st.expander("Audit record (JSON)"):
        st.json(json.loads(json.dumps(log, default=str)))


def run_with_progress(question: str, conn):
    """Run the pipeline with a live status panel. Returns the result dict, or None on error."""
    with st.status("Running query engine…", expanded=True) as status:
        try:
            result = run_pipeline(
                question, conn, verified_query_library, database_schema,
                verbose=True, progress=lambda message: st.text(message.strip()),
            )
        except Exception as exc:  # LLM/API errors, unparsable LLM JSON, DB errors
            status.update(label="Pipeline error", state="error")
            st.error(f"The query engine hit an error: {type(exc).__name__}: {exc}")
            return None
        if result['log']['escalated']:
            status.update(label="Escalated to human analyst", state="error", expanded=False)
        else:
            status.update(label="Completed", state="complete", expanded=False)
    return result


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def main():
    global llm, evaluator_llm

    st.set_page_config(page_title="Credit Risk Query Engine", page_icon="🏦", layout="wide")
    st.title("🏦 Northbridge Bank — Credit Risk Query Engine")
    st.caption(
        "Ask routine commercial-lending portfolio questions in plain English. "
        "Read-only access · verified templates first · every answer shows its SQL, raw data and confidence."
    )

    has_key = load_openai_credentials()
    db_exists = DB_PATH.exists()
    ground_truth = load_ground_truth(str(TEST_QUERIES_PATH))

    with st.sidebar:
        st.header("System status")
        st.write(f"{'✅' if has_key else '❌'} OpenAI credentials")
        st.write(f"{'✅' if db_exists else '❌'} `{DB_PATH.name}` (read-only)")
        st.write(f"{'✅' if ground_truth is not None else '⚪'} `{TEST_QUERIES_PATH.name}` (optional)")
        st.divider()
        st.markdown("**Models**  \nRouting, SQL generation, narrative: `gpt-4o-mini`  \nRelevance validation: `gpt-4o`")
        st.markdown(f"**Verified templates:** {len(verified_query_library)}")
        st.markdown("**NPA definition**  \n`asset_classification IN ('Substandard', 'Doubtful', 'Loss')`")
        st.markdown("**Latest reporting / rating date**  \n2025-09-30")
        with st.expander("Database schema given to the LLM"):
            st.code(database_schema.strip())

    if not has_key:
        st.error(
            "OpenAI credentials not found. Provide `OPENAI_API_KEY` (and optionally `OPENAI_API_BASE`) via "
            "Streamlit secrets, environment variables, or a `config.json` file next to `app.py`."
        )
        st.stop()
    if not db_exists:
        st.error(f"Database file `{DB_PATH.name}` was not found next to `app.py`.")
        st.stop()

    llm, evaluator_llm = build_llms()
    conn = get_connection(str(DB_PATH))

    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("eval_output", None)
    st.session_state.setdefault("question_input", "")

    tab_ask, tab_library, tab_eval, tab_audit = st.tabs(
        ["💬 Ask a question", "📚 Verified query library", "🧪 Evaluation", "🧾 Audit trail"]
    )

    # ----- Tab 1: ask a question -----
    with tab_ask:
        examples = (
            ground_truth['User Query'].dropna().tolist()
            if ground_truth is not None and 'User Query' in ground_truth.columns
            else FALLBACK_EXAMPLES
        )
        st.selectbox(
            "Example questions",
            [EXAMPLE_PLACEHOLDER] + examples,
            key="example_choice",
            on_change=_apply_example,
        )
        st.text_area(
            "Your question",
            key="question_input",
            height=100,
            placeholder="e.g. What is the total outstanding and NPA exposure for each sector?",
        )

        if st.button("Run query", type="primary"):
            question = st.session_state["question_input"].strip()
            if not question:
                st.warning("Please enter a question first.")
            else:
                result = run_with_progress(question, conn)
                if result is not None:
                    timestamp = _now()
                    audit_record = {'timestamp': timestamp, **result['log']}
                    st.session_state["history"].append(audit_record)
                    st.session_state["last_result"] = result
                    write_audit_record(audit_record)

        if st.session_state["last_result"] is not None:
            st.divider()
            render_result(st.session_state["last_result"], key_prefix="ask")

    # ----- Tab 2: verified query library -----
    with tab_library:
        st.write(
            "Pre-approved, version-controlled SQL templates. Recurring questions are routed here "
            "and run without modification."
        )
        for qid, entry in verified_query_library.items():
            with st.expander(f"{qid} — {entry['description']}"):
                st.code(entry['sql'].strip(), language="sql")

    # ----- Tab 3: evaluation -----
    with tab_eval:
        if ground_truth is None:
            st.info(f"`{TEST_QUERIES_PATH.name}` was not found, so the evaluation tab is unavailable.")
        else:
            st.write("Ground-truth test cases:")
            st.dataframe(ground_truth)
            st.caption("Running the evaluation sends every test question through the full pipeline (LLM calls are billed).")
            if st.button("Run evaluation on all test cases"):
                bar = st.progress(0.0, text="Starting evaluation…")
                try:
                    st.session_state["eval_output"] = run_evaluation(ground_truth, conn, progress_bar=bar)
                except Exception as exc:
                    st.error(f"Evaluation failed: {type(exc).__name__}: {exc}")
                bar.empty()

            output = st.session_state["eval_output"]
            if output is not None:
                m1, m2, m3 = st.columns(3)
                m1.metric("Selected Path Accuracy", f"{output['path_accuracy']:.1f}%")
                qa = output['query_accuracy']
                m2.metric("Selected Query Accuracy", "n/a" if pd.isna(qa) else f"{qa:.1f}%")
                ac = output['average_confidence']
                m3.metric("Average Confidence Score", "n/a" if pd.isna(ac) else f"{ac:.2f}")
                st.dataframe(output['evaluation_df'])

                for idx, tr in enumerate(output['test_results']):
                    label = f"{output['evaluation_df'].loc[idx, 'Test Case']} — {tr['log']['user_question']}"
                    with st.expander(label):
                        render_result(tr, key_prefix=f"eval_{idx}")

    # ----- Tab 4: audit trail -----
    with tab_audit:
        history = st.session_state["history"]
        if not history:
            st.info("No questions answered in this session yet.")
        else:
            summary = pd.DataFrame([
                {
                    'Timestamp': h['timestamp'],
                    'Question': h['user_question'],
                    'Route': h['route'],
                    'Query ID': h['query_id'],
                    'Confidence': str(h['confidence']),
                    'Retry used': h['retry_used'],
                    'Escalated': h['escalated'],
                    'Rows': h['row_count'],
                }
                for h in history
            ])
            st.dataframe(summary)
            st.download_button(
                "Download full audit trail (JSON)",
                data=json.dumps(history, indent=2, default=str).encode("utf-8"),
                file_name="audit_trail.json",
                mime="application/json",
                key="audit_json",
            )
            if st.button("Clear session history"):
                st.session_state["history"] = []
                st.session_state["last_result"] = None
                st.rerun()
        st.caption(
            f"Each answered question is also appended to `{AUDIT_LOG_PATH.name}` next to app.py "
            "(on Streamlit Community Cloud this file is ephemeral)."
        )


if __name__ == "__main__":
    main()

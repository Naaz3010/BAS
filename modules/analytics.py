"""
analytics.py
KPI computation and the 14 visualization builders used in the Analyze tab.
Each chart function takes a dataframe + column names and returns a Plotly figure.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------

def _numeric_or_none(df: pd.DataFrame, col: str):
    """Return the column only if it exists and is actually numeric; else None.
    Prevents crashes when a role gets mapped to a text column (manually or
    via imperfect auto-detection)."""
    if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
        return col
    return None


def compute_kpis(df: pd.DataFrame, roles: dict) -> dict:
    kpis = {}
    rev_col = _numeric_or_none(df, roles.get("revenue"))
    qty_col = _numeric_or_none(df, roles.get("quantity"))
    cust_col = roles.get("customer_id")
    order_col = roles.get("order_id")
    date_col = roles.get("date")

    kpis["total_records"] = len(df)

    if rev_col and rev_col in df.columns:
        kpis["total_revenue"] = float(df[rev_col].sum())
        kpis["avg_transaction_value"] = float(df[rev_col].mean())
    if qty_col and qty_col in df.columns:
        kpis["total_units"] = float(df[qty_col].sum())
    if cust_col and cust_col in df.columns:
        kpis["unique_customers"] = int(df[cust_col].nunique())
        if rev_col:
            kpis["revenue_per_customer"] = kpis.get("total_revenue", 0) / max(kpis["unique_customers"], 1)
    if order_col and order_col in df.columns:
        kpis["unique_orders"] = int(df[order_col].nunique())
    if date_col and date_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[date_col]):
        kpis["date_range"] = f"{df[date_col].min().date()} to {df[date_col].max().date()}"

    return kpis


# ---------------------------------------------------------------------------
# 14 VISUALIZATION TYPES
# ---------------------------------------------------------------------------

def chart_line(df, x, y, title="Trend Over Time"):
    return px.line(df, x=x, y=y, title=title, markers=True)

def chart_bar(df, x, y, title="Bar Comparison"):
    return px.bar(df, x=x, y=y, title=title)

def chart_grouped_bar(df, x, y, color, title="Grouped Bar"):
    return px.bar(df, x=x, y=y, color=color, barmode="group", title=title)

def chart_pie(df, names, values, title="Distribution"):
    return px.pie(df, names=names, values=values, title=title)

def chart_scatter(df, x, y, color=None, title="Scatter Plot"):
    return px.scatter(df, x=x, y=y, color=color, title=title, trendline=None)

def chart_histogram(df, x, title="Distribution Histogram", nbins=30):
    return px.histogram(df, x=x, nbins=nbins, title=title)

def chart_box(df, x, y, title="Box Plot"):
    return px.box(df, x=x, y=y, title=title)

def chart_heatmap(corr_df, title="Correlation Heatmap"):
    return px.imshow(corr_df, text_auto=".2f", color_continuous_scale="RdBu_r", title=title)

def chart_area(df, x, y, title="Area Chart"):
    return px.area(df, x=x, y=y, title=title)

def chart_treemap(df, path, values, title="Treemap"):
    return px.treemap(df, path=path, values=values, title=title)

def chart_funnel(df, x, y, title="Funnel"):
    return px.funnel(df, x=x, y=y, title=title)

def chart_sunburst(df, path, values, title="Sunburst"):
    return px.sunburst(df, path=path, values=values, title=title)

def chart_violin(df, x, y, title="Violin Plot"):
    return px.violin(df, x=x, y=y, box=True, title=title)

def chart_gauge(value, title="KPI Gauge", max_value=100):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title},
        gauge={"axis": {"range": [0, max_value]}}
    ))
    return fig


CHART_REGISTRY = {
    "Line Chart": chart_line,
    "Bar Chart": chart_bar,
    "Grouped Bar Chart": chart_grouped_bar,
    "Pie Chart": chart_pie,
    "Scatter Plot": chart_scatter,
    "Histogram": chart_histogram,
    "Box Plot": chart_box,
    "Correlation Heatmap": chart_heatmap,
    "Area Chart": chart_area,
    "Treemap": chart_treemap,
    "Funnel Chart": chart_funnel,
    "Sunburst Chart": chart_sunburst,
    "Violin Plot": chart_violin,
    "KPI Gauge": chart_gauge,
}


def train_models(df, target, features):
    data = df.dropna(subset=[target])
    if len(data) < 50:
        raise ValueError("Need at least 50 rows with a value in the target column.")

    X, y = data[features], data[target]
    yes_no = y.nunique() <= 10
    if yes_no:
        y = y.astype(str)
        if y.nunique() < 2 or y.value_counts().min() < 10:
            raise ValueError("Each class needs at least 10 rows, with 2 or more classes.")
        models = {"Baseline": DummyClassifier(),
                  "Logistic Regression": LogisticRegression(max_iter=2000),
                  "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)}
        scoring = "f1_macro"
    else:
        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError("This column has too many text values to predict.")
        models = {"Baseline": DummyRegressor(),
                  "Ridge Regression": Ridge(),
                  "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)}
        scoring = "r2"

    numbers = X.select_dtypes("number").columns.tolist()
    texts = [c for c in features if c not in numbers]
    prepare = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numbers),
        ("text", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                           ("encode", OneHotEncoder(handle_unknown="ignore", max_categories=20))]), texts),
    ])

    # test rows stay untouched until a model is picked
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if yes_no else None)

    fitted, rows = {}, []
    for name, model in models.items():
        fitted[name] = Pipeline([("prepare", prepare), ("model", model)])
        scores = cross_val_score(fitted[name], X_train, y_train, cv=5, scoring=scoring)
        rows.append({"Model": name, "CV score": round(scores.mean(), 3), "Spread": round(scores.std(), 3)})

    table = pd.DataFrame(rows).sort_values("CV score", ascending=False)
    best = table.iloc[0]["Model"]
    model = fitted[best].fit(X_train, y_train)
    test = get_scorer(scoring)(model, X_test, y_test)
    imp = permutation_importance(model, X_test, y_test, scoring=scoring, n_repeats=5, random_state=42)
    importance = pd.DataFrame({"Column": features, "Importance": imp.importances_mean})
    return {"table": table, "best": best, "metric": scoring, "test": round(float(test), 3),
            "importance": importance.sort_values("Importance", ascending=False)}

import os
from datetime import date, timedelta

import pandas as pd
import psycopg2
import streamlit as st


st.set_page_config(
    page_title="Weather Lakehouse Dashboard",
    page_icon="W",
    layout="wide",
)


POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5433")
POSTGRES_DB = os.getenv("POSTGRES_DB", "weather_dw")
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
REFRESH_SECONDS = int(os.getenv("DASHBOARD_REFRESH_SECONDS", "60"))


st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .dashboard-kicker {
        text-transform: uppercase;
        letter-spacing: 0.18em;
        color: #946c00;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .dashboard-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #102542;
        margin-bottom: 0.3rem;
    }
    .dashboard-subtitle {
        color: #46627f;
        font-size: 1rem;
        margin-bottom: 1.4rem;
    }
    .dashboard-panel {
        background: linear-gradient(135deg, #fff8e8 0%, #f5fbff 100%);
        border: 1px solid #e3edf5;
        border-radius: 18px;
        color: #102542;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_connection():
    return psycopg2.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def run_query(query: str, params=None) -> pd.DataFrame:
    with get_connection() as conn:
        return pd.read_sql_query(query, conn, params=params)


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def load_bronze(limit: int) -> pd.DataFrame:
    return run_query(
        """
        SELECT
            id,
            kafka_key,
            source,
            kafka_timestamp,
            ingested_at,
            raw_json
        FROM bronze.weather_raw
        ORDER BY ingested_at DESC
        LIMIT %s;
        """,
        params=(limit,),
    )


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def load_bronze_ingestion() -> pd.DataFrame:
    return run_query(
        """
        SELECT
            DATE_TRUNC('hour', ingested_at) AS hour_bucket,
            COUNT(*) AS row_count
        FROM bronze.weather_raw
        GROUP BY 1
        ORDER BY 1;
        """
    )


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def load_silver(location: str | None, start_date: date, end_date: date) -> pd.DataFrame:
    filters = [
        "last_updated::date BETWEEN %(start_date)s AND %(end_date)s",
    ]
    params = {
        "start_date": start_date,
        "end_date": end_date,
    }

    if location != "All":
        filters.append("location_name = %(location)s")
        params["location"] = location

    query = f"""
        SELECT
            id,
            location_name,
            region,
            country,
            last_updated,
            temp_c,
            humidity,
            wind_kph,
            pressure_mb,
            precip_mm,
            cloud,
            uv,
            condition_text,
            ingested_at
        FROM silver.weather_current_clean
        WHERE {' AND '.join(filters)}
        ORDER BY last_updated DESC;
    """

    return run_query(query, params=params)


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def load_gold(location: str | None, start_date: date, end_date: date) -> pd.DataFrame:
    filters = [
        "f.observation_time::date BETWEEN %(start_date)s AND %(end_date)s",
    ]
    params = {
        "start_date": start_date,
        "end_date": end_date,
    }

    if location != "All":
        filters.append("l.location_name = %(location)s")
        params["location"] = location

    query = f"""
        SELECT
            f.weather_id,
            f.observation_time,
            l.location_name,
            l.region,
            l.country,
            c.condition_text,
            f.temp_c,
            f.feelslike_c,
            f.humidity,
            f.wind_kph,
            f.pressure_mb,
            f.precip_mm,
            f.cloud,
            f.uv,
            f.visibility_km,
            f.ingested_at
        FROM gold.fact_weather_current f
        JOIN gold.dim_location l
            ON f.location_id = l.location_id
        LEFT JOIN gold.dim_condition c
            ON f.condition_id = c.condition_id
        WHERE {' AND '.join(filters)}
        ORDER BY f.observation_time DESC;
    """

    return run_query(query, params=params)


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def load_location_options() -> list[str]:
    options_df = run_query(
        """
        SELECT DISTINCT location_name
        FROM gold.dim_location
        WHERE location_name IS NOT NULL
        ORDER BY location_name;
        """
    )
    return ["All"] + options_df["location_name"].tolist()


@st.cache_data(ttl=REFRESH_SECONDS, show_spinner=False)
def load_date_bounds() -> tuple[date, date]:
    bounds_df = run_query(
        """
        SELECT
            MIN(observation_time)::date AS min_date,
            MAX(observation_time)::date AS max_date
        FROM gold.fact_weather_current;
        """
    )

    row = bounds_df.iloc[0]
    min_date = row["min_date"] or date.today() - timedelta(days=7)
    max_date = row["max_date"] or date.today()
    return min_date, max_date


def render_header():
    st.markdown('<div class="dashboard-kicker">Streaming Weather Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="dashboard-title">Bronze, Silver, Gold Monitoring</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="dashboard-subtitle">Explore raw ingestion, cleaned weather records, and star-schema facts from your PostgreSQL data warehouse.</div>',
        unsafe_allow_html=True,
    )


def render_sidebar():
    st.sidebar.header("Dashboard Controls")
    st.sidebar.caption("Use the warehouse-backed filters below to focus the charts.")

    min_date, max_date = load_date_bounds()
    locations = load_location_options()

    selected_location = st.sidebar.selectbox("Location", locations, index=0)
    selected_dates = st.sidebar.date_input(
        "Observation date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
    else:
        start_date = end_date = selected_dates

    bronze_limit = st.sidebar.slider("Bronze table preview rows", min_value=5, max_value=100, value=20, step=5)
    if st.sidebar.button("Refresh now", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.write("Connection")
    st.sidebar.code(f"{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}")
    st.sidebar.caption(f"Cached for {REFRESH_SECONDS} seconds")

    return selected_location, start_date, end_date, bronze_limit


def show_empty_message(layer_name: str):
    st.info(f"No rows were found for the {layer_name} layer with the current filters.")


def render_bronze_tab(bronze_df: pd.DataFrame, bronze_ingestion_df: pd.DataFrame):
    st.markdown('<div class="dashboard-panel">Bronze shows the raw WeatherAPI payloads as they land from Kafka before transformation.</div>', unsafe_allow_html=True)

    metric_cols = st.columns(4)
    metric_cols[0].metric("Rows Previewed", f"{len(bronze_df):,}")
    metric_cols[1].metric("Unique Kafka Keys", f"{bronze_df['kafka_key'].nunique() if not bronze_df.empty else 0:,}")
    metric_cols[2].metric("Latest Source", bronze_df.iloc[0]["source"] if not bronze_df.empty else "-")
    metric_cols[3].metric("Latest Ingested At", bronze_df.iloc[0]["ingested_at"].strftime("%Y-%m-%d %H:%M") if not bronze_df.empty else "-")

    left_col, right_col = st.columns([1.15, 0.85])
    with left_col:
        st.subheader("Raw Ingestion Trend")
        if bronze_ingestion_df.empty:
            show_empty_message("bronze")
        else:
            bronze_chart = bronze_ingestion_df.rename(columns={"hour_bucket": "Hour", "row_count": "Rows"}).set_index("Hour")
            st.line_chart(bronze_chart)

    with right_col:
        st.subheader("Source Breakdown")
        if bronze_df.empty:
            show_empty_message("bronze")
        else:
            source_df = bronze_df["source"].value_counts().rename_axis("source").reset_index(name="rows")
            st.bar_chart(source_df.set_index("source"))

    st.subheader("Latest Bronze Records")
    if bronze_df.empty:
        show_empty_message("bronze")
    else:
        preview_df = bronze_df.copy()
        preview_df["raw_json"] = preview_df["raw_json"].fillna("").str.slice(0, 180) + "..."
        st.dataframe(preview_df, use_container_width=True, hide_index=True)


def render_silver_tab(silver_df: pd.DataFrame):
    st.markdown('<div class="dashboard-panel">Silver contains flattened, cleaned weather records that are ready for analysis.</div>', unsafe_allow_html=True)

    if silver_df.empty:
        show_empty_message("silver")
        return

    latest_row = silver_df.iloc[0]
    metric_cols = st.columns(4)
    metric_cols[0].metric("Latest Temp (C)", f"{latest_row['temp_c']:.1f}")
    metric_cols[1].metric("Humidity (%)", f"{latest_row['humidity']}")
    metric_cols[2].metric("Wind (kph)", f"{latest_row['wind_kph']:.1f}")
    metric_cols[3].metric("Condition", latest_row["condition_text"])

    trend_cols = st.columns(2)
    with trend_cols[0]:
        st.subheader("Temperature Over Time")
        temp_df = silver_df.sort_values("last_updated")[["last_updated", "temp_c"]].set_index("last_updated")
        st.line_chart(temp_df)

    with trend_cols[1]:
        st.subheader("Humidity Over Time")
        humidity_df = silver_df.sort_values("last_updated")[["last_updated", "humidity"]].set_index("last_updated")
        st.line_chart(humidity_df)

    analysis_cols = st.columns(2)
    with analysis_cols[0]:
        st.subheader("Condition Frequency")
        condition_df = silver_df["condition_text"].value_counts().rename_axis("condition_text").reset_index(name="rows")
        st.bar_chart(condition_df.set_index("condition_text"))

    with analysis_cols[1]:
        st.subheader("Pressure vs Wind Snapshot")
        scatter_df = silver_df[["pressure_mb", "wind_kph", "location_name", "last_updated"]].copy()
        st.scatter_chart(scatter_df, x="pressure_mb", y="wind_kph", color=None, size=None)

    st.subheader("Cleaned Silver Records")
    st.dataframe(
        silver_df[
            [
                "location_name",
                "country",
                "last_updated",
                "temp_c",
                "humidity",
                "wind_kph",
                "pressure_mb",
                "precip_mm",
                "condition_text",
                "ingested_at",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


def render_gold_tab(gold_df: pd.DataFrame):
    st.markdown('<div class="dashboard-panel">Gold models the warehouse for reporting with dimensions and fact tables in a star schema.</div>', unsafe_allow_html=True)

    if gold_df.empty:
        show_empty_message("gold")
        return

    latest_row = gold_df.iloc[0]
    metric_cols = st.columns(5)
    metric_cols[0].metric("Fact Rows", f"{len(gold_df):,}")
    metric_cols[1].metric("Locations", f"{gold_df['location_name'].nunique():,}")
    metric_cols[2].metric("Latest Feels Like (C)", f"{latest_row['feelslike_c']:.1f}")
    metric_cols[3].metric("Latest Visibility (km)", f"{latest_row['visibility_km']:.1f}")
    metric_cols[4].metric("Latest UV", f"{latest_row['uv']:.1f}")

    chart_cols = st.columns(2)
    with chart_cols[0]:
        st.subheader("Fact Temperature Trend")
        trend_df = gold_df.sort_values("observation_time")[["observation_time", "temp_c"]].set_index("observation_time")
        st.line_chart(trend_df)

    with chart_cols[1]:
        st.subheader("Condition Distribution")
        gold_condition_df = gold_df["condition_text"].fillna("Unknown").value_counts().rename_axis("condition_text").reset_index(name="rows")
        st.bar_chart(gold_condition_df.set_index("condition_text"))

    detail_cols = st.columns(2)
    with detail_cols[0]:
        st.subheader("Rain and Cloud Pattern")
        rain_df = gold_df.sort_values("observation_time")[["observation_time", "precip_mm", "cloud"]].set_index("observation_time")
        st.line_chart(rain_df)

    with detail_cols[1]:
        st.subheader("Location Snapshot")
        location_snapshot = (
            gold_df.groupby(["location_name", "country"], as_index=False)
            .agg(avg_temp_c=("temp_c", "mean"), avg_humidity=("humidity", "mean"), avg_wind_kph=("wind_kph", "mean"))
            .sort_values("avg_temp_c", ascending=False)
        )
        st.dataframe(location_snapshot, use_container_width=True, hide_index=True)

    st.subheader("Star Schema Fact View")
    st.dataframe(
        gold_df[
            [
                "observation_time",
                "location_name",
                "country",
                "condition_text",
                "temp_c",
                "feelslike_c",
                "humidity",
                "wind_kph",
                "pressure_mb",
                "precip_mm",
                "cloud",
                "uv",
                "visibility_km",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


def main():
    render_header()
    selected_location, start_date, end_date, bronze_limit = render_sidebar()

    try:
        bronze_df = load_bronze(bronze_limit)
        bronze_ingestion_df = load_bronze_ingestion()
        silver_df = load_silver(selected_location, start_date, end_date)
        gold_df = load_gold(selected_location, start_date, end_date)
    except Exception as exc:
        st.error("The dashboard could not connect to PostgreSQL.")
        st.exception(exc)
        st.stop()

    overview_cols = st.columns(3)
    overview_cols[0].metric("Bronze Rows Shown", f"{len(bronze_df):,}")
    overview_cols[1].metric("Silver Rows In Filter", f"{len(silver_df):,}")
    overview_cols[2].metric("Gold Rows In Filter", f"{len(gold_df):,}")

    bronze_tab, silver_tab, gold_tab = st.tabs(["Bronze Layer", "Silver Layer", "Gold Layer"])

    with bronze_tab:
        render_bronze_tab(bronze_df, bronze_ingestion_df)

    with silver_tab:
        render_silver_tab(silver_df)

    with gold_tab:
        render_gold_tab(gold_df)


if __name__ == "__main__":
    main()

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="E-Commerce Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
div[data-testid="metric-container"] {
    border: 1px solid #e0e4ef;
    border-radius: 10px;
    padding: 12px 16px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    font-size: 1.15rem !important;
    font-weight: 700 !important;
}
div[data-testid="metric-container"] label {
    font-size: 0.7rem !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}
div[data-testid="metric-container"] div[data-testid="stMetricDelta"] {
    font-size: 0.7rem !important;
}
.section-header {
    font-size: 0.95rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    border-left: 3px solid #4f7cff;
    padding-left: 10px;
    margin: 22px 0 12px 0;
}
.page-title {
    font-size: 1.9rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
}
.page-subtitle {
    font-size: 0.88rem;
    margin-top: 4px;
    opacity: 0.55;
}
.insight-box {
    border-left: 4px solid #4f7cff;
    border-radius: 10px;
    padding: 14px 18px;
    margin-top: 12px;
    font-size: 0.87rem;
    line-height: 1.7;
}
hr { border: none; border-top: 1px solid #e8e8e8; margin: 20px 0; }
.q-badge {
    display: inline-block;
    background: #eef2ff;
    color: #4f7cff;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    padding: 3px 10px;
    border-radius: 20px;
    border: 1px solid #c7d4ff;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PLOTLY THEME
# ─────────────────────────────────────────────
PLOTLY_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="sans-serif", color="#333333", size=12),
    colorway=["#4f7cff", "#38d9a9", "#ff6b6b", "#ffd43b", "#cc5de8", "#20c997"],
)
GRID = "#e8eaef"

def apply_theme(fig, height=None, extra=None):
    kwargs = dict(**PLOTLY_BASE)
    if height:
        kwargs["height"] = height
    if extra:
        kwargs.update(extra)
    fig.update_layout(**kwargs)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig

ACCENT_BLUE   = "#4f7cff"
ACCENT_GREEN  = "#38d9a9"
ACCENT_RED    = "#ff6b6b"
ACCENT_YELLOW = "#ffd43b"

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="Memuat dan memproses data...")
def load_data():
    orders               = pd.read_csv("./dataset/orders_dataset.csv")
    order_items          = pd.read_csv("./dataset/order_items_dataset.csv")
    order_payments       = pd.read_csv("./dataset/order_payments_dataset.csv")
    order_reviews        = pd.read_csv("./dataset/order_reviews_dataset.csv")
    customers            = pd.read_csv("./dataset/customers_dataset.csv")
    products             = pd.read_csv("./dataset/products_dataset.csv")
    sellers              = pd.read_csv("./dataset/sellers_dataset.csv")
    category_translation = pd.read_csv("./dataset/product_category_name_translation.csv")

    payments_agg = order_payments.groupby("order_id").agg(
        payment_type=("payment_type", lambda x: x.mode()[0]),
        payment_installments=("payment_installments", "max"),
        payment_value=("payment_value", "sum"),
    ).reset_index()

    reviews_clean = (
        order_reviews.sort_values("review_answer_timestamp")
        .drop_duplicates("order_id", keep="last")
        [["order_id", "review_score", "review_comment_message"]]
    )

    df = orders.merge(customers, on="customer_id", how="left")
    df = df.merge(order_items, on="order_id", how="left")
    df = df.merge(products, on="product_id", how="left")
    df = df.merge(category_translation, on="product_category_name", how="left")
    df = df.merge(sellers, on="seller_id", how="left")
    df = df.merge(payments_agg, on="order_id", how="left")
    df = df.merge(reviews_clean, on="order_id", how="left")

    for col in ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
                "order_delivered_customer_date", "order_estimated_delivery_date", "shipping_limit_date"]:
        df[col] = pd.to_datetime(df[col])

    df["order_item_id"] = df["order_item_id"].astype("Int64")
    df = df[df["order_item_id"].notna()].copy()
    df["product_category_name"]         = df["product_category_name"].fillna("unknown")
    df["product_category_name_english"] = df["product_category_name_english"].fillna("unknown")
    df = df[df["payment_type"] != "not_defined"].copy()
    df = df[df["payment_type"].notna()].copy()
    return df

df = load_data()

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 0 20px 0;'>
        <div style='font-size:1.35rem; font-weight:700;'>🛒 E-Commerce Analytics</div>
        <div style='font-size:0.78rem; margin-top:3px; opacity:0.5;'>E-Commerce Intelligence Dashboard</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<div style='font-size:0.72rem;letter-spacing:0.08em;text-transform:uppercase;margin-bottom:8px;'>Filter Data</div>", unsafe_allow_html=True)

    # Filter rentang tanggal
    min_date = df["order_purchase_timestamp"].min().date()
    max_date = df["order_purchase_timestamp"].max().date()
    date_range = st.date_input(
        "Rentang Tanggal Order",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    # Filter state pelanggan
    all_states = sorted(df["customer_state"].dropna().unique().tolist())
    selected_states = st.multiselect(
        "Negara Bagian Pelanggan",
        options=all_states,
        default=[],
        placeholder="Semua negara bagian",
    )

    # Filter metode pembayaran
    all_payments = sorted(df["payment_type"].dropna().unique().tolist())
    selected_payments = st.multiselect(
        "Metode Pembayaran",
        options=all_payments,
        default=[],
        placeholder="Semua metode",
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem;line-height:1.6;'>
        Oleh: Gisella Serafina (ID Dicoding: gisellaserafina)<br>
    </div>
    """, unsafe_allow_html=True)

df_filtered = df.copy()

# filter tanggal
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_date, end_date = date_range
    df_filtered = df_filtered[
        (df_filtered["order_purchase_timestamp"].dt.date >= start_date) &
        (df_filtered["order_purchase_timestamp"].dt.date <= end_date)
    ]

# filter state
if selected_states:
    df_filtered = df_filtered[df_filtered["customer_state"].isin(selected_states)]

# filter metode pembayaran
if selected_payments:
    df_filtered = df_filtered[df_filtered["payment_type"].isin(selected_payments)]

# ─────────────────────────────────────────────
# HEADER & TABS
# ─────────────────────────────────────────────
st.markdown('<div class="page-title">🛒 E-Commerce Analytics Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Brazilian Olist Marketplace · 2016 – 2018</div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Overview",
    "📈 Tren Penjualan",
    "🚚 Keterlambatan & Kepuasan",
    "🏆 Performa Kategori",
    "👥 Segmentasi RFM",
])

# ─────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────
def show_overview_metrics(df_f):
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Order",      f"{df_f['order_id'].nunique():,}")
    c2.metric("Total Revenue",    f"R${df_f['price'].sum()/1e6:.2f}M")
    c3.metric("Avg Review Score", f"{df_f['review_score'].mean():.2f} ⭐")
    c4.metric("Produk Unik",      f"{df_f['product_id'].nunique():,}")
    c5.metric("Seller Aktif",     f"{df_f['seller_id'].nunique():,}")
    c6.metric("Pelanggan Unik",   f"{df_f['customer_unique_id'].nunique():,}")

def chart(fig):
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# PAGE: OVERVIEW
# ─────────────────────────────────────────────
with tab1:
    show_overview_metrics(df_filtered)
    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown('<div class="section-header">Tren Revenue Bulanan</div>', unsafe_allow_html=True)
    df_trend = df_filtered[df_filtered["order_status"] == "delivered"].copy()
    df_trend["ym"] = df_trend["order_purchase_timestamp"].dt.to_period("M")
    monthly = df_trend.groupby("ym").agg(revenue=("price","sum")).reset_index()
    monthly = monthly[(monthly["ym"] >= "2017-01") & (monthly["ym"] <= "2018-08")]
    monthly["ym_str"] = monthly["ym"].astype(str)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["ym_str"], y=monthly["revenue"],
        fill="tozeroy", fillcolor="rgba(79,124,255,0.12)",
        line=dict(color=ACCENT_BLUE, width=2.5),
        mode="lines+markers", marker=dict(size=5, color=ACCENT_BLUE),
        hovertemplate="<b>%{x}</b><br>Revenue: R$%{y:,.0f}<extra></extra>",
    ))
    apply_theme(fig, height=300, extra=dict(showlegend=False))
    fig.update_yaxes(tickformat=",.0f")
    chart(fig)

    st.markdown("<hr>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown('<div class="section-header">Top 5 Kategori by Revenue</div>', unsafe_allow_html=True)
        top_cat = (df_filtered.groupby("product_category_name_english")["price"]
                   .sum().sort_values(ascending=False).head(5).reset_index())
        top_cat.columns = ["kategori", "revenue"]
        fig3 = px.bar(top_cat, x="revenue", y="kategori", orientation="h",
                      color="revenue",
                      color_continuous_scale=[[0,"#1a2a4a"],[1,ACCENT_BLUE]],
                      text=top_cat["revenue"].apply(lambda x: f"R${x/1e6:.2f}M"))
        fig3.update_traces(textposition="outside", textfont=dict(color="#555555", size=10))
        apply_theme(fig3, height=280, extra=dict(showlegend=False, coloraxis_showscale=False))
        fig3.update_yaxes(categoryorder="total ascending")
        chart(fig3)

    with col_b:
        st.markdown('<div class="section-header">Distribusi Metode Pembayaran</div>', unsafe_allow_html=True)
        pay = df_filtered["payment_type"].value_counts().reset_index()
        pay.columns = ["tipe", "jumlah"]
        fig4 = px.bar(pay, x="jumlah", y="tipe", orientation="h",
                      color="jumlah",
                      color_continuous_scale=[[0,"#1a3a2a"],[1,ACCENT_GREEN]],
                      text=pay["jumlah"].apply(lambda x: f"{x:,}"))
        fig4.update_traces(textposition="outside", textfont=dict(color="#555555", size=10))
        apply_theme(fig4, height=280, extra=dict(showlegend=False, coloraxis_showscale=False))
        fig4.update_yaxes(categoryorder="total ascending")
        chart(fig4)

# ─────────────────────────────────────────────
# PAGE: Q1 — TREN PENJUALAN
# ─────────────────────────────────────────────
with tab2:
    st.markdown('<div class="q-badge">PERTANYAAN BISNIS 01</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Tren Jumlah Order & Pendapatan</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Bagaimana tren jumlah order dan total pendapatan bulanan selama periode 2017–2018, dan pada bulan apa penjualan mencapai puncaknya?</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    df_q1 = df_filtered[df_filtered["order_status"] == "delivered"].copy()
    df_q1["ym"] = df_q1["order_purchase_timestamp"].dt.to_period("M")
    monthly = (df_q1.groupby("ym")
               .agg(jumlah_order=("order_id","nunique"), total_revenue=("price","sum"))
               .reset_index())
    monthly = monthly[(monthly["ym"] >= "2017-01") & (monthly["ym"] <= "2018-08")]
    monthly["ym_str"] = monthly["ym"].astype(str)

    col_ctrl1, _ = st.columns([2, 1])
    with col_ctrl1:
        metrik = st.radio("Tampilkan metrik", ["Keduanya", "Jumlah Order", "Total Revenue"], horizontal=True)

    st.markdown('<div class="section-header">Tren Bulanan Jan 2017 – Agu 2018</div>', unsafe_allow_html=True)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if metrik in ["Keduanya", "Jumlah Order"]:
        fig.add_trace(go.Bar(
            x=monthly["ym_str"], y=monthly["jumlah_order"],
            name="Jumlah Order", marker_color=ACCENT_BLUE, opacity=0.75,
            hovertemplate="<b>%{x}</b><br>Order: %{y:,}<extra></extra>",
        ), secondary_y=False)
    if metrik in ["Keduanya", "Total Revenue"]:
        fig.add_trace(go.Scatter(
            x=monthly["ym_str"], y=monthly["total_revenue"],
            name="Total Revenue (R$)", mode="lines+markers",
            line=dict(color=ACCENT_GREEN, width=2.5),
            marker=dict(size=6, color=ACCENT_GREEN),
            hovertemplate="<b>%{x}</b><br>Revenue: R$%{y:,.0f}<extra></extra>",
        ), secondary_y=True)

    if metrik == "Total Revenue":
        peak_row = monthly.loc[monthly["total_revenue"].idxmax()]
        fig.add_annotation(
            x=peak_row["ym_str"], y=peak_row["total_revenue"],
            text=f"🏆 Peak<br>R${peak_row['total_revenue']/1e6:.2f}M",
            showarrow=True, arrowhead=2, arrowcolor="#e67e00",
            font=dict(color="#e67e00", size=11),
            bgcolor="rgba(255,250,230,0.9)", bordercolor="#e67e00", borderwidth=1,
            borderpad=6, ax=0, ay=-50, secondary_y=True,
        )
    apply_theme(fig, height=420, extra=dict(
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    bgcolor="rgba(255,255,255,0)", font=dict(color="#333333")),
    ))
    fig.update_yaxes(title_text="Jumlah Order", secondary_y=False, color=ACCENT_BLUE)
    fig.update_yaxes(title_text="Total Revenue (R$)", secondary_y=True,
                     color=ACCENT_GREEN, tickformat=",.0f", gridcolor="rgba(0,0,0,0)")
    chart(fig)

    st.markdown('<div class="section-header">Perbandingan Bulan yang Sama — 2017 vs 2018</div>', unsafe_allow_html=True)
    monthly["year"]  = monthly["ym"].dt.year
    monthly["month"] = monthly["ym"].dt.month
    monthly["month_name"] = pd.to_datetime(monthly["month"], format="%m").dt.strftime("%b")
    m2017 = monthly[monthly["year"] == 2017]
    m2018 = monthly[monthly["year"] == 2018]
    compare = m2017.merge(m2018, on="month", suffixes=("_2017","_2018"), how="inner")

    fig_yoy = go.Figure()
    fig_yoy.add_trace(go.Bar(x=compare["month_name_2017"], y=compare["jumlah_order_2017"],
                             name="2017", marker_color=ACCENT_BLUE, opacity=0.8))
    fig_yoy.add_trace(go.Bar(x=compare["month_name_2018"], y=compare["jumlah_order_2018"],
                             name="2018", marker_color=ACCENT_GREEN, opacity=0.8))
    apply_theme(fig_yoy, height=320, extra=dict(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    bgcolor="rgba(255,255,255,0)", font=dict(color="#333333")),
    ))
    chart(fig_yoy)

    st.markdown("""
    <div class="insight-box">
        <strong>💡 Insight:</strong><br>
        Tren order dan revenue menunjukkan pertumbuhan konsisten sepanjang periode analisis. Puncak tertinggi terjadi pada
        <strong>November 2017</strong> dengan hampir 7.300 order dan revenue mendekati R$1 juta, momen yang kemungkinan besar
        dipicu oleh <strong>Black Friday</strong>, salah satu periode belanja terbesar di Brasil. Setelah puncak tersebut,
        volume transaksi tidak kembali ke level sebelumnya, melainkan menstabilkan diri di angka yang lebih tinggi,
        mengindikasikan pertumbuhan organik yang berkelanjutan bukan sekadar lonjakan musiman.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE: Q2 — KETERLAMBATAN & KEPUASAN
# ─────────────────────────────────────────────
with tab3:
    st.markdown('<div class="q-badge">PERTANYAAN BISNIS 02</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Keterlambatan Pengiriman & Kepuasan Pelanggan</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Bagaimana hubungan antara keterlambatan pengiriman dan skor ulasan pelanggan, dan kategori produk mana yang paling sering mengalami keterlambatan?</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    df_q2 = df_filtered[df_filtered["order_delivered_customer_date"].notna()].copy()
    df_q2["delay_days"] = (
        df_q2["order_delivered_customer_date"] - df_q2["order_estimated_delivery_date"]
    ).dt.days
    df_q2["status_pengiriman"] = df_q2["delay_days"].apply(
        lambda x: "Terlambat" if x > 0 else "Tepat / Lebih Cepat"
    )

    late_count       = (df_q2["delay_days"] > 0).sum()
    total_delivered  = len(df_q2)
    late_pct         = late_count / total_delivered * 100
    avg_delay_late   = df_q2[df_q2["delay_days"] > 0]["delay_days"].mean()
    avg_review_late  = df_q2[df_q2["delay_days"] > 0]["review_score"].mean()
    avg_review_ontime= df_q2[df_q2["delay_days"] <= 0]["review_score"].mean()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Delivered",       f"{total_delivered:,}")
    k2.metric("Order Terlambat",       f"{late_count:,}", f"{late_pct:.1f}% dari total", delta_color="inverse")
    k3.metric("Rata-rata Hari Telat",  f"{avg_delay_late:.1f} hari")
    k4.metric("Avg Score (Terlambat)", f"{avg_review_late:.2f} ⭐",
              f"-{avg_review_ontime - avg_review_late:.2f} vs tepat waktu", delta_color="normal")
    k5.metric("Avg Score (Tepat)",     f"{avg_review_ontime:.2f} ⭐")

    st.markdown("<hr>", unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2], gap="large")

    with col1:
        st.markdown('<div class="section-header">Review Score per Status</div>', unsafe_allow_html=True)
        review_avg = df_q2.groupby("status_pengiriman")["review_score"].mean().reset_index()
        fig_bar = px.bar(
            review_avg, x="status_pengiriman", y="review_score",
            color="status_pengiriman",
            color_discrete_map={"Terlambat": ACCENT_RED, "Tepat / Lebih Cepat": ACCENT_GREEN},
            text=review_avg["review_score"].apply(lambda x: f"{x:.2f}"),
        )
        fig_bar.update_traces(textposition="outside",
                              textfont=dict(color="#333333", size=13))
        apply_theme(fig_bar, height=320, extra=dict(showlegend=False))
        fig_bar.update_yaxes(range=[0, 5.4], title="Avg Review Score")
        fig_bar.update_xaxes(title="")
        chart(fig_bar)

    with col2:
        st.markdown('<div class="section-header">Distribusi Review Score: Terlambat vs Tepat Waktu</div>', unsafe_allow_html=True)
        score_dist = (df_q2.groupby(["status_pengiriman","review_score"])
                      .size().reset_index(name="count"))
        fig_dist = px.bar(
            score_dist, x="review_score", y="count",
            color="status_pengiriman", barmode="group",
            color_discrete_map={"Terlambat": ACCENT_RED, "Tepat / Lebih Cepat": ACCENT_GREEN},
        )
        apply_theme(fig_dist, height=320, extra=dict(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                        bgcolor="rgba(255,255,255,0)", font=dict(color="#333333")),
        ))
        fig_dist.update_xaxes(title="Review Score", tickvals=[1,2,3,4,5])
        fig_dist.update_yaxes(title="Jumlah Order")
        chart(fig_dist)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Top Kategori dengan % Keterlambatan Tertinggi</div>', unsafe_allow_html=True)

    col_ctrl, _ = st.columns([1, 3])
    with col_ctrl:
        top_n = st.slider("Tampilkan top N kategori", 5, 20, 10)

    cat_count  = df_q2.groupby("product_category_name_english")["order_id"].count()
    valid_cats = cat_count[cat_count >= 100].index
    late_by_cat = (
        df_q2[df_q2["product_category_name_english"].isin(valid_cats)]
        .groupby("product_category_name_english")
        .apply(lambda x: pd.Series({
            "pct_terlambat":   (x["delay_days"] > 0).sum() / len(x) * 100,
            "jumlah_terlambat":(x["delay_days"] > 0).sum(),
            "avg_review":      x["review_score"].mean(),
        }), include_groups=False)
        .sort_values("pct_terlambat", ascending=False)
        .head(top_n).reset_index()
    )

    fig_cat = px.bar(
        late_by_cat.sort_values("pct_terlambat"),
        x="pct_terlambat", y="product_category_name_english", orientation="h",
        color="avg_review",
        color_continuous_scale=[[0, ACCENT_RED],[0.5, ACCENT_YELLOW],[1, ACCENT_GREEN]],
        text=late_by_cat.sort_values("pct_terlambat")["pct_terlambat"].apply(lambda x: f"{x:.1f}%"),
        hover_data={"jumlah_terlambat": True, "avg_review": ":.2f"},
        labels={"product_category_name_english":"Kategori","pct_terlambat":"% Terlambat",
                "avg_review":"Avg Review Score","jumlah_terlambat":"Jumlah Terlambat"},
    )
    fig_cat.update_traces(textposition="outside", textfont=dict(color="#555555", size=10))
    apply_theme(fig_cat, height=max(350, top_n * 36), extra=dict(
        coloraxis_colorbar=dict(title="Avg Score", tickfont=dict(color="#555555")),
    ))
    fig_cat.update_xaxes(title="% Order Terlambat")
    fig_cat.update_yaxes(title="")
    chart(fig_cat)

    st.markdown("""
    <div class="insight-box">
        <strong>💡 Insight:</strong><br>
        Keterlambatan pengiriman memiliki dampak yang sangat nyata terhadap kepuasan pelanggan, order yang terlambat
        mendapatkan rata-rata review score <strong>2,26</strong>, jauh di bawah yang tepat waktu (<strong>4,21</strong>),
        selisih hampir <strong>2 poin</strong>. Kategori <strong>audio</strong> dan <strong>christmas_supplies</strong>
        mencatat persentase keterlambatan tertinggi (>10%), mengindikasikan tantangan spesifik dalam rantai pasokan
        produk-produk tersebut. Warna bar menunjukkan rata-rata review score (semakin merah, semakin rendah kepuasan pelanggannya).
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE: Q3 — PERFORMA KATEGORI
# ─────────────────────────────────────────────
with tab4:
    st.markdown('<div class="q-badge">PERTANYAAN BISNIS 03</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Performa Kategori Produk</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Apa saja 10 kategori produk dengan total pendapatan tertinggi, dan bagaimana perbandingan rata-rata nilai transaksi serta volume penjualannya?</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    df_q3 = df_filtered[df_filtered["order_status"] == "delivered"].copy()

    col_ctrl1, col_ctrl2 = st.columns([1, 1])
    with col_ctrl1:
        top_n_cat = st.slider("Tampilkan top N kategori", 5, 30, 10)
    with col_ctrl2:
        sort_by = st.selectbox("Urutkan berdasarkan", ["Total Revenue", "Volume Order", "Avg Harga"])

    cat_perf = (df_q3.groupby("product_category_name_english")
                .agg(total_revenue=("price","sum"), total_orders=("order_id","nunique"),
                     avg_price=("price","mean"), avg_review=("review_score","mean"))
                .reset_index())
    sort_col_map = {"Total Revenue":"total_revenue","Volume Order":"total_orders","Avg Harga":"avg_price"}
    cat_perf = cat_perf.sort_values(sort_col_map[sort_by], ascending=False).head(top_n_cat)

    st.markdown('<div class="section-header">Revenue, Volume, dan Harga per Kategori</div>', unsafe_allow_html=True)

    fig_cat = px.bar(
        cat_perf.sort_values("total_revenue"),
        x="total_revenue", y="product_category_name_english", orientation="h",
        color="total_orders",
        color_continuous_scale=[[0, "#adc2ff"], [0.5, ACCENT_BLUE], [1, "#1a2a6a"]],
        text=cat_perf.sort_values("total_revenue")["avg_price"].apply(lambda x: f"avg R${x:.0f}"),
        hover_data={"total_orders":True,"avg_price":":.0f","avg_review":":.2f"},
        labels={"total_revenue":"Total Revenue (R$)","product_category_name_english":"Kategori",
                "total_orders":"Jumlah Order","avg_price":"Avg Harga (R$)","avg_review":"Avg Review Score"},
    )
    fig_cat.update_traces(textposition="outside",
                          textfont=dict(color="#666666", size=9))
    apply_theme(fig_cat, height=max(380, top_n_cat * 38), extra=dict(
        coloraxis_colorbar=dict(title="Volume Order", tickfont=dict(color="#555555")),
    ))
    fig_cat.update_xaxes(title="Total Revenue (R$)", tickformat=",.0f")
    fig_cat.update_yaxes(title="", categoryorder="total ascending")
    chart(fig_cat)

    st.markdown("<hr>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown('<div class="section-header">Revenue vs Volume (Scatter)</div>', unsafe_allow_html=True)
        fig_sc = px.scatter(
            cat_perf, x="total_orders", y="total_revenue",
            size="avg_price", color="avg_review",
            color_continuous_scale=[[0,ACCENT_RED],[0.5,ACCENT_YELLOW],[1,ACCENT_GREEN]],
            hover_name="product_category_name_english", size_max=40,
            labels={"total_orders":"Volume Order","total_revenue":"Total Revenue (R$)",
                    "avg_price":"Avg Harga","avg_review":"Avg Review Score"},
        )
        apply_theme(fig_sc, height=380, extra=dict(
            coloraxis_colorbar=dict(title="Avg Score", tickfont=dict(color="#555555")),
        ))
        fig_sc.update_xaxes(title="Volume Order")
        fig_sc.update_yaxes(title="Total Revenue (R$)", tickformat=",.0f")
        chart(fig_sc)

    with col_b:
        st.markdown('<div class="section-header">Rata-rata Harga per Kategori</div>', unsafe_allow_html=True)
        cat_price = cat_perf.sort_values("avg_price", ascending=False)
        fig_price = px.bar(
            cat_price, x="product_category_name_english", y="avg_price",
            color="avg_price", color_continuous_scale=[[0,ACCENT_BLUE],[1,"#1a2a6a"]],
            text=cat_price["avg_price"].apply(lambda x: f"R${x:.0f}"),
        )
        fig_price.update_traces(textposition="outside", textfont=dict(color="#555555", size=9))
        apply_theme(fig_price, height=380, extra=dict(showlegend=False, coloraxis_showscale=False))
        fig_price.update_xaxes(title="", tickangle=-30)
        fig_price.update_yaxes(title="Avg Harga (R$)")
        chart(fig_price)

    st.markdown("""
    <div class="insight-box">
        <strong>💡 Insight:</strong><br>
        <strong>health_beauty</strong> mendominasi dengan total revenue lebih dari R$1,2 juta didukung volume order tertinggi kedua.
        Dua pola strategi terlihat jelas: kategori seperti <strong>bed_bath_table</strong> dan <strong>furniture_decor</strong>
        mengandalkan volume tinggi dengan harga rata-rata di bawah R$100, sementara <strong>watches_gifts</strong> dan
        <strong>cool_stuff</strong> mengandalkan harga premium (>R$164) dengan volume lebih kecil. Scatter plot memberikan
        dimensi tambahan untuk keputusan strategi per kategori.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PAGE: RFM
# ─────────────────────────────────────────────
with tab5:
    st.markdown('<div class="q-badge">ANALISIS LANJUTAN</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Segmentasi Pelanggan — RFM Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Recency · Frequency · Monetary — siapa pelanggan terbaik dan yang perlu perhatian?</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    @st.cache_data(show_spinner="Menghitung RFM...")
    def compute_rfm(df_input):
        df_r = df_input[df_input["order_status"] == "delivered"].copy()
        snapshot_date = df_r["order_purchase_timestamp"].max() + pd.Timedelta(days=1)
        rfm = df_r.groupby("customer_unique_id").agg(
            recency=("order_purchase_timestamp", lambda x: (snapshot_date - x.max()).days),
            frequency=("order_id", "nunique"),
            monetary=("price", "sum"),
        ).reset_index()
        rfm["R_score"] = pd.qcut(rfm["recency"], 4, labels=[4,3,2,1]).astype(int)
        rfm["F_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 4, labels=[1,2,3,4]).astype(int)
        rfm["M_score"] = pd.qcut(rfm["monetary"], 4, labels=[1,2,3,4]).astype(int)

        def seg(row):
            r, f, m = row["R_score"], row["F_score"], row["M_score"]
            if r >= 4 and f >= 4 and m >= 4:  return "Champions"
            elif r >= 3 and f >= 3:            return "Loyal Customers"
            elif r >= 4 and f <= 2:            return "New Customers"
            elif r >= 3 and f <= 2:            return "Potential Loyalists"
            elif r <= 2 and f >= 3:            return "At Risk"
            elif r == 1 and f == 1:            return "Lost"
            else:                              return "Need Attention"

        rfm["Segment"] = rfm.apply(seg, axis=1)
        return rfm

    rfm = compute_rfm(df)
    seg_summary = (rfm.groupby("Segment")
                   .agg(jumlah_customer=("customer_unique_id","count"),
                        avg_recency=("recency","mean"), avg_frequency=("frequency","mean"),
                        avg_monetary=("monetary","mean"))
                   .round(2).sort_values("jumlah_customer", ascending=False).reset_index())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Pelanggan",          f"{len(rfm):,}")
    k2.metric("Champions",                f"{seg_summary[seg_summary['Segment']=='Champions']['jumlah_customer'].values[0]:,}")
    k3.metric("At Risk + Need Attention", f"{seg_summary[seg_summary['Segment'].isin(['At Risk','Need Attention'])]['jumlah_customer'].sum():,}")
    k4.metric("Avg Monetary Champions",   f"R${seg_summary[seg_summary['Segment']=='Champions']['avg_monetary'].values[0]:.0f}")

    st.markdown("<hr>", unsafe_allow_html=True)

    SEGMENT_COLORS = {
        "Champions":          "#ffd43b",
        "Loyal Customers":    "#38d9a9",
        "New Customers":      "#4f7cff",
        "Potential Loyalists":"#74c0fc",
        "At Risk":            "#ff6b6b",
        "Need Attention":     "#fd7e14",
        "Lost":               "#6b7799",
    }

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<div class="section-header">Distribusi Pelanggan per Segmen</div>', unsafe_allow_html=True)
        fig_seg = px.bar(
            seg_summary.sort_values("jumlah_customer"),
            x="jumlah_customer", y="Segment", orientation="h",
            color="Segment", color_discrete_map=SEGMENT_COLORS,
            text=seg_summary.sort_values("jumlah_customer")["jumlah_customer"].apply(lambda x: f"{x:,}"),
        )
        fig_seg.update_traces(textposition="outside", textfont=dict(color="#555555", size=10))
        apply_theme(fig_seg, height=360, extra=dict(showlegend=False))
        fig_seg.update_xaxes(title="Jumlah Pelanggan")
        fig_seg.update_yaxes(title="")
        chart(fig_seg)

    with col2:
        st.markdown('<div class="section-header">Rata-rata Nilai Belanja per Segmen</div>', unsafe_allow_html=True)
        fig_mon = px.bar(
            seg_summary.sort_values("avg_monetary"),
            x="avg_monetary", y="Segment", orientation="h",
            color="Segment", color_discrete_map=SEGMENT_COLORS,
            text=seg_summary.sort_values("avg_monetary")["avg_monetary"].apply(lambda x: f"R${x:.0f}"),
        )
        fig_mon.update_traces(textposition="outside", textfont=dict(color="#555555", size=10))
        apply_theme(fig_mon, height=360, extra=dict(showlegend=False))
        fig_mon.update_xaxes(title="Avg Total Belanja (R$)")
        fig_mon.update_yaxes(title="")
        chart(fig_mon)

    st.markdown("<hr>", unsafe_allow_html=True)
    col3, col4 = st.columns(2, gap="large")

    with col3:
        st.markdown('<div class="section-header">Komposisi Segmen (Donut)</div>', unsafe_allow_html=True)
        fig_pie = px.pie(seg_summary, values="jumlah_customer", names="Segment",
                         color="Segment", color_discrete_map=SEGMENT_COLORS, hole=0.5)
        fig_pie.update_traces(textposition="outside", textinfo="percent+label",
                              textfont=dict(color="#c8cad8", size=11))
        apply_theme(fig_pie, height=340, extra=dict(showlegend=False, margin=dict(t=20,b=20,l=60,r=60)))
        chart(fig_pie)

    with col4:
        st.markdown('<div class="section-header">Recency vs Monetary per Segmen</div>', unsafe_allow_html=True)
        sample_rfm = rfm.sample(min(3000, len(rfm)), random_state=42)
        fig_scatter = px.scatter(
            sample_rfm, x="recency", y="monetary",
            color="Segment", color_discrete_map=SEGMENT_COLORS,
            opacity=0.5, hover_data=["frequency"],
            labels={"recency":"Recency (hari)","monetary":"Total Belanja (R$)","frequency":"Frekuensi"},
        )
        apply_theme(fig_scatter, height=340, extra=dict(
            legend=dict(font=dict(color="#333333", size=10), bgcolor="rgba(255,255,255,0)"),
        ))
        fig_scatter.update_xaxes(title="Recency (hari)")
        fig_scatter.update_yaxes(title="Total Belanja (R$)")
        chart(fig_scatter)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Ringkasan Statistik per Segmen</div>', unsafe_allow_html=True)
    display_df = seg_summary.copy()
    display_df.columns = ["Segmen","Jumlah Pelanggan","Avg Recency (hari)","Avg Frequency","Avg Monetary (R$)"]
    st.dataframe(
        display_df.style
            .format({"Jumlah Pelanggan":"{:,.0f}","Avg Recency (hari)":"{:.1f}",
                     "Avg Frequency":"{:.2f}","Avg Monetary (R$)":"R${:.2f}"})
            .background_gradient(subset=["Jumlah Pelanggan"], cmap="Blues")
            .set_properties(**{"font-family":"JetBrains Mono,monospace","font-size":"13px"}),
        use_container_width=True, hide_index=True,
    )

    st.markdown("""
    <div class="insight-box">
        <strong>💡 Insight:</strong><br>
        Segmen <strong>At Risk</strong> dan <strong>Need Attention</strong> bersama-sama mencakup hampir <strong>44%</strong>
        dari total pelanggan, keduanya adalah pelanggan yang pernah bertransaksi namun sudah lama tidak kembali dan menjadi
        prioritas utama kampanye re-engagement. Sebaliknya, segmen <strong>Champions</strong> hanya berjumlah ~1.749 pelanggan
        (1,9%) namun mencatatkan rata-rata belanja <strong>R$364</strong>, lebih dari dua kali lipat segmen lain.
        Dominasi pola <em>one-time purchase</em> menjadi sinyal kuat bahwa investasi pada strategi
        <strong>customer retention</strong> lebih krusial dibandingkan sekadar akuisisi pelanggan baru.
    </div>
    """, unsafe_allow_html=True)

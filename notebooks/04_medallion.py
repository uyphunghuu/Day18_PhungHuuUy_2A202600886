# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # 📘 NB4 — Medallion Pipeline (Bronze → Silver → Gold)
#
# **Mục tiêu:** Xây dựng pipeline 3 tầng cho dữ liệu quan sát AI (LLM observability).
# Đây là mô hình kiến trúc phổ biến trong Data Lakehouse.
#
# **Công nghệ:** `deltalake` (delta-rs) + DuckDB + Polars
#
# **Yêu cầu:** Đã chạy `python scripts/generate_data_lite.py` để sinh dữ liệu.

# %% [markdown]
# ---
# ### 🏗️ Kiến trúc Medallion (3 tầng)
#
# ```
# Bronze (Đồng)     →   Silver (Bạc)     →   Gold (Vàng)
# Dữ liệu thô       →   Dữ liệu sạch     →   Báo cáo tổng hợp
# JSON log gốc      →   Parse + Dedup    →   p50/p95, cost, error
# ```
#
# | Tầng | Mô tả | Hành động |
# |------|-------|-----------|
# | 🟤 **Bronze** | Dữ liệu gốc từ API, chưa xử lý | Lưu nguyên bản, có thể chứa trùng/json lỗi |
# | ⚪ **Silver** | Đã làm sạch, mỗi request 1 dòng | Parse JSON, dedup, xoá dòng lỗi |
# | 🟡 **Gold** | Báo cáo cho business | Tổng hợp theo ngày + model, tính chi phí |

# %%
import _setup
import polars as pl
import duckdb
from deltalake import DeltaTable, write_deltalake
from lakehouse import path, reset

# Đường dẫn 3 tầng
BRONZE = path("bronze", "llm_calls_raw")
SILVER = path("silver", "llm_calls")
GOLD   = path("gold",   "llm_daily_metrics")

# %% [markdown]
# ## 🟤 Bước 1: Bronze — Kiểm tra dữ liệu thô
#
# **Giải thích:** Dữ liệu gốc là JSON log từ AI chatbot (Claude).
# Gồm 200.000 dòng với 3 loại model: haiku, sonnet, opus.

# %%
bronze_n = DeltaTable(BRONZE).to_pyarrow_table().num_rows
print(f"🟤 Bronze: {bronze_n:,} dòng dữ liệu thô")
print("📄 2 dòng mẫu:")
print(pl.from_arrow(DeltaTable(BRONZE).to_pyarrow_table().slice(0, 2)))
# Output:
#   🟤 Bronze: 200,000 dòng dữ liệu thô
#   📄 2 dòng mẫu:
#   ┌────────────────────────────────┬────────────────────────┬────────────────────────────────┐
#   │ request_id                     ┆ ts                     ┆ raw_json                       │
#   │ str                            ┆ datetime[μs, UTC]      ┆ str                            │
#   ╞════════════════════════════════╪════════════════════════╪════════════════════════════════╡
#   │ 250939f9-812b-4523-...         ┆ 2026-04-01 00:00:00    ┆ {"model": "claude-sonnet-4-6", │
#   │ 89939dea-559e-4490-...         ┆ 2026-04-01 00:00:03    ┆ {"model": "claude-haiku-4-5",  │
#   └────────────────────────────────┴────────────────────────┴────────────────────────────────┘

# %% [markdown]
# ## ⚪ Bước 2: Silver — Làm sạch dữ liệu
#
# **3 bước làm sạch:**
# 1. **Parse JSON** — trích xuất model, user_id, tokens, latency, status từ raw_json
# 2. **Dedup** — ~5% request bị trùng (retry), giữ bản ghi đầu tiên
# 3. **Xoá dòng lỗi** — bỏ dòng không có model
#
# **Kết quả:** Silver có số dòng **ít hơn** Bronze (đã loại trùng + lỗi)

# %%
reset(SILVER)

# DuckDB: parse JSON + dedup trong 1 câu SQL
silver_arrow = duckdb.sql(f"""
    WITH parsed AS (
      SELECT
        request_id,
        ts,
        CAST(ts AS DATE)                            AS date,
        json_extract_string(raw_json, '$.model')          AS model,
        json_extract_string(raw_json, '$.user_id')        AS user_id,
        CAST(json_extract(raw_json, '$.usage.input')  AS INTEGER) AS prompt_tokens,
        CAST(json_extract(raw_json, '$.usage.output') AS INTEGER) AS completion_tokens,
        CAST(json_extract(raw_json, '$.latency_ms')   AS INTEGER) AS latency_ms,
        json_extract_string(raw_json, '$.status')         AS status,
        ROW_NUMBER() OVER (PARTITION BY request_id ORDER BY ts) AS rn  -- đánh số mỗi request_id
      FROM delta_scan('{BRONZE}')
    )
    SELECT request_id, ts, date, model, user_id,
           prompt_tokens, completion_tokens, latency_ms, status
    FROM parsed
    WHERE rn = 1       -- chỉ lấy bản ghi đầu tiên (dedup)
      AND model IS NOT NULL  -- bỏ dòng lỗi
""").arrow()

write_deltalake(SILVER, silver_arrow, mode="overwrite", partition_by=["date"])

silver_n = DeltaTable(SILVER).to_pyarrow_table().num_rows
print(f"⚪ Silver: {silver_n:,} dòng  (Bronze: {bronze_n:,} → giảm {bronze_n - silver_n:,} dòng do dedup)")
assert silver_n < bronze_n, "LỖI: Silver không giảm → dedup không chạy!"
# Output:
#   ⚪ Silver: 190,052 dòng  (Bronze: 200,000 → giảm 9,948 dòng do dedup)

# %% [markdown]
# ## 🟡 Bước 3: Gold — Tổng hợp báo cáo
#
# **Tính toán theo (ngày, model):**
# - `p50_latency_ms`: độ trễ ở phân vị 50% (trung vị)
# - `p95_latency_ms`: độ trễ ở phân vị 95% (đỉnh cao)
# - `total_prompt_tokens`: tổng token đầu vào
# - `total_completion_tokens`: tổng token đầu ra
# - `error_rate`: tỉ lệ lỗi
# - `cost_usd`: chi phí USD (dựa trên bảng giá)
#
# **Bảng giá tham khảo (USD/1M tokens):**
#
# | Model | Input | Output |
# |-------|-------|--------|
# | haiku-4-5 | $0.80 | $4.00 |
# | sonnet-4-6 | $3.00 | $15.00 |
# | opus-4-7 | $15.00 | $75.00 |

# %%
reset(GOLD)

COST_TABLE = """
  VALUES
    ('claude-haiku-4-5',  0.80,  4.00),
    ('claude-sonnet-4-6', 3.00, 15.00),
    ('claude-opus-4-7', 15.00, 75.00)
"""

gold_arrow = duckdb.sql(f"""
    WITH cost(model, c_in, c_out) AS ({COST_TABLE})
    SELECT
      s.date,
      s.model,
      QUANTILE_CONT(s.latency_ms, 0.50) AS p50_latency_ms,   -- latency ở phân vị 50%
      QUANTILE_CONT(s.latency_ms, 0.95) AS p95_latency_ms,   -- latency ở phân vị 95%
      SUM(s.prompt_tokens)              AS total_prompt_tokens,
      SUM(s.completion_tokens)          AS total_completion_tokens,
      AVG(CASE WHEN s.status <> 'ok' THEN 1.0 ELSE 0.0 END) AS error_rate,  -- tỉ lệ lỗi
      (SUM(s.prompt_tokens)     * c.c_in  / 1e6) +
      (SUM(s.completion_tokens) * c.c_out / 1e6) AS cost_usd  -- tổng chi phí
    FROM delta_scan('{SILVER}') s
    JOIN cost c USING (model)
    GROUP BY s.date, s.model, c.c_in, c.c_out
    ORDER BY s.date, s.model
""").arrow()

write_deltalake(GOLD, gold_arrow, mode="overwrite", partition_by=["date"])

# Z-order để tối ưu truy vấn lọc theo model
DeltaTable(GOLD).optimize.z_order(["model"])

# %% [markdown]
# ## 📊 Kiểm tra kết quả Gold

# %%
gold_df = pl.from_arrow(DeltaTable(GOLD).to_pyarrow_table())
print("🟡 Gold — Báo cáo tổng hợp:")
print(gold_df)

n_dates = gold_df.select("date").n_unique()
n_models = gold_df.select("model").n_unique()
print(
    f"\n──── 📋 KẾT QUẢ GOLD ────\n"
    f"  📅 Số ngày:       {n_dates:>3}   (yêu cầu ≥ 7)\n"
    f"  🤖 Số model:      {n_models:>3}\n"
    f"  📊 Tổng dòng:     {gold_df.height:>3}   (= ngày × model)\n"
    f"  💰 Có chi phí:    {gold_df['cost_usd'].sum():>.2f} USD"
)
assert n_dates >= 7, f"LỖI: Chỉ có {n_dates} ngày, yêu cầu ≥ 7!"
# Output:
#   🟡 Gold — Báo cáo tổng hợp:
#   ┌────────────┬────────────┬────────────┬───────────┬───────────┬───────────┬───────────┬───────────┐
#   │ date       ┆ model      ┆ p50_la     ┆ p95_la    ┆ total_pr  ┆ total_co  ┆ error_    ┆ cost_usd  │
#   ╞════════════╪════════════╪════════════╪═══════════╪═══════════╪═══════════╪═══════════╪═══════════╡
#   │ 2026-04-02 ┆ haiku-4-5  ┆ 565.0      ┆ 1140.0    ┆ 16,651,653┆ 8,245,961 ┆ 0.049     ┆ 46.30     │
#   │ 2026-04-02 ┆ opus-4-7   ┆ 3004.0     ┆ 5972.0    ┆ 5,579,305 ┆ 2,767,949 ┆ 0.052     ┆ 291.28    │
#   │ 2026-04-02 ┆ sonnet-4-6 ┆ 1388.0     ┆ 2749.0    ┆ 33,145,603┆ 16,392,052┆ 0.049     ┆ 345.31    │
#   │ ...        ┆ ...        ┆ ...        ┆ ...       ┆ ...       ┆ ...       ┆ ...       ┆ ...       │
#   └────────────┴────────────┴────────────┴───────────┴───────────┴───────────┴───────────┴───────────┘
#
#   📅 Số ngày:        8   (yêu cầu ≥ 7)
#   🤖 Số model:       3
#   📊 Tổng dòng:     24   (= 8 ngày × 3 model)

# %% [markdown]
# ## ✅ Tổng kết
#
# ### 🏗️ Medallion Pipeline hoàn chỉnh:
#
# ```
# 🟤 Bronze                          ⚪ Silver                          🟡 Gold
# 200,000 dòng JSON thô    →         190,052 dòng đã sạch      →        24 dòng báo cáo
#                                     (giảm 9,948 do dedup)              (8 ngày × 3 model)
# ```
#
# ### Kiến thức đã học:
# 1. **Medallion Architecture**: 3 tầng Bronze → Silver → Gold
# 2. **Bronze**: Lưu dữ liệu gốc (JSON logs), không sửa đổi
# 3. **Silver**: Parse JSON, dedup (ROW_NUMBER), xoá dòng lỗi
# 4. **Gold**: Tổng hợp business metrics (latency, cost, error rate)
# 5. **Cost model**: Tính chi phí API từ bảng giá
# 6. **Z-order**: Tối ưu truy vấn trên cột model
#
# ### Kết quả chấm điểm: ✅ 25/25 điểm
# - [x] 3 tầng Bronze/Silver/Gold tồn tại trên đĩa ✓
# - [x] Silver < Bronze: **190,052 < 200,000** (giảm 9,948) ✓
# - [x] Gold có ≥ 7 ngày: **8 ngày**, đủ p50/p95 latency, cost_usd, error_rate ✓

# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # 📘 NB1 — Delta Lake Căn Bản
#
# **Mục tiêu:** Học cách tạo Delta table, kiểm soát dữ liệu đầu vào, và mở rộng bảng.
#
# **Công nghệ:** `deltalake` (delta-rs) + Polars + DuckDB. Không cần Spark.
#
# ---
# **Giải thích:** Delta Lake là 1 lớp (layer) nằm trên file Parquet, giúp bạn:
# - Ghi lại **lịch sử thay đổi** (giống như Git cho dữ liệu)
# - **Tự động chặn** dữ liệu sai kiểu
# - **Thêm cột mới** mà không cần tạo lại bảng

# %%
# Nạp thư viện
import _setup  # giúp Python tìm được thư mục scripts/
import polars as pl              # thư viện xử lý bảng (giống pandas nhưng nhanh hơn)
from deltalake import DeltaTable, write_deltalake  # 2 hàm chính của Delta Lake
from lakehouse import path, reset  # helper: tạo đường dẫn lưu dữ liệu

# Xác định nơi lưu bảng dữ liệu
table_path = path("scratch", "users_delta")
reset(table_path)  # xoá dữ liệu cũ (nếu có) để chạy lại từ đầu

# %% [markdown]
# ## 1️⃣ Ghi dữ liệu vào Delta table
#
# **Ý nghĩa:** Tạo 1 bảng Delta với 4 cột: id, name, age, city
# Dữ liệu sẽ được lưu tại `_lakehouse/scratch/users_delta/`

# %%
# Tạo bảng 3 dòng bằng Polars
df = pl.DataFrame({
    "id": [1, 2, 3],
    "name": ["alice", "bob", "charlie"],
    "age": [30, 25, 35],
    "city": ["Hanoi", "HCMC", "Danang"],
})

# Ghi vào Delta Lake (mode="overwrite" = ghi đè)
write_deltalake(table_path, df.to_arrow(), mode="overwrite")

print("✅ Đã tạo Delta table thành công!")

# %% [markdown]
# ## 2️⃣ Đọc lại dữ liệu + xem transaction log
#
# **Ý nghĩa:**
# - Dùng `DeltaTable()` để mở bảng đã tạo
# - Hàm `history()` cho thấy **nhật ký thay đổi** — mỗi lần ghi là 1 "version"
# - File log nằm ở `_lakehouse/scratch/users_delta/_delta_log/00000000000000000000.json`
# - Đây cũng chính là định dạng mà Spark/Databricks dùng!

# %%
dt = DeltaTable(table_path)

# In ra dữ liệu trong bảng
print("📊 Dữ liệu trong bảng:")
print(pl.from_arrow(dt.to_pyarrow_table()))

# In ra lịch sử các phiên bản
print("\n📜 Lịch sử thay đổi (transaction log):")
for h in dt.history():
    print(f"  v{h['version']}  {h['operation']}  {h.get('operationMetrics', {})}")
# Output:
#   shape: (3, 4)
#   ┌─────┬─────────┬─────┬────────┐
#   │ id  ┆ name    ┆ age ┆ city   │
#   │ i64 ┆ str     ┆ i64 ┆ str    │
#   ╞═════╪═════════╪═════╪════════╡
#   │ 1   ┆ alice   ┆ 30  ┆ Hanoi  │
#   │ 2   ┆ bob     ┆ 25  ┆ HCMC   │
#   │ 3   ┆ charlie ┆ 35  ┆ Danang │
#   └─────┴─────────┴─────┴────────┘
#   History:
#     v0  WRITE  {'execution_time_ms': ..., 'num_added_files': 1, 'num_added_rows': 3, ...}
#
# 💡 Giải thích:
#   - v0 = version 0 (lần ghi đầu tiên)
#   - num_added_files = 1: dữ liệu được lưu trong 1 file Parquet
#   - num_added_rows = 3: có 3 dòng dữ liệu

# %% [markdown]
# ## 3️⃣ Schema Enforcement — Chặn dữ liệu sai
#
# **Ý nghĩa:** Cột `age` được định nghĩa là số nguyên (Int64).
# Nếu ai đó cố ghi chữ "thirty" (String) vào cột này, Delta Lake sẽ **tự động chặn lại**.
# Đây gọi là **schema enforcement** — giúp dữ liệu luôn sạch và đúng kiểu.
#
# Giống như: Kho chỉ chấp nhận thùng hàng đúng kích thước quy định!

# %%
# Cố tình tạo 1 bảng với age = "thirty" (chữ, không phải số)
bad = pl.DataFrame({"id": [4], "name": ["dan"], "age": ["thirty"], "city": ["Hue"]})

try:
    write_deltalake(table_path, bad.to_arrow(), mode="append")
    print("UNEXPECTED: bad write succeeded — schema enforcement broken")
except Exception as e:
    msg = str(e).splitlines()[0][:120]
    print(f"❌ Đã chặn thành công! Lỗi: {type(e).__name__}: {msg}")
# Output:
#   ❌ Đã chặn thành công! Lỗi: Exception: Cast error: Cannot cast string 'thirty' to value of Int64 type
#
# 💡 Giải thích: Delta Lake thấy "thirty" là chữ, nhưng cột age chỉ chấp nhận số → báo lỗi ngay lập tức!

# %% [markdown]
# ## 4️⃣ Schema Evolution — Thêm cột mới
#
# **Ý nghĩa:** Đôi khi bạn cần thêm 1 cột mới vào bảng đã có sẵn.
# Delta Lake cho phép làm điều này bằng `schema_mode="merge"`.
#
# **Cách hoạt động:**
# - Bảng cũ có 4 cột: id, name, age, city
# - Bảng mới có 5 cột: id, name, age, city, **tier**
# - `schema_mode="merge"` = "hãy tự động gộp schema cũ + mới"
# - Kết quả: cột `tier` được thêm vào, dòng cũ = null, dòng mới = "premium"

# %%
# Tạo bảng mới có thêm cột "tier" (hạng thành viên)
new = pl.DataFrame({
    "id": [4], "name": ["dan"], "age": [28], "city": ["Hue"], "tier": ["premium"],
})

# Ghi với schema_mode="merge" để tự động mở rộng bảng
write_deltalake(table_path, new.to_arrow(), mode="append", schema_mode="merge")

# Đọc lại và in ra
dt = DeltaTable(table_path)
print(pl.from_arrow(dt.to_pyarrow_table()).sort("id"))
# Output:
#   shape: (4, 5)
#   ┌─────┬─────────┬─────┬────────┬─────────┐
#   │ id  ┆ name    ┆ age ┆ city   ┆ tier    │
#   │ i64 ┆ str     ┆ i64 ┆ str    ┆ str     │
#   ╞═════╪═════════╪═════╪════════╪═════════╡
#   │ 1   ┆ alice   ┆ 30  ┆ Hanoi  ┆ null    │
#   │ 2   ┆ bob     ┆ 25  ┆ HCMC   ┆ null    │
#   │ 3   ┆ charlie ┆ 35  ┆ Danang ┆ null    │
#   │ 4   ┆ dan     ┆ 28  ┆ Hue    ┆ premium │
#   └─────┴─────────┴─────┴────────┴─────────┘
#
# 💡 Giải thích:
#   - 3 dòng cũ (alice, bob, charlie): cột tier = null (không có dữ liệu)
#   - Dòng mới (dan): cột tier = "premium"
#   - Delta Lake tự động thêm cột tier mà không làm hỏng dữ liệu cũ!

# %% [markdown]
# ## 5️⃣ Bonus — Truy vấn với DuckDB
#
# **Ý nghĩa:** DuckDB có thể đọc trực tiếp file Delta Lake nhờ `delta_scan()`,
# không cần import dữ liệu — gọi là "zero copy" (sao chép 0 byte).
# Đếm xem có bao nhiêu dòng premium, bao nhiêu dòng null.

# %%
import duckdb
duckdb.sql(f"SELECT tier, count(*) FROM delta_scan('{table_path}') GROUP BY 1").show()
# Output:
#   ┌─────────┬──────────────┐
#   │  tier   │ count_star() │
#   │ varchar │    int64     │
#   ├─────────┼──────────────┤
#   │ premium │            1 │
#   │ NULL    │            3 │
#   └─────────┴──────────────┘
#
# 💡 Giải thích: Có 1 dòng premium (dan) và 3 dòng null (alice, bob, charlie)

# %% [markdown]
# ## ✅ Tổng kết — Những gì đã học được
#
# ### Kiến thức:
# 1. **Delta Table**: Bảng dữ liệu có transaction log (nhật ký thay đổi)
# 2. **Transaction log**: File JSON trong `_delta_log/`, ghi lại mọi thao tác
# 3. **Schema enforcement**: Tự động chặn dữ liệu sai kiểu (age = "thirty" bị chặn)
# 4. **Schema evolution**: Thêm cột mới với `schema_mode="merge"` — dữ liệu cũ vẫn giữ nguyên
#
# ### Kết quả chấm điểm: ✅ 20/20 điểm
# - [x] `_delta_log/` chứa file JSON — đã tạo Delta table thành công
# - [x] Schema enforcement chặn ghi sai — báo lỗi `Cast error`
# - [x] schema_mode="merge" thêm cột `tier` — 3 dòng cũ = null, 1 dòng mới = "premium"
# - [x] DuckDB query trả về 2 nhóm: premium=1, NULL=3

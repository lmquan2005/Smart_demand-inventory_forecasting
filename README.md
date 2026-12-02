# Dự báo nhu cầu và quản lý tồn kho

Dự án xây dựng pipeline dữ liệu M5 từ dữ liệu CSV thô đến các bảng Gold, đặc
trưng dự báo, kết quả benchmark và dashboard phân tích tồn kho.

## Luồng xử lý

```text
CSV M5 + dữ liệu mô phỏng tồn kho
  -> Bronze (Delta)
  -> Silver (Delta)
  -> Gold: dimensions và facts (Delta)
  -> Analytics: chuỗi nhu cầu và đặc trưng dự báo (Delta)
  -> Benchmark / xuất dữ liệu Power BI / dashboard Streamlit
```

Hiện dự án chưa có lệnh điều phối toàn bộ pipeline: `scripts/run_pipeline.py`
và `src/pipelines/full_pipeline.py` đang để trống. Hãy chạy các bước bên dưới
lần lượt từ thư mục gốc của repository. `main.py` cũng không phải entry point
để chạy pipeline.

## 1. Chuẩn bị môi trường

Pipeline dùng Python, PySpark, Delta Lake và Java. Trên Windows, có thể tạo
môi trường ảo và cài các thư viện như sau:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
java -version
```

Đảm bảo Java có thể chạy với phiên bản PySpark đã cài. Lần đầu khởi tạo Spark,
Delta Lake có thể cần tải dependency Maven, vì vậy môi trường cần truy cập được
kho dependency đó.

## 2. Chuẩn bị dữ liệu đầu vào

Đặt các tệp M5 sau vào `dataset/raw/`:

```text
dataset/raw/
  sales_train_evaluation.csv
  calendar.csv
  sell_prices.csv
```

Có thể tải dữ liệu từ [cuộc thi M5 Forecasting - Accuracy trên Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data).
Repository hiện chưa có script tải dữ liệu tự động; `scripts/download_data.ps1`
đang để trống.

Pipeline Bronze còn cần dữ liệu mô phỏng tồn kho. Nếu đã có
`dataset/simulated/inventory_simulation.csv`, có thể dùng trực tiếp. Nếu cần
tạo dữ liệu mô phỏng từ `sales_train_evaluation.csv`, chạy:

```powershell
python -m src.simulation.run_simulate
```

Lưu ý: lệnh mô phỏng ghi dữ liệu thành thư mục CSV
`dataset/simulated/inventory_simulation/`, trong khi Bronze mặc định đọc đường
dẫn `dataset/simulated/inventory_simulation.csv`. Khi dùng dữ liệu vừa mô
phỏng, hãy chạy Bronze với đường dẫn thư mục được cấu hình tường minh như ở
bước tiếp theo.

## 3. Chạy pipeline từ Bronze đến Analytics

### Bronze

Nếu dữ liệu tồn kho nằm ở đường dẫn mặc định `dataset/simulated/inventory_simulation.csv`:

```powershell
python -m src.pipelines.bronze_pipeline
```

Nếu vừa chạy mô phỏng và đầu ra nằm trong thư mục
`dataset/simulated/inventory_simulation/`, thay lệnh trên bằng:

```powershell
python -c "from src.pipelines.bronze_pipeline import BronzePipeline; BronzePipeline({'raw_data_path': 'dataset/raw', 'inventory_path': 'dataset/simulated/inventory_simulation'}).run()"
```

Bronze đọc dữ liệu bán hàng, lịch, giá bán và tồn kho; kiểm tra dữ liệu đầu
vào rồi ghi các bảng Delta vào:

```text
dataset/processed/bronze/
  bronze_sales/
  bronze_calendar/
  bronze_sell_prices/
  bronze_inventory/
```

### Silver

```powershell
python -m src.pipelines.silver_pipeline
```

Silver chuẩn hóa dữ liệu Bronze và ghi các bảng Delta vào
`dataset/processed/silver/`: `silver_sales`, `silver_calendar`,
`silver_sell_prices` và `silver_inventory`.

### Gold

```powershell
python -m src.pipelines.gold_pipeline
```

Gold xây dựng các dimension `dim_date`, `dim_product`, `dim_store` cùng các
fact `fact_sales_daily`, `fact_inventory_daily`, rồi ghi vào
`dataset/processed/gold/`.

### Analytics và đặc trưng dự báo

```powershell
python -m src.pipelines.analytics_pipeline
```

Bước này tạo hai bảng Delta trong `dataset/processed/gold/`:

- `gold_demand_timeseries`: chuỗi nhu cầu theo ngày, sản phẩm và cửa hàng.
- `gold_demand_features`: nhu cầu cùng các đặc trưng lịch, độ trễ và trung
  bình trượt.

## 4. Benchmark mô hình (tùy chọn)

Sau khi chạy Analytics, so sánh Seasonal Naive với Linear Regression:

```powershell
python -m src.benchmark.run
```

Cấu hình nằm trong `src/benchmark/config.yaml`. Mặc định, benchmark dùng 28
ngày cuối làm tập kiểm tra và chu kỳ mùa vụ 7 ngày. Seasonal Naive dự báo bằng
nhu cầu cùng thứ của tuần trước; Linear Regression dùng các đặc trưng lag,
rolling và lịch. Kết quả gồm RMSE, MAE, WAPE và thời gian chạy.

Mỗi lần chạy thêm kết quả vào bảng Delta
`dataset/processed/gold/benchmark_results` và làm mới bản xuất Parquet tại
`dataset/powerbi/benchmark_results`.

## 5. Xuất bảng cho Power BI (tùy chọn)

```powershell
python -m src.pipelines.powerbi_pipeline
```

Lệnh này xuất `gold_demand_timeseries` và `gold_demand_features` sang Parquet
tại `dataset/powerbi/`. Với kết quả benchmark, dùng riêng thư mục
`dataset/powerbi/benchmark_results`; không kết hợp các tệp Parquet vật lý bên
trong thư mục Delta.

## 6. Chạy dashboard

Sau khi đã tạo Gold và Analytics:

```powershell
streamlit run dashboard/app.py
```

Dashboard có bộ lọc ngày, danh mục, bang/khu vực và cửa hàng. Các KPI MAE và
WAPE so sánh nhu cầu thực tế với baseline `Lag_7` trên các bản ghi có giá trị
lag; WAPE hiển thị theo phần trăm. Tỷ lệ hết hàng là số bản ghi SKU-cửa
hàng-ngày có `stockout_flag = 1` chia cho tổng số bản ghi trong bộ lọc.
Dashboard đồng thời hiển thị biểu đồ và tạo ít nhất ba nhận xét dựa trên số
liệu đang chọn.

Dashboard đọc các file Parquet đang hoạt động theo transaction log của Gold
Delta, không cần nạp toàn bộ CSV mô phỏng dung lượng lớn.

## Thư mục đầu ra chính

```text
dataset/
  processed/
    bronze/
    silver/
    gold/
  simulated/
  powerbi/
```

Các pipeline Bronze, Silver và Gold ghi đè bảng đầu ra tương ứng khi chạy lại.
Benchmark thì thêm kết quả mới vào bảng kết quả. Nếu dữ liệu đầu vào thay đổi,
hãy chạy lại các bước theo đúng thứ tự từ Bronze.

## Xử lý lỗi thường gặp

- **Không tìm thấy CSV đầu vào:** kiểm tra tên tệp và vị trí trong
  `dataset/raw/`; riêng inventory cần đúng đường dẫn cấu hình ở bước Bronze.
- **Không tìm thấy bảng Delta:** chạy lại bước upstream tương ứng trước khi
  chạy Silver, Gold, Analytics, benchmark hoặc dashboard.
- **Lỗi Java/Spark trên Windows liên quan `HADOOP_HOME` hoặc `winutils.exe`:**
  kiểm tra cấu hình Hadoop client cho môi trường Windows hoặc chạy pipeline
  trong môi trường Spark/Linux phù hợp.
- **Thiếu bộ nhớ:** dữ liệu M5 và bước mô phỏng có dung lượng lớn; đóng các
  ứng dụng không cần thiết và đảm bảo máy có đủ bộ nhớ cho Spark.

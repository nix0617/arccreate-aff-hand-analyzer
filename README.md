# arccreate-aff-hand-analyzer

ArcCreate `.aff` 譜面的**雙模式手序分析、正攻審譜與機器學習特徵匯出**後端工具（Python 3.12）。

## 核心設計

1. **完整 ArcCreate `.aff` 解析**：
   - 支援標準 Arcaea `.aff` 與 ArcCreate 擴展語法：`timinggroup(...)` 屬性（含 `noinput`、`autoplay`、`judgeoffsetx/y/z`、`judgesizex/y`、判定覆寫如 `max=miss,miss=max` 地雷組）、小數軌道 Tap / Hold、10/11 參數 `arc(..., arcres)`、`arctap(t[, width])`（相容 `[a,b]` 與 `[a][b]`）、`camera`、`scenecontrol`、`include`、`fragment`。
2. **精確座標與幾何引擎（對齊 `Arcthesia/ArcCreate` `ArcFormula.cs`）**：
   - 精確支援 `s` / `b` / `si` / `so` / `sisi` / `siso` / `sosi` / `soso` 音弧緩動。
   - 統一投影至等比例左到右 2D 座標 `(nx, ny)`（1 軌寬 = 4.25 世界單位，`nx` 為負偏左、正偏右，`nx(L) > nx(R)` 即代表反手）。
   - 自動串接同色連續實體蛇 `ArcChain`（含 `0ms` 直角蛇與跨 TimingGroup 接續）。
3. **雙模式 Beam Search 求解器（預設雙指 + 動態多指例外）**：
   - **`charter`（譜師正攻審譜，主模式）**：軟硬雙層約束，`藍蛇 (0) → 左手`、`紅蛇 (1) → 右手` 具高違規懲罰（`+220.0`），`綠蛇 / 自訂色 (2+) → 中性`；僅在物理無解（例如雙藍蛇或長押鎖手）時允許破例並立即標記為 `ARC_COLOR_CONFLICT`。
   - **`player`（玩家實戰拆譜）**：純體感最佳化（支援 `tablet_index` / `phone_thumb`），蛇色僅作輕微視覺偏好（`+6.0`），可自動找出反色搶接或提早換起手的省力拆法。
   - **雙指優先**：並行觸控 `≤ 2` 時嚴格僅使用 `L1` / `R1`；僅在並行長押／音符超過 2 指時（如雙 Hold + ArcTap 或三押／四押），動態啟用 `L2` / `R2`（及極端狀況 `L3` / `R3`），結束後立即收回。
   - **Top-K 路徑保留**：偵測正攻起手歧義區間（`HANDING_AMBIGUITY`）與正攻／實戰分歧（`CHARTER_PLAYER_DIVERGENCE`）。
4. **反事實（What-If）建議引擎**：
   - 在 `±1500ms` 上下文視窗重算手序（確保無全域惡化），並以問題核心區間（`±250ms`）計算改善幅度，避免鄰近高權重錯誤稀釋局部優化百分比：
     - 蛇色對調（`0 ↔ 1`）或改為綠蛇（`2`）
     - Tap 軌道平移／鏡像（`lane ± 1`、`5 - lane`）
     - 縮短疑似非預期多指的 Hold 尾端（提前 1/16 拍）
     - 玩家實戰反色搶接／提前換起手建議
   - 僅輸出問題區成本下降 ≥ 20% 的具體可執行建議，並附帶時間戳、`Bar/Beat` 與原句 `.aff` 修改對照。
5. **機器學習資料集管線（ML-Ready）**：
   - `ml-export` 匯出逐鍵標準化特徵 `JSONL`（`MLNoteRecord`）與整曲流暢度統計 `JSON`（`MLChartSummary`）。
   - `ml-dataset` 提供語料品質過濾（分數／錯誤數／純雙指篩選）、決定性譜面級 `train`/`val`/`test` 切分（防止同譜洩漏）、18 維滑動視窗序列切片（`-100` padding label）與僅基於訓練集計算的 Z-score 正規化 `manifest.json`（若環境已安裝 `numpy`，亦支援 `--npz-out`）。
6. **靜態 2D 軌道手序可視化（SVG / 離線互動 HTML）**：
   - `visualize` 零外部依賴直接輸出多欄 2D `.svg` 預覽圖或單檔離線互動 `.html`（支援正攻／實戰切換、手部移動軌跡線、反手與多指標記、點擊問題卡片自動捲動高亮）。

## 快速使用（無須額外安裝即可透過 `PYTHONPATH=src` 執行）

### 1. 審譜與手序分析
```bash
PYTHONPATH=src python3 -m aff_hand_analyzer analyze path/to/chart.aff --mode both --format text --show-notes
```

輸出 JSON 報告：
```bash
PYTHONPATH=src python3 -m aff_hand_analyzer analyze path/to/chart.aff --mode both --format json -o report.json
```

支援裝置手感預設：`--device tablet_index`（預設）或 `--device phone_thumb`。

### 2. 產生 2D 軌道手序可視化（HTML / SVG）
```bash
PYTHONPATH=src python3 -m aff_hand_analyzer visualize path/to/chart.aff -o preview.html --mode both
PYTHONPATH=src python3 -m aff_hand_analyzer visualize path/to/chart.aff -o preview.svg --mode charter --ms-per-column 4000
```

### 3. 匯出 ML 訓練特徵與滑動視窗資料集
```bash
# 逐鍵特徵 JSONL
PYTHONPATH=src python3 -m aff_hand_analyzer ml-export path/to/charts_dir/ -o notes.jsonl --summary-out summaries.json

# 品質篩選 + 決定性 train/val/test 切分 + 18 維滑動視窗序列資料集
PYTHONPATH=src python3 -m aff_hand_analyzer ml-dataset path/to/charts_dir/ \
  -o windows.jsonl --manifest-out manifest.json \
  --window-size 64 --stride 32 --min-quality 70 --max-errors 0
```

### 4. 查看資料結構 JSON Schema
```bash
PYTHONPATH=src python3 -m aff_hand_analyzer schema --target ml-note
PYTHONPATH=src python3 -m aff_hand_analyzer schema --target ml-summary
PYTHONPATH=src python3 -m aff_hand_analyzer schema --target ml-window
PYTHONPATH=src python3 -m aff_hand_analyzer schema --target ml-manifest
PYTHONPATH=src python3 -m aff_hand_analyzer schema --target report
```

### 5. Python API
```python
from pathlib import Path
from aff_hand_analyzer import (
    ChartFilterConfig,
    analyze_aff,
    build_ml_dataset,
    export_ml_records,
    write_visualization,
)

chart_path = Path("chart.aff")
report = analyze_aff(chart_path, mode="both", device="tablet_index")
print(report.summary.flow_quality_score)

records, summary = export_ml_records(chart_path)
windows, manifest = build_ml_dataset(
    [Path("charts_dir/")],
    window_size=64,
    stride=32,
    filter_cfg=ChartFilterConfig(min_flow_quality_score=70.0, max_error_issues=0),
)
```

## 測試
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

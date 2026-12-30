# arccreate-aff-hand-analyzer

ArcCreate `.aff` 譜面的**雙模式手序分析、正攻審譜、8 指人體工學模型、互動式 3D 預覽與機器學習特徵管線**後端工具（Python 3.12）。

完整手序規則體系與機器學習資料打包指南請見：[**docs/HANDING_RULES_AND_ML_GUIDE.md**](docs/HANDING_RULES_AND_ML_GUIDE.md)。

## 核心功能

1. **完整 ArcCreate `.aff` 解析**：支援標準 Arcaea 與擴展 `timinggroup(...)` 屬性（`noinput`、`autoplay`、`judgeoffset*`、`judgesize*`、地雷判定覆寫）、小數軌道 Tap/Hold、10/11 參數 `arc(..., arcres)`、`arctap(t[, width])`、`camera`、`scenecontrol`、`include`、`fragment`。
2. **精確幾何引擎（對齊 `Arcthesia/ArcCreate` `ArcFormula.cs`）**：支援全部音弧緩動曲線，統一投影至等比例左到右 2D 座標 `(nx, ny)`（1 軌寬 = 4.25 世界單位，`nx` 負左正右，`nx(L) > nx(R)` 為反手），並自動串接同色連續蛇與 `0ms` 直角斷蛇。
3. **雙模式 Beam Search 求解器 + 8 指人體工學（`L0..L3` / `R0..R3`）**：
   - **`charter`（譜師正攻審譜，主模式）**：雙指優先、藍左紅右綠中性、梯形透視初見順手、尾蛇／尾 Hold 重疊換手、4K 天地四壓（拇指地 + 食指天）、對稱紅藍中性鍵標記（`is_ambiguous`）與必要時的中途換指（`handover_finger`）。
   - **`player`（玩家實戰拆譜）**：提供 4 種策略 — `balanced`（整體最好）、`min_movement`（最少位移）、`min_jack`（最少爆發）、`min_crosshand`（最少反手），可自動尋找提早放尾、反色搶接與戰術多指拆法。
   - **獨立人體工學模組（`biomechanics.py`）**：建模拇指、食指、中指與無名指的相對角度與指距限制（如拇指 `-45°..+90°`、中指 `+12°..+95°` 禁內交叉）。
4. **反事實（What-If）審譜建議引擎**：針對 `ARC_COLOR_CONFLICT`、`DISPLACEMENT_JACK`、`HIGH_SPEED_JACK`、`SEVERE_CROSSHAND_COLLISION`、`EXCESSIVE_HAND_VELOCITY`、`ARC_LOCK_SWAP_RISK`、`CHARTER_PLAYER_DIVERGENCE` 等 12 類問題，於 `±1500ms` 視窗驗證並輸出問題區成本下降 ≥ 20% 的具體 `.aff` 修改建議與玩家拆譜提示。
5. **互動式 3D 軌道預覽與本機 `.aff`/`.ogg` 伺服器**：
   - `start_preview.py` / `serve` 啟動零外部前端依賴的本機 HTTP 服務，可直接在瀏覽器拖曳 `.aff` 與 `.ogg`/`.mp3`/`.wav` 對音播放。
   - 支援正攻與 4 種實戰策略切換、Combo HUD、鏦連邊緣點擊偏移、中途換指動畫、紅藍中性鍵著色、手指大小與透明度調整、空白鍵與方向鍵控制。
   - 亦支援匯出單檔離線互動 `.html` 與多欄靜態 `.svg`。
6. **機器學習（ML）特徵與序列資料集管線**：
   - `ml-export` 匯出逐鍵 50 欄位 `MLNoteRecord` JSONL 與整曲指標 `MLChartSummary`（含 0..100 `flow_quality_score`）。
   - `ml-dataset` 支援品質門檻過濾、決定性譜面級 SHA-256 `train`/`val`/`test` 切分、18 維滑動視窗切片（`-100` padding label）、僅依訓練集計算的 Z-score `manifest.json` 與選用 `.npz` 匯出。

## 3D 預覽截圖（AI 生成譜面示範）

<!-- 可將 3D 預覽截圖放入 docs/images/ 後取消下方註解：
![AI 生成譜面 3D 手序預覽](docs/images/ai_chart_3d_preview.png)
![正攻審譜與實戰策略對比](docs/images/charter_vs_player_preview.png)
-->

> 截圖建議使用自行測試或 AI 生成的 `.aff` 譜面在 `start_preview.py` / 離線 `.html` 預覽頁擷取後放入 `docs/images/`。

## 快速開始

### 1. 一鍵啟動本機 3D 預覽伺服器（推薦）

```bash
python3 start_preview.py
```

若系統 Python 缺少 `pydantic` / `click`（例如 macOS Homebrew PEP 668 環境），`start_preview.py` 會自動在專案目錄建立 `.venv` 並安裝相依套件後啟動伺服器。也可透過 CLI 直接啟動：

```bash
PYTHONPATH=src python3 -m aff_hand_analyzer serve --port 8765
# 或預先載入指定譜面
PYTHONPATH=src python3 -m aff_hand_analyzer serve --aff path/to/chart.aff
```

### 2. CLI 審譜分析與匯出

```bash
# 審譜與逐鍵手序（文字報告）
PYTHONPATH=src python3 -m aff_hand_analyzer analyze path/to/chart.aff \
  --mode both --device tablet_index --player-strategy balanced --format text --show-notes

# JSON 審譜報告
PYTHONPATH=src python3 -m aff_hand_analyzer analyze path/to/chart.aff --mode both --format json -o report.json

# 輸出互動式離線 3D HTML 或靜態 2D SVG
PYTHONPATH=src python3 -m aff_hand_analyzer visualize path/to/chart.aff -o preview.html --mode both
PYTHONPATH=src python3 -m aff_hand_analyzer visualize path/to/chart.aff -o preview.svg --mode charter --ms-per-column 4000
```

### 3. 匯出 ML 訓練特徵與滑動視窗資料集

```bash
# 逐鍵特徵 JSONL 與整曲統計 JSON
PYTHONPATH=src python3 -m aff_hand_analyzer ml-export path/to/charts_dir/ -o notes.jsonl --summary-out summaries.json

# 品質過濾 + 決定性 train/val/test 切分 + 18 維滑動視窗序列資料集
PYTHONPATH=src python3 -m aff_hand_analyzer ml-dataset path/to/charts_dir/ \
  -o windows.jsonl --manifest-out manifest.json \
  --window-size 64 --stride 32 --min-quality 70 --max-errors 0
# 若已安裝 numpy，可加上 --npz-out windows.npz

# 查看各模型 JSON Schema
PYTHONPATH=src python3 -m aff_hand_analyzer schema --target ml-note
PYTHONPATH=src python3 -m aff_hand_analyzer schema --target ml-summary
PYTHONPATH=src python3 -m aff_hand_analyzer schema --target ml-window
PYTHONPATH=src python3 -m aff_hand_analyzer schema --target ml-manifest
PYTHONPATH=src python3 -m aff_hand_analyzer schema --target report
```

### 4. Python API

```python
from pathlib import Path
from aff_hand_analyzer import (
    ChartFilterConfig,
    analyze_aff,
    build_ml_dataset,
    create_preview_server,
    export_ml_records,
    write_visualization,
)

chart_path = Path("tests/fixtures/audit_showcase.aff")
report = analyze_aff(chart_path, mode="both", device="tablet_index")
print(report.summary.flow_quality_score)

records, summary = export_ml_records(chart_path)
windows, manifest = build_ml_dataset(
    [Path("path/to/charts_dir/")],
    window_size=64,
    stride=32,
    filter_cfg=ChartFilterConfig(min_flow_quality_score=70.0, max_error_issues=0),
)
```

## 測試

```bash
PYTHONPATH=src python3 -W error -m unittest discover -s tests -v
```

## 隱私與譜面資料聲明

本倉庫僅內建合成測試譜面 `tests/fixtures/audit_showcase.aff`，不含任何第三方商業譜面或音訊檔案。`.gitignore` 預設忽略其他所有 `*.aff` 檔案，避免本地測試或訓練語料誤提交至版本控制。

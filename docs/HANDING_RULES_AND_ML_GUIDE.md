# ArcCreate 手序分析規則體系與機器學習打包指南

本文件彙整 `arccreate-aff-hand-analyzer` 的專案架構、已工程化的 Arcaea / ArcCreate 雙模式手序判定規則，以及面向譜面生成／評分模型的機器學習（ML）資料打包與後續演進建議。

---

## 1. 項目架構與核心模組

| 模組路徑 | 職責 |
| --- | --- |
| `src/aff_hand_analyzer/parser.py` | 完整解析 ArcCreate `.aff`（含 `timinggroup` 屬性、小數軌 Tap/Hold、`arcres`、`arctap(t[, width])`、地雷組判定覆寫、`camera`、`scenecontrol`、`include`/`fragment`）。 |
| `src/aff_hand_analyzer/geometry.py` | 對齊 `ArcFormula.cs` 的緩動曲線求值、等比例左到右座標 `(nx, ny)`（1 軌寬 = 4.25 世界單位）、同色串蛇 `ArcChain` 與 `0ms` 斷蛇銜接、`BeatGrid` 節拍／滾動 BPM 轉換。 |
| `src/aff_hand_analyzer/biomechanics.py` | 8 指人體工學模型（`L0..L3`、`R0..R3`）：定義拇指／食指／中指／無名指的內外偏角、上下方位與指距懲罰，以及 `is_valid_same_hand_pinch` 快速可行性檢查。 |
| `src/aff_hand_analyzer/models.py` | 所有 Pydantic 資料模型（`AffChart`、`PlayableObject`、`CostBreakdown`、`NoteAssignment`、`SolvedPath`、`AuditIssue`、`MLNoteRecord`、`MLChartSummary`、`MLSequenceWindow`、`MLDatasetManifest`）。 |
| `src/aff_hand_analyzer/solver.py` | 雙模式 Beam Search 求解器：`charter`（譜師正攻審譜）與 `player`（4 種實戰策略），包含 4K 區段識別、雙指優先＋動態多指、鏦連／疊鍵／爆發／反手慣性／中途換指／紅藍中性鍵標記。 |
| `src/aff_hand_analyzer/advisor.py` | 12 類審譜問題偵測與 `±1500ms` 反事實（What-If）建議搜尋（蛇色對調／改綠、軌道平移／鏡像、縮短 Hold 尾端、玩家反色搶接／提前放尾／戰術多指）。 |
| `src/aff_hand_analyzer/ml_export.py` | 計算 `flow_quality_score`（0..100）、整曲指標 `MLChartSummary` 與逐鍵 50 欄位 `MLNoteRecord` JSONL 匯出。 |
| `src/aff_hand_analyzer/ml_pipeline.py` | 語料品質過濾、決定性譜面級 SHA-256 `train/val/test` 切分、18 維滑動視窗序列切片（`-100` padding ignore index）、僅基於訓練集的 Z-score `manifest.json` 與 `.npz` 匯出。 |
| `src/aff_hand_analyzer/visualizer.py` | 零外部前端依賴的互動式 3D 軌道預覽 HTML（正攻／4 策略切換、Combo HUD、鏦連邊緣點擊偏移、中途換指動畫、紅藍鍵渲染、手指尺寸與透明度控制）與靜態 2D SVG。 |
| `src/aff_hand_analyzer/server.py` | 本機 `ThreadingHTTPServer`（`/api/health`、`/api/analyze`），支援拖曳上傳 `.aff` 與 `.ogg`/`.mp3`/`.wav` 同步預覽。 |
| `src/aff_hand_analyzer/cli.py` | CLI 入口：`analyze`、`ml-export`、`ml-dataset`、`visualize`、`schema`、`serve`。 |
| `start_preview.py` | 一鍵本機預覽啟動器，缺少 `pydantic`/`click` 時自動建立 `.venv` 安裝並重新執行（相容 macOS Homebrew PEP 668）。 |

---

## 2. Arcaea / ArcCreate 手序規則體系

### 2.1 梯形透視與雙壓初見判定
- 遊戲判定面投影為等比例左到右 2D 座標 `(nx, ny)`：`nx` 負偏左、正偏右；當左手位置位於右手右側（`nx(L) > nx(R)`）即定義為**反手**。
- 雙壓（地面或天空）遵循**初見左 L 右 R** 原則：偏右音符分配給右手，偏左分配給左手。
- **非置中天地雙壓**並非左右皆可：當整組偏向某一側（例如靠近外側軌道），優先依梯形視角與手部舒適度分派，避免卡手。

### 2.2 雙指優先與動態多指例外
- 並行觸控 ≤ 2 時**嚴格優先使用雙指 `L1` / `R1`**，僅在物理必須（例如雙 Hold + ArcTap、三押／四押或極端無法單靠雙指完成的高速跨區配置）時動態啟用輔助指，結束後立即收回。
- **4K 段落識別**：自動偵測連續多鍵與垂直／同半側斜向天地雙壓區段（`dy >= 0.70`, `dx <= 1.45` 且同側），在四指區內將天地雙壓對齊為**大拇指按地鍵（`L0`/`R0`）＋食指按天鍵（`L1`/`R1`）**。
- **純地鍵四壓**（4 顆皆在地面）：優先使用**食指＋中指**（而非硬塞拇指水平伸展）。
- **主指空閒保護**：當同手食指（`L1`/`R1`）並未按住長音符時，禁止無故以 `拇指 + 中指/無名指` 取代正常的 `拇指 + 食指` 組合，避免為了閃避單指連打懲罰而產生異常中指／無名指。

### 2.3 8 指人體工學模型（`biomechanics.py`）
以食指（`1`）為原點，定義各手對稱的內外方向符號（左手向外 `-x`、右手向外 `+x`）：

- **拇指（`L0`/`R0`）相對於食指**：應位於食指下方，向內下張角 `beta_in` 合理範圍約 **`-45° .. +90°`**（`-52°..+95°` 為可接受極限包絡）；水平或高於食指時施加重懲罰（但食指位於高空天鍵時放寬向內伸展）。
- **中指（`L2`/`R2`）相對於食指**：應位於食指外側上方，向外上張角 `alpha_out` 甜區約 **`+12° .. +95°`**（`+20°` 最適合天地同手），**嚴禁 `< 0°` 內側交叉**。
- **無名指（`L3`/`R3`）**：作為極端四押／多指最後備援，需同時滿足與食指及中指的相對張角與指距約束。
- **水平多指原則**：水平同排多指雙壓優先**食指＋中指**，避免強迫大拇指水平伸展；但已知四壓地鍵需由拇指承擔時例外。
- **單手連打上限**：實戰中單手輔助指連打最多約 **3 個音符**，優先食指＋中指；拇指＋食指極少用於單手連打（至多極短 2 鍵）。

### 2.4 蛇（Arc）與長押規則
- **正攻蛇色契約**：藍蛇（`0`）→ 左手、紅蛇（`1`）→ 右手（違規高懲罰）；綠蛇／自訂色（`2+`）→ 中性。僅在物理無解（雙同色蛇或長押鎖手）時破例並標記 `ARC_COLOR_CONFLICT`。
- **同色串蛇與 `0ms` 斷蛇**：同色連續實體蛇自動串接為 `ArcChain`；短間隙斷蛇與 `0ms` 直角斷蛇可由同一隻手順勢接續或沿折返極值滑動（避免誤報 `EXCESSIVE_HAND_VELOCITY`）。
- **頭蛇與頭 Hold 接地重疊**：當 Arc 起始點接觸地面（`y ≈ 0`）且與 Hold 開頭重疊時，單一手指即可同時覆蓋兩者，不額外消耗第二指。
- **尾蛇／尾 Hold 與音符重疊**：
  - **正攻模式**：預設強制**換另一隻手**擊打重疊音符。
  - **實戰模式**：若提早微放尾端可減少後續換手或位移，允許評估提早放開策略。
- **接地紅／藍弧多指解放**：當紅／藍蛇位於低處或地面同時上方有大量天鍵時，可由**大拇指按蛇、食指處理 sky input**，保持手部靈活。

### 2.5 縱連、雙重疊鍵與爆發規則
- **單指連打上限**：一般能力範圍約 **8 鍵/秒**（約 125ms 間隔）。
- **爆發限制與禁止高速三連硬抗**：爆發僅存在於 **2 個連續音符**；高速 16 分音符（`< 125ms`）**禁止單指連續硬抗 3 鍵（含疊鍵）**，並加強連續同手疊鍵懲罰以強制合理分配起手。
- **孤立 2 連 vs ≥3 連與嵌流雙連**：
  - 低密度中孤立的 2 連地鍵不強制拆譜，避免吃音。
  - 3 連以上高速地鍵、整組 16 分音階或**高速連續流中嵌入的 2 連音符（無論地鍵或天鍵）**須維持嚴格交替（`stream_embedded`）。
- **雙重地面疊鍵**：連續雙重地面疊鍵應保持單一邏輯（全部交替或整組硬抗），避免無理由混搭；尤其**反手位置的雙重疊鍵不宜強行交替**，應視整組為整體處理。
- **天鍵與 Hold 寬容度**：天鍵（`arctap`）判定範圍大且不易撞手，交替與免爆發自由度高於地鍵；Hold 起押判定較寬鬆，避免為微小時差無謂爆發。
- **中速有錨點縱連**：速度適中（非極端高速）且具明確後續錨點（如尾蛇顏色鎖手）的連續縱連，可全程維持單指貫穿。
- **3D 預覽邊緣點擊**：同位置交替鏦連在 3D 預覽中偏移至音符水平邊緣，避免視覺重疊誤解。

### 2.6 反手慣性、中途換指與紅藍中性鍵
- **放開位置記憶與反手慣性**：打完 tap/hold 或放開 arc 後短期內手部停留在原位；若與下一鍵間隔極短，優先維持原手（包含短暫反手），避免物理上不合理的極快換位。
- **雙壓後接續不誤判起手**：當雙手已到位且距離極近時，不誤觸發休息後重新起手（`rest_open`）懲罰，確保連打起手正確對應結尾原地爆發。
- **中途換指（Handover）克制原則**：
  - **正攻模式**預設不濫用主指對主指（`L1 ↔ R1`）中途換手，僅在物理需求明確且利於初見時才啟用 `L1→L0` / `R1→R0` 拇指接替。
  - **實戰模式**（尤以 `min_crosshand` 等策略）視需求靈活啟用換指降低跨手與位移。
- **紅藍中性鍵（`is_ambiguous`）**：當雙手皆空置且音符對稱置中（或其他無差異等價路徑）時，標記為紅藍雙色鍵，統一譜師正攻標準並防止機器學習被迫學習隨機左右偏差。

### 2.7 玩家實戰四大策略
| 策略名稱 | 目標傾向 | 適用情境 |
| --- | --- | --- |
| `balanced` | 整體手感與雙指穩定度最佳 | 預設實戰參考、正攻對比 |
| `min_movement` | 最小化雙手跨軌位移 | 評估可否靠多指原地化解遠距飛跳 |
| `min_jack` | 最小化同手爆發／縱連 | 評估能否以拇指／中指拆開雙壓與 16 分爆發 |
| `min_crosshand` | 最小化反手連打與深交叉 | 尋找解開長反手／交叉串的替代拆法 |

---

## 3. 機器學習（ML）資料打包與訓練建議

### 3.1 目前已可直接匯出的資料資產
透過 `ml-export` 與 `ml-dataset` 已支援：

- **逐鍵紀錄 `MLNoteRecord`（50 欄位 JSONL）**：涵蓋幾何 `(nx, ny, end_nx, end_ny)`、`duration_ms`、`lane`、`arc_color`、`chain_id`、`bpm`/`effective_scroll_bpm`、節拍相位 `sin/cos`、間隔 `dt_prev_any/same_finger/other_hand_ms`、指法標籤 `assigned_finger`/`assigned_hand`、`is_multifinger`/`is_crosshand`/`is_alternating`/`is_ambiguous`、`handover_finger`/`handover_timing`、9 項分解成本（`cost_movement`..`cost_home_bias`）、`player_optimal_finger`/`matches_player_optimal` 與 `issue_flags`。
- **整曲統計 `MLChartSummary`**：包含 NPS 統計、交替率、反手率、多指率、蛇色合規率、中性鍵比例、正攻/實戰一致率、體感負荷 `Mean/P95/Max` 與 0..100 `flow_quality_score`。
- **滑動視窗 `MLSequenceWindow`（PyTorch 就緒）**：
  - 固定 **18 維**逐鍵數值特徵：`nx, ny, end_nx, end_ny, duration_s, log1p_dt_prev_s, log1p_dt_same_finger_s, bpm_scaled, scroll_bpm_scaled, beat_phase_sin, beat_phase_cos, is_tap, is_hold, is_arc_chain, is_arctap, arc_is_blue, arc_is_red, arc_is_neutral`。
  - 多任務標籤：`hand_labels`（`L=0, R=1`）、`finger_labels`（`L0..R3` 共 8 類）、`multifinger_labels`、`ergonomic_costs`、`attention_mask`（padding 標籤固定 `-100`）。
  - 決定性 **譜面級 SHA-256 `train/val/test` 切分**（預設 80/10/10），確保同一份譜面不會跨集合洩漏。
  - `manifest.json` 僅使用訓練集統計 Z-score `feature_mean` / `feature_std`；安裝 `numpy` 後可同時輸出 `.npz`。

### 3.2 語料整理、分層與資料增強建議
1. **依任務分層篩選語料**：
   - **正攻模仿／高品質譜面生成**：建議僅納入高分層（例如 `--min-quality 85 --max-errors 0`），並依需求區分 `--two-finger-only` 子集與高難度 4K 多指子集，避免兩類分佈相互干擾。
   - **品質評分／錯誤偵測／獎勵模型（Reward Model / Critic）**：刻意保留中低分譜面與 **AI 生成譜面（含問題樣本）** 作為負樣本或偏好配對（DPO / Pairwise Ranking），讓模型學會區分「順手配置」與「位移縱連／串蛇／反手卡死」。
2. **左右鏡像增強（高性價比、完全物理等價）**：
   - 在訓練前執行水平鏡像：`nx -> -nx`、`end_nx -> -end_nx`、`lane -> 5 - lane`、蛇色 `0 ↔ 1`（綠蛇不變）、手別與手指標籤 `L ↔ R`（同角色指號 `0..3` 保留）。
   - 注意：**切勿在切分 train/val/test 之前做鏡像**，務必「先依原譜 `chart_id` 切分，再對 `train` 集做鏡像增強」，否則會造成驗證洩漏。

### 3.3 打包下一版資料集（v2）最值得補上的特徵與標籤
1. **軟標籤處理 `is_ambiguous`（紅藍中性鍵）**：在訓練手序預測頭時，對 `is_ambiguous == True` 的音符改用 `0.5 / 0.5` 軟標籤或降低 loss 權重，避免模型浪費容量去記憶對稱情境下的隨機左右手。
2. **前瞻（Lookahead）與雙手佔用狀態特徵**：現行 18 維特徵偏重回顧間隔（`dt_prev_*`）；序列生成與雙手規劃建議補充 `dt_next_any_ms`、`L/R 剩餘長押鎖定時間`、`prev_hand_nx/ny`、`delta_nx/ny` 以及同時間並行音符數 `concurrent_count`。
3. **納入 `handover` 與 4 策略標籤**：在 `MLSequenceWindow` 中補充 `handover_finger`/`handover_timing` 輔助任務頭，並一併匯出 4 種實戰策略的指法與成本差值（`cost_charter - cost_player_*`），讓模型能分辨「刻意設計的難點」與「單純不好打的失誤」。
4. **音訊與難度條件對齊**：若用於從音訊生成譜面，建議將譜面特徵與 Mel 頻譜／Onset 強度／拍點能量對齊，並把目標難度條件（`nps_mean`、`nps_p95`、`multifinger_ratio`、`crosshand_ratio`、`arc_ratio`）作為條件向量（Conditioning Token）傳入模型。
5. **以分析器作為 AI 譜面生成器的 Verifier / Reranker**：
   - 在推理階段，可對生成模型取樣多個候選 `.aff`，直接呼叫 `analyze_aff` 計算 `flow_quality_score`、9 項 `CostBreakdown` 子成本與 `AuditIssue` 數量，篩選最高分候選（Best-of-N Reranking），或用來產生 DPO / RLHF 偏好資料對。

### 3.4 建議資料目錄結構（保持原始 `.aff` 位於倉庫之外）
```text
ml_workspace/                  # 獨立於 Git 倉庫之外
├── charts_raw/                # 原始官方／自製／AI 生成 .aff 與音訊（私密保存）
│   ├── high_quality/
│   ├── mixed_audit/
│   └── ai_generated/
└── dataset_v1/
    ├── notes.jsonl            # ml-export 逐鍵 50 欄位特徵
    ├── summaries.json         # 整曲流暢度與統計指標
    ├── windows.jsonl          # ml-dataset 18 維滑動視窗
    ├── windows.npz            # 壓縮 NumPy 張量（需安裝 numpy）
    └── manifest.json          # 切分統計與 train-only Z-score 參數
```

大規模訓練（數千份以上譜面）建議將 `notes.jsonl` / `windows.jsonl` 轉存為 **Parquet** 或 **WebDataset** 分片格式，以便串流讀取與多機訓練。

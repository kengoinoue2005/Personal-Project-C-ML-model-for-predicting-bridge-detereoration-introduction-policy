# Personal-Project-C-ML-model-for-predicting-bridge-detereoration-introduction-policy
Data-driven bridge deck deterioration prediction using US NBI big data (1995–2025) &amp; LightGBM. Achieves ~95% recall of critical sub-4 bridges while cutting inspection volume by 15.8% vs. rating-only baselines, paired with a hybrid inspection policy &amp; data platform design.

# Data-Driven-Bridge-Deck-Deterioration-Prediction-and-RBI-Platform
A machine learning pipeline using 30 years of US NBI big data (1995–2025) and LightGBM to predict 10-year bridge deck deterioration, capturing ~95% of critical sub-4 bridges while reducing field inspections by 15.8% vs. rating-only baselines, paired with a hybrid inspection policy & data platform design.  
米国NBIビッグデータ（1995〜2025年）とLightGBMを用いた10年後橋梁床版劣化予測モデル。危険橋梁（判定4以下）の約95%を捕捉しつつ不要点検を直近判定比15.8%削減し、急速劣化の統計検証と簡易点検併用型データ基盤を設計。

## 【English Version】

A data-driven bridge maintenance modeling and Risk-Based Inspection (RBI) platform design built on 30 years of U.S. National Bridge Inventory (NBI) longitudinal records (1995–2025) integrated with meteorological data, aimed at overcoming severe municipal engineering shortages and aging road infrastructure.

### 1. Data Engineering & Feature Architecture

* **Climatic Domain Alignment**: Extracted ~150,000 bridges across **26 states east of the Mississippi River plus Washington, D.C.** from the FHWA NBI database (biennial inspection cycles) to match temperate, humid, and freeze-thaw climatic conditions relevant to Japanese road infrastructure.
* **Data Cleansing & Leakage Prevention**: Filtered out bridges with recorded major reconstruction (`YEAR_RECONSTRUCTED_106 >= 1995` or `IS_REPAIRED_FLAG == 1`) and unrecorded sudden score jumps ($\Delta \text{Condition} \ge +2$ in a 2-year interval) to isolate natural deterioration. The 2015–2025 cohort was split into **Train (60%) / Validation (20%) / Test (20%)** via stratified sampling across `(2015 Condition × 10-Year Drop Class)`, while historical 10-year spans (**2003–2013** and **2005–2015**) were appended **exclusively to the training set** (~189,000 samples) to prevent data leakage.
* **25 Domain-Specific Features**: Engineered 20 continuous and 5 categorical attributes anchored at $t_0 = 2015$ across four physical dimensions:
  * *Historical Inspection Trajectory (3)*: `DECK_COND_2015`, `DYNAMIC_STAGNATION_YEARS` (consecutive years at baseline score), and `DYNAMIC_DEGRADATION_RATE` (1995–2015 annualized drop).
  * *Climatic & Geographic Stressors (9)*: `FREEZE_THAW_CYCLES`, `DAYS_BELOW_0C`, `MIN_TEMP`, `AVG_TEMP`, `TIME_OF_WETNESS`, `TOTAL_PRECIP`, `AVG_RELATIVE_HUMIDITY`, `LAT_DECIMAL`, and `LONG_DECIMAL`.
  * *Traffic & Mechanical Loading (4)*: `ADT_029`, `PERCENT_ADT_TRUCK_109`, `CUMULATIVE_TRUCK_LOAD` ($\text{ADT} \times \text{Truck Share} \times \text{Age}$), and `DESIGN_LOAD_031`.
  * *Structural & Protective Attributes (9)*: `BASE_AGE`, `STRUCTURE_LEN_MT_049`, `MAX_SPAN_LEN_MT_048`, `SPAN_TO_WIDTH_RATIO`, `ROADWAY_WIDTH_MT_051`, `STRUCTURE_KIND_043A`, `STRUCTURE_TYPE_043B`, `DECK_STRUCTURE_TYPE_107`, and `DECK_PROTECTION_108C`.

### 2. Modeling Strategy & Constrained Optimization

#### Multi-Class Probabilistic LightGBM
Instead of binary classification, **LightGBM** predicts a 6-class probability distribution over 10-year rating drops $\Delta y \in \{0, 1, 2, 3, 4, \ge 5\}$. The critical risk score $P(\text{Condition}_{2025} \le 4)$ is derived by summing probabilities where $\text{Condition}_{2015} - \Delta y \le 4$, capturing non-linear interactions between environmental stressors, structural specifications, and traffic loading.

#### Optuna Constrained Bayesian Optimization
Hyperparameters were tuned via Optuna to **minimize total inspection volume subject to maintaining $\ge 95\%$ Recall** on critical sub-4 bridges on the validation set. Loss weighting combined inverse-frequency power scaling (`class_weight_power = 0.367`) with a danger-zone penalty multiplier (`danger_boost_factor = 7.23`, `learning_rate = 0.026`, `num_leaves = 41`, `max_depth = 10`, `min_child_samples = 19`).

#### Out-of-Sample Benchmark Performance
* **Proposed Multi-Attribute Model**: Captures **94.58%** of sub-4 bridges while flagging **39.45%** of total bridges (and **42.35%** at strict $\ge 95\%$ recall) on the unseen test set ($N = 14,472$).
* **Rating-Only Baseline**: Requires inspecting **58.13%** of bridges to achieve 95% recall, demonstrating a **15.78 percentage-point reduction** in unnecessary field inspections.

### 3. Statistical Feature Analysis & Rapid Deterioration Investigation

#### Tree Gain vs. Univariate Effect Size (OLS & ANOVA)
* **LightGBM Total Gain**: Dominated by `DECK_COND_2015`, `BASE_AGE`, `LONG_DECIMAL`, `DYNAMIC_DEGRADATION_RATE`, and `FREEZE_THAW_CYCLES` (categorical features rank lower in cumulative gain due to fewer split depths per tree).
* **Univariate Analysis**: Evaluated each feature independently using log-space significance $-\log_{10}(p)$ and Interquartile Range impact ($\Delta_{\text{IQR}}$). Structural specifications (`STRUCTURE_TYPE_043B`, `DECK_STRUCTURE_TYPE_107`, `DESIGN_LOAD_031`, `DECK_PROTECTION_108C`) ranked within the top 7 determinants, while negative univariate slopes for `BASE_AGE` and `DYNAMIC_DEGRADATION_RATE` reflected **survivorship bias** (vulnerable older bridges were previously reconstructed and excluded) and **floor effects**.

#### Anomaly Investigation of Uncaptured Rapid Drops (`7/8 → ≤ 4`)
* **Step-Function Drop Analysis**: Among healthy bridges (rating 7 or 8 in 2015) dropping to $\le 4$ by 2025, **84.85%** experienced a sudden drop of $\ge 2$ points within a single 2-year cycle.
* **Mann-Whitney U Test**: Comparing maximum 2-year drops between captured ($n=19$, mean $2.42$) and missed ($n=26$, mean $2.31$) test cases yielded **$p = 0.4993$**, proving no statistically significant difference in drop velocity. Together with tree-depth regularization checks, missed rapid failures are attributed to **unobserved latent mechanisms**—internal concrete delamination/soilification beneath asphalt overlays, extreme flood/scour shocks, and inter-inspector rating variance ($\pm 1\text{–}2$ grades documented in FHWA studies).

### 4. System Architecture & Hybrid Inspection Proposal (Summary)

* **Two-Tier Hybrid Inspection Regime**: High-risk bridges flagged by AI (~42.4%) undergo full close visual and sounding inspections, while low-risk bridges (~57.6%) transition to **Simplified Inspections** (2–3 person teams using high-zoom cameras, UAVs, and differential comparison against prior CAD/photo records without snooper trucks or lane closures—cutting unit cost to ~25% and overall national inspection expenditure by **~21.6% / ¥14.1B annually**).
* **Next-Generation National Bridge Data Platform**: Integrates inspection records (xROAD), meteorological data (AMeDAS), and traffic census data with offline-capable field tablets, municipal role-based access controls, dual-tier public access (citizen GUI Web API + researcher bulk download), and transfer learning from U.S. NBI data to domestic bridges.

---

## 【日本語版】

インフラ老朽化と自治体における土木専門職員の深刻な不足（市町村の約半数で0名）を背景に、米国連邦ハイウェイ局（FHWA）の道路橋ビッグデータ（NBI：1995〜2025年）と気象データを統合し、10年後の橋梁床版劣化予測モデルとリスクベース点検（RBI）プラットフォームを設計したプロジェクトです。

### 1. データ抽出・特徴量エンジニアリング

* **気候ドメイン整合と抽出**: 米国NBI（原則2年おきの点検パネルデータ）から、日本の温暖湿潤・積雪寒冷・凍結融解環境と類似する**ミシシッピ川以東の26州およびワシントンD.C.（約15万橋）**を抽出・結合しました。
* **データクレンジングとリーク防止**: 純粋な自然劣化を学習するため、1995年以降の大規模改修記録がある橋梁（`YEAR_RECONSTRUCTED_106 >= 1995` または `IS_REPAIRED_FLAG == 1`）および2年間隔で判定が2段階以上急上昇した記録を除外しました。2015〜2025年データを`(2015年判定 × 10年間低下クラス)`で**学習（60%）・検証（20%）・テスト（20%）**に層化分割し、過去10年スパン（**2003→2013年**、**2005→2015年**）は**学習データのみ**に結合（約18.9万件）することでデータリークを完全に防止しました。
* **25説明変数の設計**: 基準年（2015年）時点で観測可能な情報から、連続20変数・カテゴリカル5変数を構築しました。
  * *過去の点検履歴・動的指標（3変数）*: `DECK_COND_2015`（2015年判定）、`DYNAMIC_STAGNATION_YEARS`（同一判定の連続滞留年数）、`DYNAMIC_DEGRADATION_RATE`（過去20年間の年平均低下速度）。
  * *気象・地理ストレス（9変数）*: `FREEZE_THAW_CYCLES`（累積凍結融解回数）、`DAYS_BELOW_0C`、`MIN_TEMP`、`AVG_TEMP`、`TIME_OF_WETNESS`、`TOTAL_PRECIP`、`AVG_RELATIVE_HUMIDITY`、`LAT_DECIMAL`、`LONG_DECIMAL`。
  * *交通・物理負荷（4変数）*: `ADT_029`、`PERCENT_ADT_TRUCK_109`、`CUMULATIVE_TRUCK_LOAD`（$\text{ADT} \times \text{大型車率} \times \text{築年数}$）、`DESIGN_LOAD_031`（設計活荷重）。
  * *構造・防食属性（9変数）*: `BASE_AGE`（築年数）、`STRUCTURE_LEN_MT_049`、`MAX_SPAN_LEN_MT_048`、`SPAN_TO_WIDTH_RATIO`、`ROADWAY_WIDTH_MT_051`、`STRUCTURE_KIND_043A`、`STRUCTURE_TYPE_043B`、`DECK_STRUCTURE_TYPE_107`、`DECK_PROTECTION_108C`（床版防食対策有無）。

### 2. モデリング手法と最適化アルゴリズム

#### 多クラス確率予測型 LightGBM
単なる二値分類ではなく、2015年から2025年にかけての判定低下幅 $\Delta y \in \{0, 1, 2, 3, 4, \ge 5\}$ の6クラス確率分布を **LightGBM** で推定し、$\text{Condition}_{2015} - \Delta y \le 4$ となる確率和を「10年後に危険域（判定4以下）へ到達するリスク確率」として算出しました。

#### Optunaによる制約付きベイズ最適化
検証データ上で**「判定4以下となる危険橋梁の捕捉率（Recall）95%以上」**を制約条件とし、点検フラグを立てる全体数を最小化するハイパーパラメータを探索しました。クラス頻度の逆数重み（`class_weight_power = 0.367`）に危険域ペナルティ倍率（`danger_boost_factor = 7.23`）を組み合わせることで、見逃し抑制と点検効率化を両立しています（`learning_rate = 0.026`, `num_leaves = 41`, `max_depth = 10`, `min_child_samples = 19`）。

#### テストデータにおける定量性能
* **提案モデル（25属性反映 LightGBM）**: 未知のテストデータ（$N = 14,472$）において捕捉率 **94.58%** を全橋梁の **39.45%** の点検で達成（厳密な95%超の捕捉率では **42.35%**）。
* **比較ベースライン（直近判定スコアのみ）**: 95%捕捉に全橋梁の **58.13%** の点検が必要であり、属性反映により不要な詳細点検を **15.78ポイント削減** できることを実証しました。

### 3. 説明変数の影響定量化と「急速劣化挙動」の統計検証

#### 累積情報利得（Gain）と単変量解析（単回帰・ANOVA）の比較
* **LightGBM 累積情報利得**: `DECK_COND_2015`、`BASE_AGE`、`LONG_DECIMAL`、`DYNAMIC_DEGRADATION_RATE`、`FREEZE_THAW_CYCLES` が上位を占めました（カテゴリカル変数は決定木内での分岐回数が限られるため累積Gainでは下位に算出）。
* **単変量解析による影響量評価**: 各変数と10年間下落幅の関係を、対数有意性 $-\log_{10}(p)$ と四分位範囲（Q3–Q1）あたりの下落量差で評価した結果、主構造形式・床版形式・設計活荷重・防食対策といった構造仕様（カテゴリ変数）が上位7位以内に集中しました。また、築年数や過去劣化速度が単回帰で負の相関を示す現象は、脆弱な高経年橋がすでに補修され除外されている**生存バイアス**と、低スコア橋の下落鈍化（**床効果**）によるものであることを特定しました。

#### 捕捉できなかった急速劣化橋梁（`7/8 → ≤ 4`）の統計検証
* **2年間隔の最大下落幅分析**: 2015年判定7/8から2025年判定4以下へ下落した橋梁の **84.85%** が、単一の2年間隔で2段階以上急落する非線形挙動を示しました。
* **マン・ホイットニーのU検定**: テストデータにおいて、捕捉できた群（19件・平均最大下落幅 2.42段階）と見逃した群（26件・同 2.31段階）を比較した結果、**$p = 0.4993$** で有意差は認められませんでした。決定木の深さ探索結果（過学習抑制のため上限未達）と併せ、現行25変数内にはこれ以上の識別特徴が存在しないと結論付け、既往研究とも整合する**①アスファルト舗装下の土砂化・塩害による内部劣化の急顕在化、②豪雨・洗掘等の突発的外力、③点検員間の主観的ばらつきやアンカリング是正（ヒューマンエラー）**が主因であることを整理しました。

### 4. 社会実装に向けた制度・システム提案（概要）

* **簡易点検を組み合わせた二段階点検制度**: AIが高リスクと抽出した橋梁（約42.4%）には従来の近接目視・打音による詳細点検を集中し、低リスクと予測された橋梁（約57.6%）には**「簡易点検」**（橋梁点検車・大規模交通規制を使わず、2〜3名体制で望遠カメラ・ドローンによる定点撮影と前回図面への差分記入のみを行う方式、コスト1/4と試算）を実施することで、急激な変状の監視網を100%維持しつつ全国の点検作業量・費用を **約21.6%（年間約141億円）削減** します。
* **新・全国橋梁データプラットフォーム構想**: xROAD・気象庁アメダス・交通量データの統合、通信圏外対応の現場入力端末、自治体土木責任者による権限・承認管理、市民向け分析Web APIと研究者向け一括ダウンロード基盤の併設、および米国モデルからの転移学習による国内実装ロードマップを提案しました。

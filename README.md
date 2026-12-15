# Personal-Project-C-ML-model-for-predicting-bridge-detereoration-introduction-policy
Data-driven bridge deck deterioration prediction using US NBI big data (1995–2025) &amp; LightGBM. Achieves ~95% recall of critical sub-4 bridges while cutting inspection volume by 15.8% vs. rating-only baselines, paired with a hybrid inspection policy &amp; data platform design.

Overview
Aging road infrastructure and severe municipal engineering shortages make uniform periodic bridge inspections unsustainable. This project develops a machine learning pipeline using 30 years of U.S. National Bridge Inventory (NBI) panel data (1995–2025) integrated with meteorological records to predict 10-year bridge deck deterioration, analyze rapid degradation anomalies, and propose a scalable Risk-Based Inspection (RBI) platform for domestic deployment.

1. Data Engineering & Preprocessing Pipeline
Data Source & Spatial Filtering
Dataset: U.S. Federal Highway Administration (FHWA) National Bridge Inventory (NBI) longitudinal records (1995–2025, biennial inspection intervals) spatially joined with local climate indicators.

Climatic Domain Alignment: Extracted bridges across 26 states east of the Mississippi River plus Washington, D.C. (~150,000 bridges) to match temperate, humid, and freeze-thaw climatic conditions relevant to Japanese road infrastructure.

Data Cleansing & Leakage Prevention
Exclusion of Non-Natural Transitions: Filtered out bridges with recorded major reconstruction (YEAR_RECONSTRUCTED_106 >= 1995 or IS_REPAIRED_FLAG == 1) as well as records exhibiting unrecorded sudden score jumps (
Δ
Condition
≥
+
2
ΔCondition≥+2 in a single 2-year interval) to isolate natural physical deterioration.

Stratified Splitting & Temporal Augmentation:

Divided the 2015–2025 cohort into Train (60%) / Validation (20%) / Test (20%) using stratified sampling across (2015 Condition Rating × 10-Year Degradation Class) to preserve rare failure distributions.

To prevent data leakage, historical 10-year spans (2003–2013 and 2005–2015) were engineered and appended exclusively to the training set (expanding training samples to ~189,000 records while keeping validation and test sets strictly out-of-sample at ~14,472–14,479 records each).

2. Feature Engineering (25 Domain-Specific Features)
Domain knowledge in structural and materials engineering was encoded into 25 features (20 continuous, 5 categorical) anchored at the baseline year (
𝑡
0
=
2015
t 
0
​
 =2015):

Historical Inspection & Dynamic Trajectory (3 features):

DECK_COND_2015: Baseline 9-scale NBI deck condition rating.

DYNAMIC_STAGNATION_YEARS: Consecutive years the bridge remained at its baseline rating prior to 
𝑡
0
t 
0
​
  (capturing latent fatigue accumulation and inspector anchoring).

DYNAMIC_DEGRADATION_RATE: Historical annualized rating drop over the preceding 20 years (1995–2015).

Climatic & Geographic Stressors (9 features):

FREEZE_THAW_CYCLES, DAYS_BELOW_0C, MIN_TEMP, AVG_TEMP, TIME_OF_WETNESS, TOTAL_PRECIP, AVG_RELATIVE_HUMIDITY, LAT_DECIMAL, LONG_DECIMAL.

Traffic & Mechanical Loading (4 features):

ADT_029 (Average Daily Traffic), PERCENT_ADT_TRUCK_109, CUMULATIVE_TRUCK_LOAD (
ADT
×
Truck Share
×
Age
ADT×Truck Share×Age), and DESIGN_LOAD_031 (categorical).

Structural & Protective Attributes (9 features):

BASE_AGE, STRUCTURE_LEN_MT_049, MAX_SPAN_LEN_MT_048, SPAN_TO_WIDTH_RATIO, ROADWAY_WIDTH_MT_051, STRUCTURE_KIND_043A, STRUCTURE_TYPE_043B, DECK_STRUCTURE_TYPE_107, and DECK_PROTECTION_108C (membrane/epoxy protection).

3. Machine Learning Modeling & Hyperparameter Optimization
Model Architecture & Loss Formulation
Algorithm: LightGBM (Gradient Boosted Decision Trees), selected for its native handling of high-cardinality categorical splits, missing values, and non-linear interactions between environmental stressors and structural age.

Multi-Class Probabilistic Formulation: Instead of binary classification, the model predicts a 6-class probability distribution over 10-year rating drops 
Δ
𝑦
∈
{
0
,
1
,
2
,
3
,
4
,
≥
5
}
Δy∈{0,1,2,3,4,≥5}. The critical risk score 
𝑃
(
Condition
2025
≤
4
)
P(Condition 
2025
​
 ≤4) is computed by summing probabilities where 
Condition
2015
−
Δ
𝑦
≤
4
Condition 
2015
​
 −Δy≤4.

Constrained Bayesian Optimization (Optuna)
Objective: Minimize the total inspection screening rate subject to maintaining 
≥
95
%
≥95% Recall on critical sub-4 bridges on the validation set.

Custom Sample Weighting: Applied an inverse-frequency power weight (
𝑤
𝑐
∝
𝑁
𝑐
−
𝛼
w 
c
​
 ∝N 
c
−α
​
 ) combined with a danger boost multiplier for samples falling into 
Condition
≤
4
Condition≤4 (class_weight_power = 0.367, danger_boost_factor = 7.23, learning_rate = 0.026, num_leaves = 41, max_depth = 10, min_child_samples = 19).

Benchmark Performance (Out-of-Sample Test Set)
Proposed Multi-Attribute LightGBM: Achieves 94.58% Recall while flagging only 39.45% of bridges (and 42.35% at strict 
≥
95
%
≥95% recall).

Baseline (Latest Condition Rating Only): Requires inspecting 58.13% of all bridges to achieve 95% recall.

Net Efficiency Gain: Reduces unnecessary detailed field inspections by 15.78 percentage points without sacrificing safety coverage.

4. Statistical Analysis of Feature Influence & Rapid Deterioration
Univariate vs. Tree-Based Feature Importance
Total Gain Contribution (LightGBM): Dominated by DECK_COND_2015, BASE_AGE, LONG_DECIMAL, DYNAMIC_DEGRADATION_RATE, and FREEZE_THAW_CYCLES. Categorical variables exhibit lower cumulative gain due to fewer split depths per tree compared to continuous variables.

Univariate Effect Size & Significance (OLS & One-Way ANOVA): Evaluated each feature independently against 10-year rating drop using 
−
log
⁡
10
(
𝑝
)
−log 
10
​
 (p) (log-space 
𝑡
t/
𝐹
F-distributions to prevent floating-point underflow) and Interquartile Range impact (
Δ
IQR
=
∣
𝛽
∣
⋅
(
𝑄
3
−
𝑄
1
)
Δ 
IQR
​
 =∣β∣⋅(Q 
3
​
 −Q 
1
​
 ) for continuous features; 
𝑄
3
−
𝑄
1
Q 
3
​
 −Q 
1
​
  of category means for ANOVA):

Structural specifications (STRUCTURE_TYPE_043B, DECK_STRUCTURE_TYPE_107, DESIGN_LOAD_031, DECK_PROTECTION_108C) rank among the top 7 determinants in univariate effect size.

Counter-intuitive negative slopes for BASE_AGE and DYNAMIC_DEGRADATION_RATE in univariate OLS reflect survivorship bias (vulnerable older bridges were already reconstructed and filtered out) and floor effects (previously degraded bridges plateau near ratings 4–5).

Investigation of Uncaptured Rapid Deterioration (7/8 → ≤ 4)
Hypothesis Testing on Step-Function Drops: Analysis of bridges dropping from healthy states (7 or 8) to critical states (
≤
4
≤4) revealed that 84.85% experienced a sudden drop of 
≥
2
≥2 points within a single 2-year inspection cycle.

Mann-Whitney U Test: Comparing the maximum 2-year drop between captured (
𝑛
=
19
n=19, mean 
2.42
2.42) and missed (
𝑛
=
26
n=26, mean 
2.31
2.31) test cases yielded 
𝑝
=
0.4993
p=0.4993, confirming no statistically significant difference in drop velocity.

Engineering Interpretation: Combined with tree-depth regularization checks (confirming no unexploited signal remains in the 25 features without overfitting), missed rapid failures are attributed to unobserved latent mechanisms—specifically non-linear concrete delamination/soilification beneath asphalt overlays, extreme scour/flood shocks, and inter-inspector rating variance (
±
1
–
2
±1–2 grades documented in FHWA reliability studies).

5. System Architecture & Hybrid Policy Proposal (Summary)
To translate these empirical findings into practice while mitigating the risk of unpredicted rapid deterioration:

Two-Tier Hybrid Inspection Regime: High-risk bridges flagged by AI (~42.4%) undergo full hands-on close visual and sounding inspections, while low-risk bridges (~57.6%) transition to Simplified Inspections (2–3 person teams using high-zoom optics, UAVs, and differential comparison against prior CAD/photo records without lane closures or snooper trucks—cutting unit cost to ~25% and overall national inspection expenditure by ~21.6% / ¥14.1B annually).

Next-Generation National Bridge Data Platform: Proposes integrating inspection records, meteorological data (AMeDAS), and traffic census data with offline-capable field tablets, role-based municipal access controls, dual-tier public access (GUI Web API for citizens + bulk download for researchers), and transfer learning from U.S. NBI data to domestic infrastructure.

データ駆動型橋梁床版劣化予測モデルとリスクベース点検プラットフォームの構築
概要
インフラの老朽化と地方自治体における土木技術者の深刻な不足により、従来の「全橋梁一律・5年ごとの近接目視点検」は持続可能性の限界を迎えています。本研究では、米国連邦ハイウェイ局（FHWA）の道路橋データベース（NBI）の30年分のパネルデータ（1995〜2025年）と気象データを統合し、勾配ブースティング決定木（LightGBM）による10年後の床版劣化予測モデルを構築しました。さらに、予測困難な「急速劣化橋梁」の統計的検証と説明変数の定量評価を行い、安全性とコスト削減を両立するハイブリッド点検制度およびデータ基盤を設計しました。

1. データ抽出・前処理パイプライン
対象データの抽出と気候ドメインの整合
使用データ: 米国NBIの1995〜2025年（原則2年おきの点検履歴）および各地点の気象データ（気温・降水量・凍結融解サイクル等）を内部結合したデータセットを使用しました。

地理的フィルタリング: 日本の気候帯（温暖湿潤・寒冷積雪・凍結融解環境）と類似するミシシッピ川以東の26州およびワシントンD.C.（約15万橋）を抽出し、分析対象としました。

データクレンジングとデータリーク防止設計
非自然劣化の除外: 純粋な経年・環境劣化を学習させるため、1995年以降に大規模改修記録がある橋梁（YEAR_RECONSTRUCTED_106 >= 1995 または IS_REPAIRED_FLAG == 1）、および単一の2年間隔で判定スコアが2段階以上急上昇した記録（未記録の補修や誤入力ノイズ）を除外しました。

層化分割と時系列データ拡張（Data Augmentation）:

2015〜2025年のメインデータセットを、(2015年判定スコア × 10年間の低下クラス) を層化キーとして 学習データ（60%）・検証データ（20%）・テストデータ（20%） に厳密分割しました。

データリークを完全に防ぐため、過去の10年スパンデータ（2003→2013年、2005→2015年）は学習データのみに結合し、学習サンプルを約18.9万件へ拡張した上で、検証・テストデータ（各約1.45万件）は完全に未知の将来予測として評価しました。

2. 特徴量エンジニアリング（25説明変数）
基準年（2015年）時点で観測可能な情報から、土木工学・材料劣化メカニズムに基づく25変数（連続変数20・カテゴリカル変数5）を構築しました。

過去の点検履歴・動的指標（3変数）:

DECK_COND_2015: 2015年時点の9段階床版状態判定スコア。

DYNAMIC_STAGNATION_YEARS: 2015年時点の判定スコアが過去何年間連続して変化していないか（潜伏期間の長さおよび点検員のアンカリング効果を反映）。

DYNAMIC_DEGRADATION_RATE: 過去20年間（1995〜2015年）における年平均判定低下速度。

気象・地理ストレス（9変数）:

FREEZE_THAW_CYCLES（累積凍結融解回数）、DAYS_BELOW_0C（氷点下日数）、MIN_TEMP（最低気温）、AVG_TEMP（平均気温）、TIME_OF_WETNESS（年間湿潤時間）、TOTAL_PRECIP（年降水量）、AVG_RELATIVE_HUMIDITY（平均相対湿度）、LAT_DECIMAL（緯度）、LONG_DECIMAL（経度）。

交通・物理負荷（4変数）:

ADT_029（年平均日交通量）、PERCENT_ADT_TRUCK_109（大型車混入率）、CUMULATIVE_TRUCK_LOAD（
ADT
×
大型車率
×
築年数
ADT×大型車率×築年数 による累積大型車通過荷重）、DESIGN_LOAD_031（設計活荷重：カテゴリ）。

構造・防食属性（9変数）:

BASE_AGE（2015年時点の築年数）、STRUCTURE_LEN_MT_049（橋長）、MAX_SPAN_LEN_MT_048（最大スパン長）、SPAN_TO_WIDTH_RATIO（最大スパン長／全幅比）、ROADWAY_WIDTH_MT_051（幅員）、STRUCTURE_KIND_043A（主構造材料）、STRUCTURE_TYPE_043B（主構造形式）、DECK_STRUCTURE_TYPE_107（床版構造形式）、DECK_PROTECTION_108C（床版防食対策有無）。

3. 機械学習モデルの構築とハイパーパラメータ最適化
モデル構造と確率的定式化
アルゴリズム: カテゴリカル変数の最適分割や、気象ストレスと構造・交通条件の非線形な相互作用を捉えるため LightGBM を採用しました。

多クラス確率予測: 2015年から2025年にかけての判定低下幅 
Δ
𝑦
∈
{
0
,
1
,
2
,
3
,
4
,
≥
5
}
Δy∈{0,1,2,3,4,≥5} の6クラス確率分布を出力し、
Condition
2015
−
Δ
𝑦
≤
4
Condition 
2015
​
 −Δy≤4 となるクラスの確率和を「10年後に危険域（判定4以下）へ到達するリスク確率」として算出しました。

Optunaによる制約付きベイズ最適化
目的関数: 検証データにおいて「実際に判定4以下となる危険橋梁の捕捉率（Recall）95%以上」を制約条件とし、点検フラグを立てる橋梁数（点検抽出率）を最小化するハイパーパラメータを探索しました。

不均衡・危険域重み付け: クラス頻度の逆数に基づく重み（class_weight_power = 0.367）に加え、判定4以下に到達するサンプルへの損失ペナルティ倍率（danger_boost_factor = 7.23）を導入しました（最適値：learning_rate = 0.026, num_leaves = 41, max_depth = 10, min_child_samples = 19）。

テストデータにおける定量評価
提案モデル（25属性反映 LightGBM）: 捕捉率 94.58% を全橋梁の 39.45% の点検で達成（厳密な95%超の捕捉率では 42.35%）。

比較ベースライン（直近判定スコアのみ）: 95%捕捉に全橋梁の 58.13% の点検が必要。

優位性: 個別属性の反映により、安全性を維持したまま不要な詳細点検を 15.78ポイント削減 できることを実証しました。

4. 説明変数の影響定量化と「急速劣化挙動」の統計検証
モデルの情報利得（Gain）と単変量解析の比較
累積情報利得（Total Gain）: DECK_COND_2015、BASE_AGE、LONG_DECIMAL、DYNAMIC_DEGRADATION_RATE、FREEZE_THAW_CYCLES が上位を占めました（カテゴリカル変数は決定木内での分岐回数が限られるため累積Gainでは下位に位置）。

単変量解析（単回帰・一元配置分散分析）による影響量評価: 各変数と10年間下落幅の1対1の関係を、アンダーフローを回避した対数有意性 
−
log
⁡
10
(
𝑝
)
−log 
10
​
 (p) と四分位範囲（Q3–Q1）あたりの下落量差で定量化しました。

主構造形式・床版構造形式・設計活荷重・防食対策有無といった構造仕様（カテゴリカル変数）が下落量差の上位7位以内に集中し、物理的耐久性に強く影響していることを確認しました。

築年数（BASE_AGE）や過去劣化速度が単回帰で負の相関を示す現象は、脆弱な高経年橋がすでに補修され母集団から除外されている生存バイアスと、すでにスコアが低い橋の下落鈍化（床効果）に起因することを明らかにしました。

捕捉できなかった急速劣化橋梁（7/8 → ≤ 4）の統計検証
2年間隔の最大下落幅分析: 2015年に健全（7または8）だったにもかかわらず2025年に4以下へ下落した橋梁群では、84.85% が1回の点検間隔（2年）で2段階以上急落する非線形な挙動を示しました。

マン・ホイットニーのU検定: テストデータにおいて、AIが捕捉できた群（19件・平均最大下落幅 2.42段階）と見逃した群（26件・同 2.31段階）の分布を比較した結果、
𝑝
=
0.4993
p=0.4993 となり統計的有意差は認められませんでした。

工学的考察: 決定木の深さ探索結果（過学習抑制のため上限未達）と併せ、現行の25変数内にはこれ以上の識別特徴が存在しないと結論付けました。先行研究（FHWAの点検信頼性研究や国内のRC床版疲労・洗掘研究）とも整合し、こうした急落の背景には①アスファルト舗装下の土砂化や塩害による内部劣化の急激な顕在化、②豪雨・洗掘等の突発的外力、③点検員間の主観的ばらつきやアンカリング是正（ヒューマンエラー）が存在することを整理しました。

5. 社会実装に向けた制度・システム提案（概要）
以上の実証結果に基づき、AIの予測限界を制度設計で補完する社会実装モデルを提案しています。

簡易点検を組み合わせた二段階点検制度: AIが高リスクと抽出した橋梁（約42.4%）には従来の近接目視・打音による詳細点検を集中投下し、低リスクと予測された橋梁（約57.6%）には「簡易点検」（橋梁点検車・交通規制を使わず、2〜3名体制で望遠カメラ・ドローンによる定点撮影と前回図面への差分記入のみを行う方式、コスト1/4と試算）を適用することで、急激な変状の監視網を100%維持しつつ全国の点検作業量・費用を 約21.6%（年間約141億円）削減 します。

新・全国橋梁データプラットフォーム構想: xROAD・気象庁アメダス・交通量データの自動統合、オフライン環境対応の現場入力端末、自治体土木責任者による権限・承認管理、さらに市民向けGUI分析APIと研究者向け一括ダウンロード基盤を併設し、米国モデルからの転移学習を経て国内独自モデルへ発展させるロードマップを提示しました。

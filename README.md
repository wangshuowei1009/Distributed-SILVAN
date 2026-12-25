# Distributed SILVAN：通信量に関する評価実験

分散近似媒介中心性（Betweenness Centrality、以下 BC）の計算と Top-k ノードの抽出に関する実験を再現するための Python コードである。主な評価指標は実行時間や実際のネットワーク通信量ではなく、**128 bit を1 Messageとした通信量（Message 数）**である。

## 実験の概要

| 手法 | 実験①：全ノードの BC 計算 | 実験②：Top-k ノードの抽出 |
|---|---|---|
| A | Distance-vector 型の厳密 BC | 厳密 BC 計算後に Top-k を抽出 |
| B | 通信最適化 Brandes の厳密 BC モデル | 厳密 BC 計算後に Top-k を抽出 |
| C | Distributed SILVAN（絶対誤差に基づく停止判定） | Distributed SILVAN（経験分散に基づく Top-k 早期終了） |
| 評価指標 | Message 数、最大絶対 BC 誤差 | Message 数、集合一致率（Hit@k）、停止状況 |

A・B は**主要通信量を理論式で算出するモデル**であり、分散プロトコルの全処理を実装したものではない。C は単一計算機上で動作するシミュレータであり、モデル化した通信を計数する。全手法で1 Messageを128 bitとする。A・B は初期化と最終集約の通信を含まず、C はモデル化した初期化・サンプリング・検査の通信を含む。比較結果はこれらの仮定のもとで解釈する必要があり、通信量の最適性や実機の性能を保証するものではない。

## 実行環境とセットアップ

Python 3.12 および `requirements.txt` に指定した依存ライブラリのバージョンで動作確認済みである。

```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

まずは URV を用いて、各実験を1回ずつ実行できる。

```bash
python -m experiment1_bc.run --graphs URV --epsilon 0.05 --runs 1
python -m experiment2_topk.run --graphs URV --k 10% --runs 1
```

結果は `results/` 以下に CSV 形式で自動保存される。過去の実験結果や途中のサンプリングログは不要である。入力データは必要なグラフと厳密 BC のファイルだけが自動展開され、ローカルキャッシュに保存される。

## 実験①：全ノードの BC 計算

```bash
python -m experiment1_bc.run --epsilon 0.005 0.05 --runs 12 --seed-start 31 --workers 4
```

標準設定では、6種類の実ネットワークに対し、許容絶対誤差 ε = 0.005、0.05 のそれぞれで12回（乱数シード31～42）の試行を行う。δ = 0.05 に固定する。Python による実装のため、大規模ネットワークでは、特に ε = 0.005 の場合に実行時間が長くなることがある。`--graphs`、`--runs`、`--workers` を指定することで実行対象や試行数、並列数を変更できる。

- `per_run.csv`：比較対象2手法の主要通信量、Distributed SILVAN の Message 数、Bag 数、検査回数、停止理由、および実測した最大絶対 BC 誤差。
- `summary.csv`：平均値と誤差条件を満たした試行数。

## 実験②：Top-k ノードの抽出

```bash
python -m experiment2_topk.run --k 1 10 20 30 100 10% --runs 12 --seed-start 151 --workers 4
```

標準設定では、一致率の予測値の停止閾値を0.92、事後評価に用いる実測一致率の目標値を0.90とする。検査点は100 Bagから始まる所定のスケジュールに従い、通信上限には通信最適化 Brandes の主要通信量を用いる。

一致率の予測はヒューリスティックであり、**実測一致率90%以上を確率的に保証するものではない**。実測 Hit@k は、厳密 BC に基づく上位 k ノードの集合のうち、近似手法で正しく抽出できたノードの割合である。集合内の順序は評価対象としない。BC 値が等しい場合には、0始まりのノード ID が小さい順に並べる。厳密 BC は停止判定後の事後評価にのみ使用する。

要求精度を変更した実験の例：

```bash
python -m experiment2_topk.run --k 10% --target-hit 0.80 --threshold 0.82 --runs 12
```

ここで0.82は実験用の閾値の例であり、妥当性が検証済みの値ではない。

- `--target-hit`：**事後評価に用いる実測一致率の目標値**。
- `--threshold`：**実行中の一致率の予測値に対する停止閾値**。

異なる閾値を使用する場合は、その精度を独立に検証する必要がある。

成功条件は、予測値に基づく停止が成立し、実測 Hit@k が目標値以上、かつ Message 数が通信最適化 Brandes より少ないことである。停止条件を満たさなかった試行については、実際の停止結果を示す欄は空欄とする。通信上限内の最後の検査点は参考値として別途記録するが、成功した停止結果や実際に試みた全通信量を表すものではない。本シミュレータは所定の検査点と通信上限に基づく判定規則を用いており、実ネットワーク上で未知の通信上限を事前に判定できることを仮定するものではない。

## 合成ネットワークを用いた検証

```bash
# 一般性の検証：探索用56グラフ、独立検証用24グラフ
python -m experiment2_topk.run --group discovery --workers 4 --out results/discovery
python -m experiment2_topk.run --group holdout --workers 4 --out results/holdout
# コミュニティ接続構造の制御実験：24グラフ、8シード、k = コミュニティ数
python -m experiment2_topk.run --group connector --k preset --workers 4 --out results/connector_preset
# オプション：104合成グラフについて全ての k の設定を評価
python -m experiment2_topk.run --group synthetic --workers 4 --out results/synthetic_grid
```

乱数シードはグループごとに固定する。探索用：201～208、追加探索用：211～218、独立検証用：301～308、接続構造の制御実験：401～408。接続構造の制御実験における k はコミュニティ数（5または10）とし、厳密 BC を確認する前に指定する。再現性のために、入力データのスナップショットとグラフ生成コードを収録している。

合成ネットワークの実験では、最終的な提案 Top-k 手法を2種類の厳密 BC 通信モデルと比較する。補足として過去に実施した通常の SILVAN と Top-k 手法の比較は対象外である。

## Message 数の計算とコード構成

- `common/message_counter.py`：128 bit 単位のパッキング、厳密 BC の主要通信モデル、集約通信の計算式。全量送信型 Distance-vector のレコードは8 bitの種別タグ、ノード ID、距離、2つの64 bitフィールドから構成される。Distance-vector の通信量は事前に求めたグラフの直径と、全宛先の情報を送る元のスケジュールに基づいて算出する。Brandes の主要通信量は、各非自明な始点について有向辺あたり1つの128 bitレコードを送信するという仮定のもとで 2m(n−1) とする。
- `common/sampling.py`：均衡型双方向 BFS、各 Bag 内の最短経路の一様サンプリング、リンク単位のモデル通信量の計数。始点・終点の選択、ブロードキャスト、探索、接続辺情報の集約、経路の割当て、逆方向の通信を扱う。
- `experiment1_bc/silvan.py`、`stopping.py`：予備サンプリング、グループ分け、逐次的な SILVAN の停止判定の実装。Rademacher 符号の処理を含む。
- `experiment2_topk/topk.py`、`prediction.py`：提案 Top-k 手法、Bag の経験分散、一致率のオンライン予測、早期終了の実装。
- `common/exact_bc.py`：事後評価用の正規化された厳密 BC を計算する Brandes 実装（疎行列・バッチ処理版および逐次版）。A・B の分散プロトコルの完全な実装を意味するものではない。
- `datasets/`：実験に用いた入力データ、グラフの統計情報、合成ネットワークの生成コード、データの出典に関する説明。
- `tests/`：パッキング、理論値が既知のグラフにおける厳密 BC、過去の実験結果との整合性、Top-k の停止条件を満たす場合と満たさない場合のテスト。

## 仮定と制約

対象は無向・重みなしグラフの最大連結成分であり、ノード ID は0～n−1、BC は正規化する。固定長レコード、有向リンクごとのパッキング、同期通信モデルを仮定する。通信ヘッダ、物理リンクでのシリアル化、任意精度のメッセージペイロード、一般的な分散終了検出プロトコルは対象外である。

事前に算出したグラフの直径は厳密 Distance-vector の通信量計算にのみ用いる。厳密 BC を実行中の停止判定に使用することはない。A・B の通信量には初期化と最終的な Top-k の集約を含まない。70%、80%、95%の一致率目標に関する実験は、保存済みの標準実験では検証していない。Message 数の削減は実機の実行時間の短縮を保証するものではない。データセットの出典と再配布に関する注意事項は `datasets/README.md` を参照されたい。

## 参考文献

- 分散厳密 BC の全量送信モデル：Crescenzi et al., arXiv:2001.08108, Algorithm 2 SEND, Algorithm 3 RECEIVE, Theorem 1. <https://arxiv.org/abs/2001.08108>
- Distributed SILVAN：近似 BC および逐次的な停止判定に基づく手法。本実験では保存済みの実装と、経験分散に基づく Top-k 早期終了の提案手法を用いる。

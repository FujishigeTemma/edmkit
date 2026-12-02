# ResponseProofs: DESIGN.md §4 の Lean 4 証明

[`../DESIGN.md`](../DESIGN.md) §4 に挙げた命題を、`sorry` を使わずに Lean 4 + Mathlib で証明したもの。
`#print axioms` で確認したところ、どの定理も依存する公理は `propext`, `Classical.choice`, `Quot.sound` だけである。

- Lean `v4.31.0`、Mathlib `v4.31.0`（`lakefile.toml` と `lake-manifest.json` で固定）
  - v4.35 以降の Mathlib はキャッシュの取得先が `cache.mathlib.org` になっている。この環境ではそのホストに繋がらないため、`lakecache.blob.core.windows.net` から取得できる v4.31.0 を使った。

## ビルド

```sh
cd experiments/response/lean
lake exe cache get        # Mathlib のビルド済みファイルを取得する
lake build                # ResponseProofs をビルドする（sorry なし、警告なし）
lake env lean Check.lean  # 各主定理に #print axioms を実行する
```

## 設定（`ResponseProofs/Basic.lean`）

- `FinProb Ω` は有限確率空間を表す。重みは `p ω ≥ 0`、`∑ ω, p ω = 1` を満たす。
- `E P f = ∑ ω, p ω * f ω` は期待値。
- `cmean P f w a` はファイバー `{w = a}` 上での `f` の p 加重平均で、`E[f | w = a]` に当たる。質量 0 のファイバーでは 0 とする。
  - `condExp P f w ω = cmean P f w (w ω)` は確率変数としての `E[f | w]`。
  - `resid P x w = x − E[x|w]` は残差 `v`。
  - `condVar P x w = E[v² | w]` は条件付き分散。
  - `theta P x y w = E[v·y] / E[v²]` は推定対象 θ。
- 条件付けを `(x, w)` で行うときは、条件付け変数を `fun ω => (x ω, w ω) : Ω → ℝ × W` とする。
- 仮定は台（`0 < p ω` を満たす点）の上でだけ課す（a.s. 版）。質量 0 のファイバーで `condExp` がどう定義されているかは、結論に影響しない。
- 基本補題は `E_mul_condExp` で、条件付き期待値を定める性質 `E[φ(w)·E[f|w]] = E[φ(w)·f]` を表す。正値性の仮定は要らない。

## 定理一覧

| DESIGN.md | Lean 名 | 内容 |
|---|---|---|
| §1, §4.1 | `Response.theta_zero_of_null` | 台の上で `E[y | x,w] = g(w)` なら `E[(x − E[x|w])·y] = 0`。`g` は任意（非線形でもよい） |
| §4.1 | `Response.theta_eq_zero_of_null` | 同じ仮定のもとで `θ = 0` |
| §1, §4.2 | `Response.theta_eq_weighted_slope` | `E[y | x,w] = β(w)x + g(w)` なら `E[v·y] = E[β(w)·Var(x|w)]` |
| §1 | `Response.theta_eq_weighted_average` | 同じ仮定のもとで `θ = E[β(w)Var(x|w)] / E[Var(x|w)]` |
| §4.2 | `Response.E_resid_mul_of_const_slope` | β が定数なら `E[v·y] = β·E[v²]` |
| §4.2 | `Response.theta_eq_of_const_slope` | β が定数で `E[v²] ≠ 0` なら `θ = β` |
| §2.5, §4.3 | `Response.score_decomposition` | モデルを仮定しない恒等式：`E[ψ(l̂,m̂)] = (E[vy] − βE[v²]) + E[(ℓ − l̂ − β(m − m̂))(m − m̂)]` |
| §2.5, §4.3 | `Response.orthogonal_score_bias` | `y = βx + g(w) + ε`、`E[ε | x,w] = 0` のもとで、任意の `l̂, m̂` について `E[(y − l̂ − β(x − m̂))(x − m̂)] = E[(ℓ − l̂ − β(m − m̂))(m − m̂)]` |
| §4.3 | `Response.orthogonal_score_bias_eq_zero_of_mhat` | `m̂ = E[x|w]` なら、`l̂` が何であってもスコアの期待値は 0 |
| §4.3 | `Response.score_bias_second_order` | `l̂ = ℓ + t a`、`m̂ = m + t b` なら、スコアの期待値は `t² · E[(a − βb) b]`（2次の項だけが残る） |
| §1 κ=0, §4.4 | `Response.nonidentifiable_of_no_overlap` | 台の上で `x = m(w)` なら、`y₁ = f(x,w) + ε` と `y₂ = f(x,w) + c(x − m(w)) + ε` について次の3つが成り立つ。(1) 任意の検定関数 φ で `E[φ(x,w,y₁)] = E[φ(x,w,y₂)]`。(2) `(x,w,y)` の任意の事象の確率が一致する。(3) `f(·,a)` が `x₀` で微分係数 `d` を持つとき、`y₂` の構造的傾きは `d + c`（`HasDerivAt`） |
| §4.4 | `Response.deriv_outcome₂`, `Response.response_differs_of_no_overlap` | `deriv` を使った同じ主張と、平均応答 `E[∂ₓ f]` がちょうど `c` だけ異なること |
| §0, §4.5 | `CCM.periodic_recoverable` | `x` が周期 `P` を持ち、`y` の遅延写像が mod `P` の剰余類を区別するなら、`x t = F (delay E y t)` を満たす `F` が存在する。**x と y の結合に関する仮定は無い** |
| §4.5 | `CCM.periodic_recoverable'` | DESIGN.md の言い回しどおり、両系列が周期 `P`（`P > 0`）を持つ場合の版 |
| §0, §4.5 | `CCM.gs_bidirectional` | `y = h ∘ x` で `h` が単射なら、`x = F ∘ y` を満たす `F` と `y = G ∘ x` を満たす `G` がともに存在する |

## DESIGN.md との差異

ここで証明した主張は、DESIGN.md の主張と同じか、それより強い。偽だった主張は無い。

- **§4.1・§4.2：仮定を台の上だけに課した。** 仮定 `E[y|x,w] = …` は、`0 < p ω` を満たす点でだけ要求している（a.s. 版）。
- **§4.2：`E[v²] > 0` を `E[v²] ≠ 0` に置き換えた。** `E[v²] ≥ 0` は常に成り立つので、両者は同値である。
- **§4.3：書かれている恒等式はそのまま正しい。** これをモデルを仮定しない分解 `score_decomposition` の系として示した。`score_decomposition` の第1項 `E[vy] − βE[v²]` は、部分線形モデルのもとで 0 になる。
- **§4.5 `periodic_recoverable`：使わない仮定を外した。** 証明には、`y` が周期的であることも `P > 0` も要らない。そのため主定理ではこの2つを外し、元の形は `periodic_recoverable'` として残した。
- **§4.5 `gs_bidirectional`：`[Nonempty X]` を仮定に加えた。** `X` が空で `Y` が空でないと、関数 `Y → X` が存在しない。この仮定が要るのはその退化した場合のためだけである。

## ファイル構成

- `ResponseProofs/Basic.lean`：有限確率空間、`E`、ファイバー上の条件付き期待値、基本補題
- `ResponseProofs/Theta.lean`：§4.1、§4.2
- `ResponseProofs/Orthogonal.lean`：§4.3
- `ResponseProofs/Overlap.lean`：§4.4
- `ResponseProofs/CCM.lean`：§4.5
- `Check.lean`：`#print axioms`（ライブラリのビルド対象には含めない）

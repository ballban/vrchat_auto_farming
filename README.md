# VRChat ぽこぽこファーム 自動化補助ツール

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

現在は **自動釣り MVP**・**OSC アクションシーケンサー**・**自動料理 & 15 分定期発注（Errands）** が利用できます（`PyQt6` + `numpy` + `pywin32` + 標準ライブラリのみの OSC クライアントを使用）。

## 起動方法（メインランチャー）
```powershell
python main.py
```
メイン画面から各ツール（自動釣り / 自動料理 & 定期発注 / OSC アクションシーケンサー / OSC 接続テスト）を直接起動できます（各スクリプトを個別に起動することも可能です）。

## ファイル構成
- `main.py`：各ツールページを起動するメインランチャー GUI。
- `osc_client.py`：軽量な VRChat OSC UDP クライアント（デフォルト送信先：`127.0.0.1:9000`。終了時や中断時にボタン／軸入力を自動で `0` にリセットします）。
- `test_osc.py`：ステップ 1 用の対話型テストスクリプト（OSC 接続や入力方式の確認に使用）。
- `window_capture.py`：バックグラウンドウィンドウキャプチャ（`PrintWindow` + `PW_RENDERFULLCONTENT` ベース。他のウィンドウの裏に置いても取得可能ですが、最小化はしないでください）。
- `detector.py`：EMA（指数移動平均）ベースラインを用いた純 NumPy 製のヒット検知器。
- `fishing_app.py`：PyQt6 製のバックグラウンド自動釣り GUI（ROI 指定、リアルタイム波形、検出のみのテストモード、タイムアウト時の自動再キャスト）。
- `macro_engine.py` / `macro_app.py`：VRChat OSC 用のアクションシーケンス実行エンジンおよび GUI（定点農業の視点スキャンや、料理パネル⇔発注パネルの移動マクロ作成に兼用可能）。
- `cooking_config.py` / `vision_panel.py` / `panel_clicker.py` / `cooking_app.py`：自動料理（`Take` 自動回収・調理器具タブ別の `1/2/3` 料理指定・作成中数が満たされた際の静黙待機）および 15 分ごとの定期発注（Errands、実機検証中）GUI。

## 1. 自動釣り
```powershell
python fishing_app.py
```
1. ゲーム内で **Action Menu → Options → OSC → Enabled** を有効にします。
2. プレビュー上でウキ／水しぶきの小さな領域（ROI）をドラッグして囲みます。
3. **「検出のみ（巻き上げなし・調整モード）」** でピーク値を確認してしきい値を合わせ、チェックを外して開始します。

## 2. OSC アクションシーケンサー（農業・移動マクロ）
```powershell
python macro_app.py
```
- `UseRight` / `GrabRight` / `LookHorizontal` / `LookVertical` / `Wait` を組み合わせてループ実行・単体ステップテストができます。
- 保存したプリセット（`macros/*.json`）は `cooking_app.py` の「料理パネル⇔発注パネル」移動マクロとしてもそのまま再利用できます。

## 3. 自動料理 & 15 分定期発注（Errands）
```powershell
python cooking_app.py
```
- **低干渉ハイブリッド方式**：VRChat デスクトップ版の UI（`VRC_UiShape`）は OSC の `UseRight` やバックグラウンド `PostMessage` を受け付けないため、普段の待機中（4〜7 分）は完全バックグラウンド監視を行い、**クリックする瞬間だけ** 一時フォーカス → `VK_TAB` 長押し＋微小マウス移動で動的検出座標をクリック → 元のウィンドウとマウス位置へ自動復帰します（`Alt` は送らないため Unity の `Tab` 状態が安定します）。
- **固定枠・視点キャリブレーション不要**：毎フレーム画面内のパネル領域・緑色の `Take` カード・4 つの焚き火スロットの調理中状態（彩度判定）・`Cook` ボタン行（`1 / 2 / 3`）・調理器具タブを直接動的検出します。
- **静黙待機**：チェックした調理器具タブと `1 / 2 / 3` の合計料理数以上がすでに調理中で、`Take` 対象がない場合は、ウィンドウ切り替えもタブ切り替えもせずバックグラウンドで静かに待機します。
- **クリック後の実状態検証**：`Take` 後に緑カードが減ったか、`Cook` 後に調理中枠が増えたか（または緑ボタンが変わったか）を再確認してからカウントします。
- **定期発注（Errands）**：15 分間隔（変更可）で、指定した `macro_app.py` の純 OSC 移動マクロを使って発注パネルへ移動→空き枠分だけお気に入り材料を注文→料理パネルへ戻ります。

## 備考
- `PrintWindow` で真っ黒な画面になる場合は、VRChat をボーダレスウィンドウモード（Borderless Windowed）に変更するか、`windows-capture` バックエンドへの切り替えを検討してください。

## ライセンス
[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（SPDX: `LicenseRef-MITNC-1.0`）の下で公開されています（原本：[the-shop/mitnc](https://github.com/the-shop/mitnc)）。

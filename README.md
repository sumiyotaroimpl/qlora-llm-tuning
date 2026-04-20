# Local LLM Fine-tuning

本プロジェクトは特定の独自UIフレームワークに特化したコーディングアシスタントを構築するため、Qwenシリーズ等のベースモデルに対してQLoRAを用いたファインチューニングを行う検証プロジェクトです。

## 関連資料
本リポジトリのコードは、以下の技術検証・実装プロセスに基づいています。詳細な環境構築手順やプロンプトの考察については、各記事をご参照ください。

- （公開予定）
- （公開予定）

## ファイル構成
検証のステップと役割ごとにスクリプトを分割しています。
### 独自ルール設定ファイル
- `raw_code.txt`
  - モデルに学習させる独自のルールを設定するファイルです。
### データセット生成スクリプト
- `generate_dataset_v1.py`
  - DeepSeekが単独で指示文とコードのQAデータを作成します（指示文がうまく生成されない様子を観察できます）。
- `generate_dataset_v2.py`
  - 1つ目の記事で紹介されているスクリプトです。Llamaが指示文を生成し、対応するコードをDeepSeekが生成することでQAデータを生成します。
- `generate_mass_dataset.py`
  - 2つ目の記事で紹介されているスクリプトです。Llamaが様々なシナリオに従った多様な指示文を生成し、対応するコードをDeepSeekが生成することでQAデータを生成します。
- `generate_complex_data.py`
  - 2つ目の記事で紹介されているスクリプトです。Llamaが様々なシナリオに従った複雑な指示文を生成し、対応する複雑なコードをDeepSeekが生成することでQAデータを生成します。
### テストスクリプト
- `baseline_test.py`
  - `output_baseline` ディレクトリに `qwen2.5-coder:7b`, `llama3.1:8b`, `deepseek-coder-v2` の3モデルのデフォルトのコーディング能力を検証します。
- `default_qwen.py`
  - 学習効果の比較用スクリプトです。デフォルト（学習前）のQwenの回答精度を検証することができます。
- `learned_qwen.py, learned_qwen2.py`
  - 学習済みのQwenに対して、プロンプトを与え、回答精度を検証することができます。
- `test_learned_qwen.py`
  - 2つ目の記事で紹介されているスクリプトです。学習済みのQwenに対して、ステージの異なる複数のテスト問題を与えることができます。
### その他
- `.gitkeep`
  - 空のディレクトリを保存するためのダミーファイルです。

## セットアップ
本リポジトリのコードを実行するには、Ollamaの環境構築と、Pythonの依存ライブラリのインストールが必要です。

### 1. Ollamaとモデルの準備（macOS環境の例）
```bash
# Ollamaのインストールと起動
brew install ollama
brew services start ollama

# Qwen2.5-Coder 7B
ollama pull qwen2.5-coder:7b
# Llama 3.1 8B
ollama pull llama3.1:8b
# DeepSeek-Coder-V2
ollama pull deepseek-coder-v2
```

### 2. 仮想環境の構築・アクティベート
仮想環境の利用を推奨します。
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Pythonパッケージのインストール
```bash
pip install -r requirements.txt
```

### 4. 実行
モデルの学習は以下のコマンドで実行します。各パラメータの詳細については、記事をご覧ください。
```bash
python -m mlx_lm.lora --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit --train --data data --iters 200 --batch-size 1 --learning-rate 1e-5 --adapter-path adapters
```
- `--data`: 学習データ（`train.jsonl` の配置されているディレクトリ）
- `iters`: イテレーション数

その他ファイルについては、`python` コマンドで実行することが可能です。
```bash
python ***.py
```

## 主な使用ライブラリ
- ollama
- mlx-lm

## ⚠️注意
- 複数のモデルをダウンロードするため、容量にご注意ください。
- 学習済みのQwenをテストするスクリプトは、学習用のデータセットを生成後、学習コマンドを実行し、`adapters` ディレクトリが生成されてから実行してください。
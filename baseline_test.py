import ollama
import os

# --- 設定 ---
# 比較検証するモデルのリスト
MODELS = [
    "qwen2.5-coder:7b",
    "llama3.1:8b",
    "deepseek-coder-v2"
]

# 出力先ディレクトリ（事前に作成済み）
OUTPUT_DIR = "output_baseline"

# --- テストケースの定義 ---
test_cases = [
    {
        "id": "Test_1",
        "title": "データ構造の変換（JSON処理/JavaScript）",
        "prompt": """以下のJSON配列から、`status`が"active"であるユーザーのみを抽出し、`age`の降順でソートした新しい配列を返すJavaScriptの関数を書いてください。
`[{"id": 1, "name": "Alice", "age": 25, "status": "active"}, {"id": 2, "name": "Bob", "age": 30, "status": "inactive"}, {"id": 3, "name": "Charlie", "age": 28, "status": "active"}]`
"""
    },
    {
        "id": "Test_2",
        "title": "アルゴリズムとエラーハンドリング（Python）",
        "prompt": """多重にネストされた整数のリスト（例：`[1, [2, [3, 4], 5], 6]`）を受け取り、それを平坦化（フラット化）した1次元のリストを返すPythonの関数を書いてください。
ただし、入力がリストでない場合や、リスト内に整数以外の要素（文字列など）が含まれていた場合は `ValueError` を発生させるようにエラーハンドリングを実装してください。
"""
    },
    {
        "id": "Test_3",
        "title": "クラス設計とオブジェクト指向（Python）",
        "prompt": """簡単な「銀行口座（BankAccount）」を表すPythonのクラスを作成してください。以下の要件を満たす必要があります。
1. 初期化時にアカウント名と初期残高（デフォルトは0）を設定できる。
2. `deposit` メソッドで預金できる（負の値はエラーにする）。
3. `withdraw` メソッドで引き出しできる（残高不足、または負の値はエラーにする）。
4. 現在の残高を取得する `get_balance` メソッドを持つ。
"""
    }
]

print(f"🚀 【フェーズ1: ベースライン検証】 全 {len(MODELS)} モデルのテストを開始します...\n")

# --- メイン処理 ---
for model_name in MODELS:
    print(f"==================================================")
    print(f"🤖 モデル開始: {model_name}")
    print(f"==================================================")
    
    # ファイル名に使用できない文字(:など)を置換して安全なファイル名を作成
    safe_model_name = model_name.replace(":", "-")
    output_filepath = os.path.join(OUTPUT_DIR, f"{safe_model_name}_results.md")

    # 出力用Markdownファイルの初期化
    try:
        with open(output_filepath, "w", encoding="utf-8") as f:
            f.write(f"# ベースライン検証結果: {model_name}\n\n")
    except FileNotFoundError:
        print(f"⚠️ エラー: 保存先ディレクトリ '{OUTPUT_DIR}' が見つかりません。作成してから再実行してください。")
        exit(1)

    # 各テストケースの実行
    for test in test_cases:
        print(f"▶️ 処理中: {test['id']} - {test['title']}")
        
        # 評価を安定させるため、Temperatureを0.0に設定
        options = {
            "temperature": 0.0
        }

        try:
            response = ollama.chat(
                model=model_name, 
                messages=[{
                    'role': 'user',
                    'content': test['prompt']
                }],
                options=options
            )
            
            raw_output = response['message']['content']
            
            # 結果をMarkdownに追記
            with open(output_filepath, "a", encoding="utf-8") as f:
                f.write(f"## {test['id']}: {test['title']}\n\n")
                f.write("### プロンプト\n")
                f.write(f"```text\n{test['prompt']}\n```\n\n")
                f.write("### AIの出力\n")
                f.write(f"{raw_output}\n\n")
                f.write("---\n\n")
                
            print(f"  ✅ 完了 -> {output_filepath} に追記しました")

        except Exception as e:
            print(f"  ❌ エラーが発生しました: {e}\n")
            
    print("\n")

print("🎉 全モデルのテストが完了しました！")
print(f"結果は '{OUTPUT_DIR}' ディレクトリ内のMarkdownファイルを確認してください。")
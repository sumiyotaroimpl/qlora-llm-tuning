import ollama
import json
import os

# 設定
TEACHER_MODEL = "deepseek-coder-v2"
INPUT_FILE = "raw_code.txt"
OUTPUT_FILE = "dataset_multi.jsonl"

# --- 教師モデルへのプロンプト ---
SYSTEM_PROMPT = """
あなたはAIモデルを訓練するための「高品質なデータセット」を作成する専門家です。
提供された社内独自のコードスニペットから、それをAIに書かせるための「ユーザーの指示（user）」と「期待されるAIの出力（assistant）」のペアを3パターン作成してください。

【条件】
- パターン1: 基本的な実装を求めるシンプルな指示
- パターン2: 少し具体的な条件（変数名や挙動など）を指定した指示
- パターン3: エラーハンドリングや社内ルールを強調した指示
- 出力は必ず以下のJSONフォーマットのみとし、Markdownの装飾（```json など）や解説は一切含めないでください。

[
    {"instruction": "ユーザーの指示1", "output": "コード1"},
    {"instruction": "ユーザーの指示2", "output": "コード2"},
    {"instruction": "ユーザーの指示3", "output": "コード3"},
]
"""

def generate_qa_pairs():
    if not os.path.exists(INPUT_FILE):
        print(f"エラー: '{INPUT_FILE}' が見つかりません。")
        return
    
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        raw_code = f.read()
    
    print(f"教師モデル（{TEACHER_MODEL}）がデータセットを生成中...\n")

    try:
        # 少しだけ多様性を出すためにTemperatureを0.3に設定
        response = ollama.chat(
            model=TEACHER_MODEL,
            messages=[
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': f"以下のコードからデータセットを作成してください:\n\n{raw_code}"},
            ],
            options={"temperature": 0.3}
        )

        raw_output = response['message']['content'].strip()

        # Markdownのコードブロックが混ざった場合のクリーニング
        if raw_output.startswith("```json"):
            raw_output = raw_output[7:-3].strip()
        elif raw_output.startswith("```"):
            raw_output = raw_output[3:-3].strip()
        
        # JSONとしてパース
        qa_pairs = json.loads(raw_output)

        # 学習で標準的な ChatML フォーマット（JSONL）に変換して保存
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            for pair in qa_pairs:
                chatml_format = {
                    "message": [
                        {"role": "user", "content": pair["instruction"]},
                        {"role": "assistant", "content": pair["output"]}
                    ]
                }
                f.write(json.dumps(chatml_format, ensure_ascii=False) + "\n")
        
        print(f"成功: {len(qa_pairs)}件の学習データを '{OUTPUT_FILE}' に追記しました！")
    
    except json.JSONDecodeError:
        print("JSONのパースに失敗しました。AIが不正なフォーマットを返した可能性があります。")
        print("--- 生の出力 ---")
        print(raw_output)
    except Exception as e:
        print(f"エラーが発生しました: {e}")

if __name__ == "__main__":
    generate_qa_pairs()
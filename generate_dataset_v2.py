import ollama
import json
import os

# 設定
DIRECTOR_MODEL = "llama3.1:8b"
CODER_MODEL = "deepseek-coder-v2"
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

def generate_multi_agent_dataset():
    if not os.path.exists(INPUT_FILE):
        print(f"エラー: '{INPUT_FILE}' が見つかりません。")
        return
    
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        raw_code = f.read()
    
    print(f"マルチエージェントによるデータセット生成を開始します...\n")

    # =========================================
    # Step 1: Llama 3.1 による「自然な指示文」の生成
    # =========================================
    print(f"[Step1] {DIRECTOR_MODEL} が人間の指示文を考察中...")

    director_prompt = f"""
    あなたは開発現場のシニアエンジニアです。
    以下の【社内独自コード】を部下に書かせるために、チャットや口頭で伝える「自然な日本語の指示文」を3パターン作成してください。

    【条件】
    - パターン1: 要件をストレートに伝える指示
    - パターン2: 目的（なぜそれを作るか）を混ぜた指示
    - パターン3: 少しラフで短い指示
    - 出力は必ず以下のJSON配列（文字列のリスト）のみとしてください。解説は不要です。

    [
        "自然な指示文1",
        "自然な指示文2",
        "自然な指示文3",
    ]

    【社内独自コード】
    {raw_code}
    """

    try:
        director_response = ollama.chat(
            model=DIRECTOR_MODEL,
            messages=[{'role': 'user', 'content': director_prompt}],
            options={"temperature": 0.7} # アイデア出しなので少し高めに設定
        )
        raw_instructions = director_response['message']['content'].strip()

        # Markdownクリーニング
        if raw_instructions.startswith("```json"):
            raw_output = raw_output[7:-3].strip()
        elif raw_instructions.startswith("```"):
            raw_output = raw_output[3:-3].strip()
        
        instructions = json.loads(raw_instructions)
        print(f"3パターンの指示文を生成しました。\n")
    except Exception as e:
        print(f"Step1でエラーが発生しました: {e}")
        return
    
    # =========================================
    # Step 2: DeepSeek による「コード」の生成
    # =========================================
    print(f"[Step2] {CODER_MODEL} が指示に従いコードを実装中...")

    dataset_pairs = []

    for i, instruction in enumerate(instructions):
        print(f"パターン{i + 1}のコードを生成中...")

        coder_system_prompt = f"""
        あなたは優秀なプログラマーです。以下の【社内コーディングルール（リファレンス）】を絶対に遵守して、ユーザーの指示に応じたコードを書いてください。
        出力はコードブロック（```javascript 等）のみとし、挨拶や解説は一切含めないでください。

        【社内コーディングルール（リファレンス）】
        {raw_code}
        """

        try:
            coder_response = ollama.chat(
                model=CODER_MODEL,
                messages=[
                    {'role': 'system', 'content': coder_system_prompt},
                    {'role': 'user', 'content': instruction}
                ],
                options={"temperature": 0.0} # コード生成はブレさせない
            )

            output_code = coder_response['message']['content'].strip()

            # データセットのペアとして保存
            dataset_pairs.append({
                "instruction": instruction,
                "output": output_code
            })
        
        except Exception as e:
            print(f"コード生成中にエラー: {e}")
    
    # =========================================
    # Step 3: JSONLへの保存
    # =========================================
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        for pair in dataset_pairs:
            chatml_format = {
                "messages": [
                    {'role': 'user', 'content': pair["instruction"]},
                    {'role': 'assistant', 'content': pair["output"]}
                ]
            }
            f.write(json.dumps(chatml_format, ensure_ascii=False) + "\n")
    
    print(f"\n成功: マルチエージェントによる学習データが '{OUTPUT_FILE}' に保存されました。")
if __name__ == "__main__":
    generate_multi_agent_dataset()
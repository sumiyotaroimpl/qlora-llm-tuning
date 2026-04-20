import ollama
import json
import os
import time
import re

# 設定
DIRECTOR_MODEL = "llama3.1:8b"
CODER_MODEL = "deepseek-coder-v2"
INPUT_FILE = "raw_code.txt"
OUTPUT_FILE = "train.jsonl"

# Llamaに与える「シチュエーション（ペルソナ）」のリスト
SCENARIOS = [
    "要件定義署のような、丁寧で具体的な指示",
    "Slackのチャットのような、短くて少し雑な指示",
    "「〜を直して」「〜のルールで書いて」といった、コードレビュー後の修正依頼風の指示",
    "プログラミング初心者が先輩に丸投げするような指示",
    "ビジネス側のPMが「こういう機能が欲しい」とフワッと伝えるような指示"
]

def generate_mass_dataset():
    if not os.path.exists(INPUT_FILE):
        print(f"エラー: '{INPUT_FILE}' が見つかりません。")
        return
    
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        raw_code = f.read()
    
    print(f"データセット量産スクリプトを開始します...\n")

    total_generated = 0

    # シチュエーションごとにループを回す
    for idx, scenario in enumerate(SCENARIOS):
        print("=================================================")
        print(f"[Loop {idx + 1}/{len(SCENARIOS)}] シチュエーション: {scenario}")
        print("=================================================")

        # Llamaへのプロンプト（Temperature 0.85で創造性を高める）
        director_prompt = f"""
        あなたは開発現場のシニアエンジニアです。
        以下の【社内独自コード（複数）】の中からランダムに要素をピックアップし、それを部下に書かせるための「自然な日本語の指示文」を【6〜8パターン】作成してください。

        【今回のシチュエーション（絶対遵守）】
        {scenario}

        【条件】
        - 様々なコンポーネント（ボタン、入力欄、通信など）を万遍なくお題にしてください。
        - 出力は必ず以下のJSON配列（文字列のリスト）のみとしてください。解説は一切不要です。

        [
            "指示文1",
            "指示文2",
            ...
        ]

        【社内独自コード】
        {raw_code}
        """

        try:
            # Llamaによる指示文生成
            director_response = ollama.chat(
                model=DIRECTOR_MODEL,
                messages=[{'role': 'user', 'content': director_prompt}],
                options={"temperature": 0.85} # アイデア出しなので少し高めに設定
            )
            raw_instructions = director_response['message']['content'].strip()

            # 正規表現で '[' から ']' までのJSON配列部分だけを抽出する
            match = re.search(r'\[.*\]', raw_instructions, re.DOTALL)
            if match:
                json_str = match.group(0)
                instructions = json.loads(json_str)
                print(f"Llamaが {len(instructions)} 件の指示文を生成しました。DeepSeekに渡します...\n")
            else:
                raise ValueError("出力の中にJSON配列が見つかりませんでした。")
        except Exception as e:
            print(f"Llamaの生成またはJSONパースでエラーが発生しました: {e}")
            print(f" --- Llamaの生の出力 ---\n{raw_instructions}\n------------------------")
            continue # エラーが起きても次のシチュエーションに進む


        # DeepSeekによるコード生成
        for i, instruction in enumerate(instructions):
            coder_system_prompt = f"""
            あなたは優秀なプログラマーです。以下の【社内コーディングルール】を絶対に遵守して、ユーザーの指示に応じたコードを書いてください。
            出力はコードブロック（```javascript 等）のみとし、挨拶や解説は一切含めないでください。

            【社内コーディングルール】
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

                # ChatMLフォーマットで train.jsonl に即時追記
                with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
                    chatml_format = {
                        "messages": [
                            {'role': 'user', 'content': instruction},
                            {'role': 'assistant', 'content': output_code}
                        ]
                    }
                    f.write(json.dumps(chatml_format, ensure_ascii=False) + "\n")
                
                total_generated += 1
            
            except Exception as e:
                print(f"コード生成中にエラー: {e}")
        
        # モデルに負荷をかけすぎないように少し待機
        time.sleep(2)
    
    print(f"\n完了: 合計 {total_generated} 件の学習データが '{OUTPUT_FILE}' に保存されました。")

if __name__ == "__main__":
    generate_mass_dataset()
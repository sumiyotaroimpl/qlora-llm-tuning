import ollama

# まだ何も知らない素のQwen
MODEL_NAME = "qwen2.5-coder:7b"

prompt = "ボタンを作るときは、onUnokClick を使い、onClick は使わないようにして。ラベルとアクションを渡す createUnokButton を書いてください。"

print("【Before】 素のQwen2.5-Coderの出力テスト\n")

response = ollama.chat(
    model=MODEL_NAME,
    messages=[{'role': 'user', 'content': prompt}],
    options={"temperature": 0.0}
)

print(response['message']['content'])
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

# ベースモデルと先ほど学習して出来上がったアダプター（追加の脳）を同時に読み込む
MODEL_PATH = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
ADAPTER_PATH = "adapters"

print("モデルとアダプターをロード中...")
model, tokenizer = load(MODEL_PATH, adapter_path=ADAPTER_PATH)

# 素のQwenに与えたプロンプトと同じものを与える
prompt = "ボタンを作るときは、onUnokClick を使い、onClick は使わないようにして。ラベルとアクションを渡す createUnokButton を書いてください。"

# Qwen（ChatML）のフォーマットに整形
messages=[{'role': 'user', 'content': prompt}]
formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

print("\n【After】 学習済みQwen2.5-Coderの出力テスト\n")

# make_sampler()でTemperatureを0.0に設定する
sampler = make_sampler(temp=0.0)

# 推論の実行
response = generate(
    model,
    tokenizer,
    prompt=formatted_prompt,
    sampler=sampler,
    max_tokens=300,
    verbose=False
)

clean_response = response.split("<|im_end|>")[0].strip()

print(clean_response)
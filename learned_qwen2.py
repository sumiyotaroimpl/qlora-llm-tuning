from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

# ベースモデルと先ほど学習して出来上がったアダプター（追加の脳）を同時に読み込む
MODEL_PATH = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
ADAPTER_PATH = "adapters"

print("モデルとアダプターをロード中...")
model, tokenizer = load(MODEL_PATH, adapter_path=ADAPTER_PATH)

# 素のQwenに与えたプロンプトと同じものを与える
user_prompt = "名前を入力するフォームと、送信ボタンを含んだカードUIを作って。実装には必ず createUnokCard, createUnokInput, createUnokButton の関数を使うこと。"

# Qwen（ChatML）のフォーマットに整形
messages=[{'role': 'user', 'content': user_prompt}]
formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

print("\n【After2】 汎化能力テスト（未知の複合プロンプト）\n")

# make_sampler()でTemperatureを0.0に設定する
sampler = make_sampler(temp=0.0)

# 推論の実行
response = generate(
    model,
    tokenizer,
    prompt=formatted_prompt,
    sampler=sampler,
    max_tokens=400,
    verbose=False
)

clean_response = response.split("<|im_end|>")[0].strip()

print(clean_response)
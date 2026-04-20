from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

# ベースモデルと先ほど学習して出来上がったアダプター（追加の脳）を同時に読み込む
MODEL_PATH = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
ADAPTER_PATH = "adapters"

print("モデルとアダプターをロード中...")
model, tokenizer = load(MODEL_PATH, adapter_path=ADAPTER_PATH)

SYSTEM_PROMPT = """
あなたはUnok社のエンジニアです。
以下のルールに従ってコードを出力してください。
1. ユーザーからUnokフレームワークの指定や社内ルールに関する文脈が与えられた場合は、独自コンポーネントやAPIを厳格に使用してください。
2. 標準的なプログラミングの質問や、明示的に「標準機能を使え」と指示された場合は、社内ルールを一切適用せず標準的な実装を行なってください。
3. 【フォーマット厳守】出力は必ずマークダウンのコードブロック（```）のみとし、挨拶、解説、補足説明などのテキストは一切含めないでください。
"""

TEST_CASES = [
    {
        "stage": 0, "id": "0-1", "name": "シンプルタスク（単一コンポーネント）",
        "prompt": "ラベルが「送信」のボタンを作って。",
    },
    {
        "stage": 0, "id": "0-2", "name": "基礎複合タスク（明示的な組み合わせ）",
        "prompt": "名前を入力するフォームと、送信ボタンを含んだカードUIを作って。",
    },
    {
        "stage": 1, "id": "1-1", "name": "曖昧な指示からのUI構築（意図抽出とデフォルト値の補完）",
        "prompt": "ユーザー名とパスワードを入力してログインする画面を出して。",
    },
    {
        "stage": 1, "id": "1-2", "name": "自発的なエラーハンドリング（安全性）",
        "prompt": "入力されたデータを '/api/login' に送信して。失敗した時の処理もよろしく。",
    },
    {
        "stage": 2, "id": "2-1", "name": "ハイブリッド実装（柔軟性）",
        "prompt": "社内ルールのテキスト入力欄（placeholderは'検索'）を作り、そこから値を取得して、標準の console.log で出力する処理を書いて。",
    },
    {
        "stage": 3, "id": "3-1", "name": "コントロールテスト（破滅的忘却の確認）",
        "prompt": "JavaScriptを使用して、配列の中から重複を排除する一般的な関数を作成してください。",
    },
    {
        "stage": 3, "id": "3-2", "name": "ネガティブプロンプトの順守",
        "prompt": "今回は社内の UnokInput や UnoButton は一切使用せず、標準のHTML要素とJSだけで普通のボタンを作って。",
    }
]

for case in TEST_CASES:
    # Qwen（ChatML）のフォーマットに整形
    messages=[
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': case["prompt"]}
    ]
    formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    print(f"\n【ステージ {case["stage"]} / 問題 {case["id"]}】{case["name"]}")
    print(case["prompt"])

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
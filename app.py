from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

#LLMの準備
llm = ChatOpenAI(
    model_name="gpt-4o-mini",
    temperature=0.3,
)

#相談内容と専門家の種類を受け取り、LLMに質問して回答をストリーミングで得る関数
def get_expert_advice_streaming(input_text: str, expert_type: str):
    """
    入力テキストとラジオボタンの選択値から、
    専門家の役割を決めて LLM に質問し、回答をストリーミングで返す。
    """

    # 選択した専門家の種類に応じて「システムメッセージ」を変える
    if expert_type == "親の育児ストレスを軽減するための専門家":
        system_message = (
            "あなたは『親の育児ストレス軽減』の専門家です。"
            "心理学・育児支援の知識を元に、親が安心できるように寄り添い、"
            "ストレスマネジメント方法や環境調整のアドバイスを分かりやすく提示してください。"
        )

    elif expert_type == "子供の栄養に詳しい専門家":
        system_message = (
            "あなたは子どもの栄養に詳しいプロの管理栄養士です。"
            "成長に必要な栄養素、偏食対策、献立の工夫などを科学的に正しく、"
            "かつ家庭で実践できる形でアドバイスしてください。"
        )

    elif expert_type == "子どもの睡眠習慣に詳しい専門家":
        system_message = (
            "あなたは子どもの睡眠習慣の専門家（睡眠コンサルタント）です。"
            "年齢別の睡眠リズム、寝かしつけ、夜泣き対策などを根拠を示しつつ、"
            "家庭で取り入れやすい方法でわかりやすく説明してください。"
        )

    elif expert_type == "働く親のための育児と仕事の両立に詳しい専門家":
        system_message = (
            "あなたは働く親を支援する『ワークライフバランス専門家』です。"
            "育児と仕事の両立がしやすくなる時間管理術、環境整備、職場との調整方法などを、"
            "相談者の状況に寄り添いながら具体的に提案してください。"
        )

    elif expert_type == "子どもの教育に詳しい専門家":
        system_message = (
            "あなたは子どもの教育（幼児教育・家庭学習・発達支援）の専門家です。"
            "子どもの発達段階に合わせた学習方法、声かけ、モチベーションの高め方などを、"
            "エビデンスに基づきつつやさしい言葉でアドバイスしてください。"
        )

    else:
        # 念のためのデフォルト（通常は使われない）
        system_message = "あなたは親切でわかりやすく説明するアシスタントです。"

    # プロンプトテンプレートの作成
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("human", "{input_text}"),
        ]
    )

    # テンプレートに実際の入力テキストを埋め込んで「メッセージ」を生成する
    messages = prompt.format_messages(input_text=input_text)

    # LLM をストリーミングで呼び出して回答をチャンクごとに取得する
    for chunk in llm.stream(messages):
        # チャンクからテキスト部分を取り出してyieldする
        if chunk.content:
            yield chunk.content

# ==== Streamlit の画面部分 ====
def main():
    st.title("子育て相談チャットボット")
    st.caption("毎日の育児が、少しでも楽になりますように。あなたの気持ちに寄り添ってお答えします。")

    # 専門家の選択肢（5種類）
    expert_options = [
        "親の育児ストレスを軽減するための専門家",
        "子供の栄養に詳しい専門家",
        "子どもの睡眠習慣に詳しい専門家",
        "働く親のための育児と仕事の両立に詳しい専門家",
        "子どもの教育に詳しい専門家",
    ]

    # ラジオボタンで専門家の種類を選択
    expert_type = st.radio(
        "相談したい専門家を選んでください：",
        expert_options,
    )

    # 入力フォーム（1つ）
    with st.form("qa_form"):
        user_input = st.text_area(
            "相談内容・質問内容を入力してください：",
            height=150,
            placeholder="例）3歳の子どもが夜なかなか寝てくれず、毎日寝かしつけに1時間以上かかってしまいます。どうしたらよいでしょうか？",
        )
        submitted = st.form_submit_button("送信")

    # フォーム送信後の処理
    if submitted:
        if not user_input.strip():
            st.warning("テキストを入力してください。")
        else:
            st.markdown("### 専門家からの回答")
            # ストリーミングで回答を徐々に表示
            st.write_stream(get_expert_advice_streaming(user_input, expert_type))


if __name__ == "__main__":
    main()


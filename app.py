import streamlit as st
import pandas as pd
import numpy as np

# 1. 페이지 제목 및 레이아웃 설정
st.set_page_config(page_title="AI 감성 플레이리스트", page_icon="🎵", layout="centered")

st.title("🎵 나의 감정 맞춤형 플레이리스트 추천")
st.write("오늘 당신의 하루는 어땠나요? 기분이나 심정을 일기처럼 자유롭게 적어보세요.")

# 2. 데이터베이스 로드
try:
    df = pd.read_csv("music_dataset.csv")
    st.sidebar.success("🎵 음악 데이터베이스 연결 완료!")
    st.sidebar.write(f"현재 저장된 곡 수: {len(df)}곡")
except FileNotFoundError:
    st.sidebar.error("⚠️ 'music_dataset.csv' 파일을 파이썬 파일과 같은 폴더에 넣어주세요!")

# 3. 사용자 입력창
user_input = st.text_input(
    "💬 지금 내 마음 상태 입력하기:", 
    placeholder="예: 오늘 시험을 망쳐서 너무 우울하고 속상해..."
)

# [핵심 알고리즘 1] 감정 단어 사전 정의
def analyze_emotion(text):
    emotion_vector = np.array([0.0, 0.0, 0.0, 0.0])
    words_dict = {
        '행복': [0.8, 0.0, 0.5, 0.5], '기쁨': [0.9, 0.0, 0.6, 0.4], '조아': [0.7, 0.0, 0.4, 0.6], '좋아': [0.7, 0.0, 0.4, 0.6], '설레': [0.8, 0.0, 0.7, 0.3],
        '우울': [0.0, 0.9, 0.1, 0.6], '슬퍼': [0.0, 0.8, 0.1, 0.5], '슬픔': [0.0, 0.8, 0.1, 0.5], '눈물': [0.0, 0.9, 0.0, 0.4], '망쳐': [0.1, 0.8, 0.3, 0.2], '속상': [0.1, 0.8, 0.2, 0.3],
        '신나': [0.8, 0.0, 0.9, 0.1], '화이팅': [0.7, 0.0, 0.8, 0.2], '짜증': [0.1, 0.6, 0.8, 0.1], '화나': [0.0, 0.6, 0.9, 0.1], '대박': [0.8, 0.0, 0.8, 0.2],
        '편안': [0.6, 0.1, 0.2, 0.9], '잔잔': [0.4, 0.3, 0.1, 0.9], '휴식': [0.5, 0.1, 0.2, 0.9], '심심': [0.3, 0.3, 0.2, 0.8], '나른': [0.4, 0.2, 0.1, 0.9]
    }
    count = 0
    for word, vector in words_dict.items():
        if word in text:
            emotion_vector += np.array(vector)
            count += 1
    if count == 0:
        emotion_vector = np.array([0.5, 0.2, 0.3, 0.6])
    else:
        emotion_vector = emotion_vector / count
    return emotion_vector

# [핵심 알고리즘 2] 외부 부품 없이 직접 계산하는 코사인 유사도 함수
def calculate_cosine_similarity(v1, v2_matrix):
    dot_product = np.dot(v2_matrix, v1)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2_matrix, axis=1)
    # 0으로 나누어지는 현상 방지
    return dot_product / (norm_v1 * norm_v2 + 1e-8)

# 4. 분석 및 추천 실행 버튼
if st.button("AI 음악 처방받기 ✨"):
    if user_input:
        st.write("---")
        
        user_vector = analyze_emotion(user_input)
        
        st.subheader("🔮 AI의 당신의 감정 분석 결과")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("😊 행복도", f"{user_vector[0]:.2f}")
        col2.metric("🌧️ 슬픔도", f"{user_vector[1]:.2f}")
        col3.metric("☀️ 신남 활력", f"{user_vector[2]:.2f}")
        col4.metric("🌲 평온함", f"{user_vector[3]:.2f}")
        
        music_vectors = df[['행복', '슬픔', '신남', '평온']].values
        
        # 직접 만든 함수로 유사도 계산!
        similarities = calculate_cosine_similarity(user_vector, music_vectors)
        
        df['AI 매칭 점수'] = similarities
        recommended_songs = df.sort_values(by='AI 매칭 점수', ascending=False).head(5)
        
        st.write("---")
        st.subheader("🎧 당신을 위한 AI 맞춤형 음악 처방 TOP 5")
        st.write("수학적 선형대수학(코사인 유사도)을 기반으로 추천된 리스트입니다.")
        
        for i, row in enumerate(recommended_songs.itertuples(), 1):
            with st.container():
                # 데이터프레임 구조에 맞게 인덱싱 수정
                st.write(f"**{i}위. {row.제목} - {row.아티스트}** (AI 추천 적합도: {row._7 * 100:.1f}%)")
                st.progress(max(0.0, min(float(row._7), 1.0)))
    else:
        st.error("문장을 먼저 입력해 주세요!")
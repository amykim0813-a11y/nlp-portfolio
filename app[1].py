"""
교환학생 귀국보고서 RAG 챗봇 - Streamlit 화면 (소은 1차 버전)

실행: streamlit run app.py
필요: 같은 폴더의 final_pipeline.py, data/, 환경변수 OPENAI_API_KEY
"""
import streamlit as st

from final_pipeline import answer, schools_in

st.set_page_config(page_title="교환학생 선배 챗봇", page_icon="✈️", layout="centered")

EXAMPLES = [
    "University of Mannheim 수강신청은 어떻게 하나요?",
    "KEDGE Business School와 NEOMA Business School 중 기숙사비가 더 저렴한 곳은 어디인가요?",
    "독일 협정교 중 현지 학생과 연결해 주는 버디 프로그램이 있는 곳은 어디인가요?",
]
SECTIONS = "입학 준비, 비자·항공권·보험, 기타 유의사항, 공항에서 학교까지 교통편, 수강신청, 수업, 기숙사, 교내 활동, 비용, 학점 인정, 생활 팁, 선배 조언"
TYPE_NAME = {"SIMPLE": "학교 한 곳 질문", "COMPLEX_SCHOOL": "여러 학교 비교 질문",
             "COMPLEX_SECTION": "여러 항목 질문", "COMPLEX_CONDITION": "국가 조건 질문"}

# ---------------------------------------------------------------- 사이드바
with st.sidebar:
    st.header("사용 안내")
    st.markdown("한국외국어대학교 선배들의 **교환학생 귀국보고서**를 바탕으로 답해요.")
    st.markdown("**학교 이름과 함께** 물어보면 더 정확해요.")
    st.markdown(f"**답할 수 있는 내용**\n\n{SECTIONS}")
    st.caption("만족도, 학교 순위, 취업처럼 보고서에 없는 내용은 답하기 어려워요.")
    with st.expander(f"협정교 목록 ({sum(len(v) for v in schools_in.values())}개교)"):
        for country in sorted(schools_in):
            st.markdown(f"**{country}**: " + ", ".join(sorted(schools_in[country])))
    st.divider()
    st.caption("입력한 질문은 서비스 개선을 위해 익명으로 저장됩니다.")
    if st.button("대화 지우기"):
        st.session_state.messages = []

# ---------------------------------------------------------------- 본문
st.title("✈️ 교환학생 선배 챗봇")
st.caption("한국외국어대학교 팀 Hufswitch | 귀국보고서 326편 · 협정교 69개교")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(result):
    st.caption(f"{TYPE_NAME.get(result['type'], result['type'])} · {result['route']} · {result['seconds']}초")
    with st.expander("참고한 귀국보고서 보기"):
        for n, s in enumerate(result["sources"], 1):
            st.markdown(f"**[보고서 {n}] {s['university']}** · {s['section']} · {s['semester']}")
            st.caption(s["text"][:300] + ("…" if len(s["text"]) > 300 else ""))


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("result"):
            show_sources(m["result"])

if not st.session_state.messages:
    st.markdown("**이렇게 물어보세요**")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

question = st.chat_input("예) Leiden University 기숙사는 혼자 쓰나요?") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("귀국보고서를 찾고 있어요..."):
            try:
                result = answer(question)
                st.markdown(result["answer"])
                show_sources(result)
                st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})
            except Exception as e:
                msg = "답변을 만드는 중 문제가 생겼어요. 잠시 후 다시 시도해 주세요."
                st.error(msg)
                st.caption(f"오류: {type(e).__name__}")
                st.session_state.messages.append({"role": "assistant", "content": msg})

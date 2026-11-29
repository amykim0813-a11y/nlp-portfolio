"""
교환학생 귀국보고서 RAG 챗봇 - 최종 버전 백엔드 (S3-v2 + S4 + 원문우선)

팀원 모두 이 파일을 그대로 쓰고, 화면(UI)만 각자 만든다.
    from final_pipeline import answer
    result = answer("KEDGE와 NEOMA 중 기숙사비가 더 싼 곳은?")
    result["answer"]   # 답변 문장
    result["sources"]  # 참고한 top5 청크 [{university, section, semester, text}]
    result["type"]     # 질문 유형 (SIMPLE / COMPLEX_SCHOOL / COMPLEX_SECTION / COMPLEX_CONDITION)

검색 (실험으로 확정한 최종 버전과 동일)
1. 분류: 협정교 2개 이상 → 복합-학교 / 국가명만 → 복합-조건 (규칙), 그 외는 LLM 분류
2. 처리: 단순 → 원문 검색 / 복합-학교·섹션 → 섹션 기준 분해 / 복합-조건 → S4 반복 검색
3. 합치기: 원래 질문 결과를 맨 앞에 두고 나머지로 보충 → top5
답변 규칙: 학교·학기 출처 표시, 근거 없으면 "찾지 못했다", 근거 없는 비교 결론 금지

필요: data/ 폴더의 v2.2 청크 json·임베딩 npy, 환경변수 OPENAI_API_KEY
"""
import json
import os
import re
import time
from datetime import datetime

import numpy as np
from openai import OpenAI

BASE = os.path.dirname(os.path.abspath(__file__))
DOCS_PATH = os.path.join(BASE, "data", "v2.2_report_docs_chunked.json")
EMB_PATH = os.path.join(BASE, "data", "v2.2_report_embeddings_chunked.npy")
LOG_PATH = os.path.join(BASE, "logs", "chat_log.jsonl")
EMBED_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"  # 질문 분류·분해 (실험에서 확정한 설정)
# 답변 생성: gpt-4o-mini는 여러 학교 질문에서 학교를 섞거나 빠뜨리는 경우가 있어 gpt-4.1-mini 사용
ANSWER_MODEL = os.environ.get("ANSWER_MODEL", "gpt-4.1-mini")
TOP_K = 5

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
with open(DOCS_PATH, encoding="utf-8") as f:
    docs = json.load(f)
_emb = np.load(EMB_PATH)
doc_norm = _emb / np.linalg.norm(_emb, axis=1, keepdims=True)

country_of = {d["university"]: re.sub(r"[-(].*", "", d["country"]).strip() for d in docs}
schools_in = {}
for u, c in country_of.items():
    schools_in.setdefault(c, []).append(u)

# ---------------------------------------------------------------- 학교·국가 인식
ALIASES = {
    "Hague University of Applied Sciences": ["hague", "헤이그"],
    "Leiden University": ["leiden", "레이던", "라이덴"],
    "Rotterdam University of Applied Sciences": ["rotterdam", "로테르담"],
    "Saxion University of Applied Sciences": ["saxion", "삭시온", "색시온"],
    "University of Groningen": ["groningen", "흐로닝언", "그로닝겐"],
    "University of Oslo": ["oslo", "오슬로"],
    "University of Copenhagen": ["copenhagen", "코펜하겐"],
    "University of Southern Denmark": ["southern denmark", "남덴마크", "sdu"],
    "Goethe University Frankfurt am Main": ["goethe", "괴테", "프랑크푸르트대"],
    "Osnabrueck University": ["osnabrueck", "osnabrück", "오스나브뤼크", "오스나"],
    "University of Mannheim": ["mannheim", "만하임"],
    "University of Potsdam": ["potsdam", "포츠담"],
    "Vytautas Magnus University": ["vytautas", "비타우타스"],
    "California State University, Sacramento": ["sacramento", "새크라멘토"],
    "Columbus State University": ["columbus state", "콜럼버스"],
    "CONASEP (Eastern New Mexico University)": ["eastern new mexico", "enmu"],
    "Florida International University": ["florida international", "fiu"],
    "CONASEP (Methodist University)": ["methodist", "메소디스트"],
    "Northern Michigan University": ["northern michigan"],
    "Northern State university": ["northern state"],
    "SUNY Oneonta": ["oneonta", "suny"],
    "Temple University": ["temple", "템플"],
    "Texas State University": ["texas state"],
    "Troy University": ["troy", "트로이"],
    "University of Central Missouri": ["central missouri"],
    "University of Colorado Colorado Springs": ["colorado springs", "uccs"],
    "University of Hawaii at Hilo": ["hawaii", "hilo", "하와이"],
    "University of Redlands": ["redlands", "레드랜즈"],
    "University of Texas at Dallas": ["texas at dallas", "ut dallas", "utd"],
    "University of Texas at Tyler": ["texas at tyler", "ut tyler"],
    "University of West Florida": ["west florida"],
    "EPHEC University College": ["ephec"],
    "Ghent University": ["ghent", "겐트", "헨트"],
    "University of Lucerne": ["lucerne", "루체른"],
    "Autonomous University of Madrid": ["autonomous university of madrid", "마드리드 자치대", "uam"],
    "University of Navarra": ["navarra", "나바라"],
    "University of Ljubljana": ["ljubljana", "류블랴나"],
    "National University of Singapore": ["national university of singapore", "nus", "싱가포르국립대"],
    "Singapore Management University": ["singapore management", "smu", "싱가포르경영대"],
    "University College Cork": ["cork", "코크"],
    "Bangor University": ["bangor", "뱅거"],
    "De Montfort University": ["de montfort", "드몽포트"],
    "School of Oriental and African Studies, University of London": ["soas", "oriental and african"],
    "University of Central Lancashire": ["central lancashire", "uclan"],
    "University of East Anglia": ["east anglia", "uea"],
    "University of Hertfordshire": ["hertfordshire", "하트퍼드셔"],
    "University of Southampton": ["southampton", "사우샘프턴"],
    "IULM University": ["iulm"],
    "Sapienza University of Rome": ["sapienza", "사피엔자"],
    "Anglo American University": ["anglo american"],
    "Charles University": ["charles university", "카렐대", "카를로바"],
    "University of West Bohemia": ["west bohemia"],
    "MacEwan University": ["macewan", "맥이완"],
    "Medicine Hat College (4년제 학부과정)": ["medicine hat"],
    "University of the Fraser Valley": ["fraser valley", "ufv"],
    "Juraj Dobrila University of Pula": ["pula", "풀라"],
    "Audencia Business School": ["audencia", "오당시아"],
    "EDH 그룹 (EFAP School of Communication외)": ["efap", "edh"],
    "EM Normandie Business School": ["em normandie", "normandie", "노르망디"],
    "Institut Mines-Telecom Business School": ["mines-telecom", "telecom business"],
    "KEDGE Business School": ["kedge", "케지"],
    "NEOMA Business School": ["neoma", "네오마"],
    "Sciences Po Aix": ["sciences po aix", "시앙스포 엑스"],
    "Sciences Po Lyon": ["sciences po lyon", "시앙스포 리옹"],
    "University of Tampere": ["tampere", "탐페레"],
    "Central Queensland University": ["central queensland", "cqu"],
    "Queensland University of Technology": ["queensland university of technology", "qut"],
    "Hong Kong Polytechnic University": ["polytechnic", "polyu", "홍콩폴리텍", "홍콩이공대"],
    "Lingnan University": ["lingnan", "링난"],
}
COUNTRY_ALIASES = {
    "네덜란드": ["네덜란드", "netherlands"], "노르웨이": ["노르웨이", "norway"], "덴마크": ["덴마크", "denmark"],
    "독일": ["독일", "germany"], "리투아니아": ["리투아니아", "lithuania"], "미국": ["미국", "usa", "united states"],
    "벨기에": ["벨기에", "belgium"], "스위스": ["스위스", "switzerland"], "스페인": ["스페인", "spain"],
    "슬로베니아": ["슬로베니아", "slovenia"], "싱가포르": ["싱가포르", "singapore"], "아일랜드": ["아일랜드", "ireland"],
    "영국": ["영국", "uk", "united kingdom"], "이탈리아": ["이탈리아", "italy"], "체코": ["체코", "czech"],
    "캐나다": ["캐나다", "canada"], "크로아티아": ["크로아티아", "croatia"], "프랑스": ["프랑스", "france"],
    "핀란드": ["핀란드", "finland"], "호주": ["호주", "australia"], "홍콩": ["홍콩", "hong kong"],
}


def _alias_regex(alias):
    # 영문 별칭은 단어 경계로만 인식 (예: 'pula'가 'popular' 안에서 잡히지 않게)
    esc = re.escape(alias)
    return re.compile(rf"(?<![a-z]){esc}(?![a-z])" if alias.isascii() else esc)


_PATTERNS = sorted(((a.lower(), u) for u in ALIASES for a in ALIASES[u] + [u]), key=lambda x: -len(x[0]))
_PATTERNS = [(_alias_regex(a), u) for a, u in _PATTERNS]


def find_schools(q):
    text, found = q.lower(), []
    for pat, uni in _PATTERNS:
        if pat.search(text):
            found.append(uni)
            text = pat.sub(" ", text)
    return list(dict.fromkeys(found))


def find_country(q):
    text = q.lower()
    return next((c for c, names in COUNTRY_ALIASES.items() if any(n in text for n in names)), None)


# ---------------------------------------------------------------- 프롬프트
CLASSIFY_PROMPT = """주어진 질문을 SIMPLE, COMPLEX_SCHOOL, COMPLEX_CONDITION, COMPLEX_SECTION 중 하나로 분류하시오.

핵심 기준: 질문에 포함된 주제나 키워드의 개수가 아니라, 질문에 답하기 위해 서로 다른 독립적인 근거를 별도로 확인해야 하는지를 기준으로 판단한다.

COMPLEX_SCHOOL: 여러 학교의 정보를 각각 확인하거나 비교해야 하는 경우. 질문에 협정교 이름이 2개 이상 있으면 COMPLEX_SCHOOL.
COMPLEX_CONDITION: 여러 학교 중 특정 조건을 만족하는 학교를 찾아야 하는 경우. 국가나 지역만 있고 학교 이름이 없는 질문.
COMPLEX_SECTION: 한 학교에 대해 서로 다른 섹션의 정보가 2개 이상 필요한 경우. 예: 기숙사 시설과 거주 비용은?
SIMPLE: 하나의 학교와 하나의 섹션에서 해결할 수 있는 질문. 같은 섹션 안의 여러 세부 항목을 묻는 질문도 SIMPLE.
  예: "비자 발급 절차와 소요 기간, 필요 서류는?" → SIMPLE

판단 순서: ① 여러 학교 확인·비교 → COMPLEX_SCHOOL ② 여러 학교 중 조건 탐색 → COMPLEX_CONDITION
          ③ 서로 다른 섹션 2개 이상 → COMPLEX_SECTION ④ 그 외 → SIMPLE
주의: 특정 템플릿이나 단어 조합으로 판단하지 않는다. 판단이 애매하면 SIMPLE보다 복합 유형을 선택한다.

SIMPLE, COMPLEX_SCHOOL, COMPLEX_CONDITION, COMPLEX_SECTION 중 하나만 출력하시오.

질문: {question}"""

DECOMPOSE_PROMPT = """너는 교환학생 귀국보고서 검색 시스템의 질문 분해기야.
귀국보고서는 학교마다 아래 12개 섹션으로 나뉘어 있고, 검색은 (학교, 섹션) 단위 청크에서 이루어진다.
섹션: 입학허가서 신청 / 비자·항공권·보험 / 기타 유의사항 / 공항에서 학교까지 교통편 / 수강신청 / 수업 내용 /
      기숙사 / 교내 활동 / 소요 비용 / 기타 사항(생활 팁) / 학점 인정 / 후배들에게 남기고픈 한마디

규칙:
1. 질문이 서로 다른 학교를 묻거나, 서로 다른 섹션의 정보를 함께 묻는 경우에만 나눈다.
2. 같은 섹션 안의 세부 항목은 나누지 않는다. (예: 기숙사 시설과 특징, 비자 절차와 소요 기간 → 나누지 않음)
3. 하위 질문 하나는 학교 하나의 섹션 하나만 묻는다.
4. 원래 질문에 있는 학교 이름·국가 이름은 하위 질문에 반드시 그대로 넣는다.
5. 원래 질문에 없는 학교 이름은 절대 지어내지 않는다.
6. 하위 질문은 최대 5개. 서로 거의 같은 하위 질문은 만들지 않는다.
7. 나눌 필요가 없으면 원래 질문 하나만 그대로 돌려준다.

출력 형식(JSON): {{"sub_queries": ["하위 질문1", "하위 질문2", ...]}}

질문: {question}"""

ANSWER_PROMPT = """너는 한국외국어대학교 교환학생 준비생을 돕는 상담 도우미야.
아래 [참고 보고서]는 선배들이 쓴 교환학생 귀국보고서의 일부야. 이 내용만 근거로 질문에 답해.

규칙:
1. 참고 보고서에 있는 내용만 말한다. 보고서에 없는 내용은 추측하거나 일반 상식으로 채우지 않는다.
2. 정보마다 출처를 (학교명, 학기, 보고서 번호) 형식으로 붙인다. 예: (Leiden University, 24-2학기, 보고서 2)
   학교명은 그 정보가 적힌 [보고서 n]의 머리에 있는 학교명만 쓴다. 한 학교 보고서의 내용을 다른 학교의 내용으로 말하지 않는다.
   여러 학교를 묻는 질문은 학교별로 하나씩, 그 학교의 보고서에 질문과 직접 관련된 문장이 있는지 확인한 뒤 답한다.
3. 같은 학교라도 학기마다 내용이 다르면 학기별로 나눠서 알려 준다.
4. 비교 질문은 비교 대상 학교의 근거가 모두 있을 때만 "더 저렴하다", "○○대만 해당한다" 같은 결론을 낸다.
   한쪽 학교의 정보(예: 금액)가 없으면 "비교할 수 없다"고만 말하고, 어느 쪽이 더 낫다는 결론은 절대 내지 않는다.
   일부 학교의 근거만 있으면 있는 정보만 출처와 함께 전달하고, 없는 학교는 "귀국보고서에서 관련 정보를 찾지 못했다"고 분명히 말한다.
5. 질문과 관련된 내용이 참고 보고서에 전혀 없으면, 추측하지 말고 아래처럼 답한다.
   "질문하신 내용을 귀국보고서에서 찾지 못했습니다. 학교명을 정확히 적어 주시거나, 궁금하신 항목(기숙사, 수강신청, 비용 등)을 나누어 질문해 주세요."
6. 비용·기간처럼 숫자를 비교할 때 학기마다 값이 다르면, 한 학기 값만 골라 결론 내지 말고 학기별 값을 함께 보여 준다.
   보고서마다 포함한 항목이 다르면 "보고서마다 포함 항목이 달라 단순 비교는 어렵다"고 알려 준다.
7. 한국어로, 핵심부터 간결하게 답한다.
{missing_note}
[참고 보고서]
{context}

질문: {question}"""


# ---------------------------------------------------------------- 검색
def _embed(texts):
    res = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [np.array(d.embedding) for d in res.data]


def _search(q_emb, k=10):
    scores = doc_norm @ (q_emb / np.linalg.norm(q_emb))
    top = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in top]


def _merge(ranked_lists, k=TOP_K):
    """1위끼리, 2위끼리 번갈아 합치고 중복 청크는 건너뜀. 첫 번째 목록(원래 질문)이 항상 먼저."""
    merged, seen = [], set()
    for rank in range(max(len(r) for r in ranked_lists)):
        for r in ranked_lists:
            if rank < len(r) and r[rank][0] not in seen:
                seen.add(r[rank][0])
                merged.append(r[rank])
    return merged[:k]


def classify(question):
    schools, country = find_schools(question), find_country(question)
    if len(schools) >= 2:
        return "COMPLEX_SCHOOL", schools, country
    if not schools and country:
        return "COMPLEX_CONDITION", schools, country
    res = client.chat.completions.create(model=LLM_MODEL, temperature=0,
                                         messages=[{"role": "user", "content": CLASSIFY_PROMPT.format(question=question)}])
    out = res.choices[0].message.content.strip().upper()
    label = next((l for l in ("COMPLEX_CONDITION", "COMPLEX_SECTION", "COMPLEX_SCHOOL", "SIMPLE") if l in out), "SIMPLE")
    return label, schools, country


def _decompose(question):
    res = client.chat.completions.create(model=LLM_MODEL, temperature=0, response_format={"type": "json_object"},
                                         messages=[{"role": "user", "content": DECOMPOSE_PROMPT.format(question=question)}])
    try:
        subs = [s.strip() for s in json.loads(res.choices[0].message.content).get("sub_queries", []) if str(s).strip()]
    except json.JSONDecodeError:
        subs = []
    return list(dict.fromkeys(s for s in subs if s != question))[:5]


def retrieve(question):
    """최종 버전 검색. (top5 청크 목록, 질문 유형, 처리 정보) 반환."""
    label, schools, country = classify(question)
    q_emb = _embed([question])[0]
    lists = [_search(q_emb)]  # 원래 질문 결과가 항상 맨 앞
    route = "원문 검색"
    if label == "COMPLEX_CONDITION" and country:
        allowed = set(schools_in.get(country, []))
        cands = list(dict.fromkeys(docs[i]["university"] for i, _ in lists[0] if docs[i]["university"] in allowed))[:5]
        if cands:
            lists += [_search(e) for e in _embed([f"{u} {question}" for u in cands])]
        route = f"반복 검색 ({country} 후보 {len(cands)}개교)"
    elif label != "SIMPLE":
        subs = _decompose(question)
        if subs:
            lists += [_search(e) for e in _embed(subs)]
        route = f"질문 분해 ({len(subs)}개)" if subs else "원문 검색"
    top = [{"university": docs[i]["university"], "section": docs[i]["section"], "semester": docs[i]["semester"],
            "id": docs[i]["id"], "text": docs[i]["text"], "score": round(s, 3)} for i, s in _merge(lists)]
    return top, label, {"route": route, "schools": schools, "country": country}


# ---------------------------------------------------------------- 답변 생성
def answer(question, save_log=True):
    start = time.time()
    sources, label, info = retrieve(question)
    # 비교 질문인데 top5에 근거가 없는 학교는 답변 프롬프트에 명시 (근거 없는 비교 방지)
    found = {s["university"] for s in sources}
    missing, missing_note = [], ""
    if label == "COMPLEX_SCHOOL":
        missing = [u for u in info["schools"] if u not in found]
        if missing:
            missing_note = (f"\n참고: 다음 학교의 보고서는 검색 결과에 없습니다 → {', '.join(missing)}. "
                            "이 학교에 대해서는 정보를 찾지 못했다고 답하고, 비교 결론을 내리지 않는다.\n")
    elif label == "COMPLEX_CONDITION" and info["country"]:
        # 조건형: 그 나라 협정교 중 확인하지 못한 학교를 명시 (확인 안 한 학교를 '없음'으로 단정하지 않게)
        allowed = schools_in.get(info["country"], [])
        missing = [u for u in allowed if u not in found]
        missing_note = (f"\n참고: {info['country']} 협정교는 {len(allowed)}개교({', '.join(allowed)})입니다.\n"
                        "검색된 학교마다, 그 학교의 [보고서 n]에 질문과 직접 관련된 문장이 있으면 '해당함'으로 출처와 함께 답하고, "
                        "보고서는 검색됐지만 관련 문장이 없으면 '관련 언급 없음'으로 답한다.\n"
                        "'○○뿐이다', '나머지는 없다'처럼 단정하지 않는다.\n")
    # 학교별로 묶어서 전달 (한 학교 보고서 내용을 다른 학교 것으로 말하는 오류 방지)
    by_school = {}
    for n, s in enumerate(sources, 1):
        by_school.setdefault(s["university"], []).append(f"[보고서 {n}] {s['section']} | {s['semester']}\n{s['text']}")
    context = "\n\n".join(f"===== {u} 의 보고서 (이 안의 내용은 모두 {u} 에 대한 것) =====\n" + "\n\n".join(v)
                          for u, v in by_school.items())
    res = client.chat.completions.create(model=ANSWER_MODEL, temperature=0, messages=[{"role": "user", "content":
              ANSWER_PROMPT.format(missing_note=missing_note, context=context, question=question)}])
    text = res.choices[0].message.content.strip()
    if label == "COMPLEX_CONDITION" and missing:
        # 확인하지 못한 학교는 LLM에 맡기지 않고 항상 덧붙임
        text += f"\n\n※ 이번 검색에서 확인하지 못한 {info['country']} 협정교: {', '.join(missing)}"
    result = {"question": question, "answer": text, "type": label,
              "route": info["route"], "missing_schools": missing, "sources": sources,
              "seconds": round(time.time() - start, 2)}
    if save_log:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **result,
                                "sources": [{k: s[k] for k in ("id", "university", "section", "semester", "score")}
                                            for s in sources]}, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    import sys
    for q in sys.argv[1:] or ["University of Copenhagen와 Columbus State University 중 어디가 더 비싼가요?"]:
        r = answer(q, save_log=False)
        print(f"\nQ: {q}\n[{r['type']} / {r['route']} / {r['seconds']}초]")
        for s in r["sources"]:
            print(f"  - {s['university']} | {s['section']} | {s['semester']}")
        print(r["answer"])

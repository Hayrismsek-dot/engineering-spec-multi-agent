import os
import json
import numpy as np
import streamlit as st
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

load_dotenv()

st.set_page_config(page_title="Engineering Spec Multi-Agent | Hybrid RAG", layout="wide")
client = genai.Client()

# --- CUSTOM CSS: BELİRGİN PDF YÜKLEME ALANI VE BUTONU ---
st.markdown("""
<style>
    /* Dosya yükleme kutusunu büyük, belirgin ve kesikli çerçeveli yap */
    [data-testid="stFileUploader"] {
        border: 2px dashed #38bdf8;
        border-radius: 14px;
        padding: 20px;
        background-color: rgba(56, 189, 248, 0.06);
        transition: all 0.2s ease;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #0284c7;
        background-color: rgba(56, 189, 248, 0.12);
    }
    /* İçerideki 'Browse files' butonunu parlak ve büyük yap */
    [data-testid="stFileUploader"] button {
        background-color: #0284c7 !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        padding: 0.6rem 1.4rem !important;
        border-radius: 8px !important;
        border: none !important;
        box-shadow: 0 4px 12px rgba(2, 132, 199, 0.35);
    }
    [data-testid="stFileUploader"] button:hover {
        background-color: #0369a1 !important;
    }
</style>
""", unsafe_allow_html=True)


# --- STRUCTURED OUTPUT SCHEMAS ---

class TechnicalFindings(BaseModel):
    technical_requirements: list[str]
    equipment_and_material_specs: list[str]
    missing_or_ambiguous_specs: list[str]


class RiskAudit(BaseModel):
    contractual_risks_and_penalties: list[str]
    delivery_and_payment_terms: list[str]
    compliance_warnings: list[str]


class FinalReport(BaseModel):
    executive_summary: str
    technical_agent_output: TechnicalFindings
    risk_agent_output: RiskAudit
    bid_recommendation: str


# --- 1. CHUNKING + HYBRID RETRIEVAL (BM25 + EMBEDDINGS) + RERANKING ---

def extract_and_chunk_pdf(uploaded_file, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    reader = PdfReader(uploaded_file)
    full_text = ""
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        full_text += f"\n[Page {i+1}] {text}"

    chunks = []
    start = 0
    while start < len(full_text):
        end = start + chunk_size
        chunks.append(full_text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 40]


def hybrid_retrieve_and_rerank(query: str, chunks: list[str], top_k: int = 6) -> list[str]:
    tokenized_corpus = [c.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_norm = bm25_scores / (np.max(bm25_scores) + 1e-9)

    query_emb = np.array(
        client.models.embed_content(model="gemini-embedding-001", contents=query).embeddings[0].values
    )
    chunk_embs = [
        np.array(client.models.embed_content(model="gemini-embedding-001", contents=c).embeddings[0].values)
        for c in chunks
    ]
    dense_scores = np.array([
        np.dot(query_emb, ce) / (np.linalg.norm(query_emb) * np.linalg.norm(ce) + 1e-9)
        for ce in chunk_embs
    ])
    dense_norm = (dense_scores - np.min(dense_scores)) / (np.max(dense_scores) - np.min(dense_scores) + 1e-9)

    hybrid_scores = 0.5 * bm25_norm + 0.5 * dense_norm
    candidate_indices = np.argsort(hybrid_scores)[::-1][:min(len(chunks), top_k * 2)]
    candidates = [chunks[i] for i in candidate_indices]

    rerank_prompt = f"""
    Select the top {top_k} most relevant technical/contractual excerpts for the query below.
    Return ONLY a JSON list of integers representing the 0-based indices of the best excerpts.
    Query: {query}
    Excerpts:
    {json.dumps(list(enumerate(candidates)), ensure_ascii=False)}
    """
    rerank_res = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=rerank_prompt,
        config={"response_mime_type": "application/json", "response_schema": list[int]},
    )
    selected_indices = json.loads(rerank_res.text)
    reranked = [candidates[i] for i in selected_indices if 0 <= i < len(candidates)]
    return reranked if reranked else candidates[:top_k]


# --- 2. MULTI-AGENT ORCHESTRATION ---

def run_multi_agent_pipeline(context_chunks: list[str], user_focus: str, output_lang: str) -> FinalReport:
    context_text = "\n\n---\n\n".join(context_chunks)
    lang_instruction = (
        "Write ALL output fields strictly in Turkish (Türkçe)."
        if output_lang == "Türkçe"
        else "Write ALL output fields strictly in English."
    )

    tech_prompt = f"""
    You are a Senior Civil & HVAC Technical Specification Engineer.
    {lang_instruction}
    Analyze the retrieved specification excerpts and extract exact technical requirements, material/equipment standards (concrete grades, VRF/Chiller capacities, SEER/SCOP, ISO/EN norms), and missing/ambiguous specs.
    User Focus: {user_focus}
    Excerpts:
    {context_text}
    """
    tech_res = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=tech_prompt,
        config={"response_mime_type": "application/json", "response_schema": TechnicalFindings},
    )
    tech_data = TechnicalFindings.model_validate_json(tech_res.text)

    risk_prompt = f"""
    You are a Construction & Supply Chain Contract Risk Auditor.
    {lang_instruction}
    Inspect the excerpts for delay penalties (liquidated damages), warranty liabilities, payment terms, Incoterms, and compliance traps.
    User Focus: {user_focus}
    Excerpts:
    {context_text}
    """
    risk_res = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=risk_prompt,
        config={"response_mime_type": "application/json", "response_schema": RiskAudit},
    )
    risk_data = RiskAudit.model_validate_json(risk_res.text)

    synth_prompt = f"""
    You are the Lead Engineering & Bid Director. Synthesize the outputs from the Technical Engineer Agent and Contract Risk Auditor Agent into an executive bid review.
    {lang_instruction}
    Provide a clear executive summary and a concrete Go / Conditional-Go / No-Go bid recommendation.

    Technical Findings: {tech_data.model_dump_json()}
    Risk Audit: {risk_data.model_dump_json()}
    """
    final_res = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=synth_prompt,
        config={"response_mime_type": "application/json", "response_schema": FinalReport},
    )
    return FinalReport.model_validate_json(final_res.text)


# --- 3. BILINGUAL STREAMLIT UI (MAIN WORKSPACE LAYOUT) ---

top_col1, top_col2 = st.columns([4, 1])
with top_col1:
    lang = st.radio("Language / Dil", ["English", "Türkçe"], horizontal=True)
is_tr = (lang == "Türkçe")

st.title("🏗️ Mühendislik & HVAC Şartname Analiz Ajanı" if is_tr else "🏗️ Engineering & HVAC Spec Multi-Agent Analyzer")
st.caption("Hybrid Retrieval (BM25 + Dense Embeddings) • LLM Reranking • Multi-Agent Orchestration")

st.divider()

# Ana Ekranda Belirgin Yükleme ve Sorgu Alanı
input_col1, input_col2 = st.columns([1.2, 1])

with input_col1:
    st.subheader("1. 📄 PDF Şartname / Sözleşme Yükle" if is_tr else "1. 📄 Upload Specification / Contract PDF")
    uploaded_pdf = st.file_uploader(
        "Buraya sürükleyip bırakın veya aşağıdaki mavi butona basarak PDF seçin"
        if is_tr else "Drag & drop your PDF here or click the blue button below to select a file",
        type=["pdf"]
    )

with input_col2:
    st.subheader("2. 🎯 Analiz Odağı & Başlat" if is_tr else "2. 🎯 Analysis Focus & Run")
    user_query = st.text_area(
        "Ajanların odaklanacağı teknik ve ticari maddeler:"
        if is_tr else "Technical & commercial clauses for agents to focus on:",
        value="VRF HVAC sistem kapasitesi, enerji verimliliği şartları, teslim süreleri ve cezai şartlar"
        if is_tr else "VRF HVAC system capacity, energy efficiency requirements, delivery deadlines, and penalty clauses",
        height=115
    )
    run_btn = st.button(
        "🚀 Çoklu Ajan Denetimini Başlat" if is_tr else "🚀 Run Multi-Agent Audit",
        type="primary",
        use_container_width=True
    )

if run_btn:
    if not uploaded_pdf:
        st.warning("⚠️ Lütfen önce sol taraftaki mavi alandan bir PDF dosyası yükleyin." if is_tr else "⚠️ Please upload a PDF document in the blue dropzone first.")
    else:
        with st.spinner("PDF parçalanıyor ve Hybrid Retrieval + Reranking çalışıyor..." if is_tr else "Chunking PDF & running Hybrid Retrieval + Reranking..."):
            chunks = extract_and_chunk_pdf(uploaded_pdf)
            top_chunks = hybrid_retrieve_and_rerank(user_query, chunks)

        with st.spinner("Teknik Mühendis, Risk Denetçisi ve Teklif Direktörü ajanları çalışıyor..." if is_tr else "Orchestrating Technical Engineer, Risk Auditor & Lead Bid Agents..."):
            report = run_multi_agent_pipeline(top_chunks, user_query, lang)

        st.divider()
        st.success(
            f"✅ Analiz Tamamlandı! {len(chunks)} parça işlendi -> En alakalı {len(top_chunks)} bölüm seçildi."
            if is_tr else f"✅ Analysis Complete! Processed {len(chunks)} chunks -> Reranked top {len(top_chunks)} excerpts."
        )

        st.subheader("Yönetici Özeti & Teklif Kararı" if is_tr else "Executive Summary & Bid Decision")
        st.info(report.executive_summary)
        st.markdown(f"**{'Tavsiye' if is_tr else 'Recommendation'}:** {report.bid_recommendation}")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🔧 Teknik Mühendis Ajanı" if is_tr else "🔧 Technical Engineer Agent")
            st.markdown(f"**{'Teknik Gereksinimler' if is_tr else 'Technical Requirements'}**")
            for item in report.technical_agent_output.technical_requirements:
                st.write(f"- {item}")
            st.markdown(f"**{'Ekipman & Malzeme Standartları' if is_tr else 'Equipment & Material Specs'}**")
            for item in report.technical_agent_output.equipment_and_material_specs:
                st.write(f"- {item}")
            st.markdown(f"**{'Eksik / Belirsiz Hususlar' if is_tr else 'Missing / Ambiguous Specs'}**")
            for item in report.technical_agent_output.missing_or_ambiguous_specs:
                st.write(f"- ⚠️ {item}")

        with col2:
            st.subheader("⚖️ Sözleşme & Risk Denetçisi Ajanı" if is_tr else "⚖️ Contract & Risk Auditor Agent")
            st.markdown(f"**{'Sözleşme Riskleri & Cezalar' if is_tr else 'Contractual Risks & Penalties'}**")
            for item in report.risk_agent_output.contractual_risks_and_penalties:
                st.write(f"- 🚨 {item}")
            st.markdown(f"**{'Teslimat & Ödeme Şartları' if is_tr else 'Delivery & Payment Terms'}**")
            for item in report.risk_agent_output.delivery_and_payment_terms:
                st.write(f"- {item}")
            st.markdown(f"**{'Uyumluluk Uyarıları' if is_tr else 'Compliance Warnings'}**")
            for item in report.risk_agent_output.compliance_warnings:
                st.write(f"- {item}")

        with st.expander("Kaynak Parçaları Gör (RAG Grounding)" if is_tr else "View Reranked Source Excerpts (RAG Grounding)"):
            for idx, c in enumerate(top_chunks):
                st.markdown(f"**{'Bölüm' if is_tr else 'Excerpt'} {idx+1}:** {c}")
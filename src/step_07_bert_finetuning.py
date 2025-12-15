import os
import re
import streamlit as st
import torch
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ---------------------------
# Utils: paths / loading
# ---------------------------
def resolve_root_dir() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(here) if os.path.basename(here) == "src" else here


ROOT_DIR = resolve_root_dir()
PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")
DEFAULT_MODEL_DIR = os.path.join(ROOT_DIR, "models", "bert_finetuned_legal")


CLASS_HELP = {
    "fato": "Narrativa dos acontecimentos (o que ocorreu, contexto, datas, partes, história do caso).",
    "tese": "Argumentação jurídica (fundamentos legais, jurisprudência, pedidos, teses e razões).",
    "ruido": "Trechos pouco informativos (assinaturas, cabeçalhos, repetição, OCR ruim, metadados).",
}


def inject_css():
    st.markdown(
        """
        <style>
            .title { font-size: 2.0rem; font-weight: 800; margin-bottom: 0.2rem; }
            .subtitle { opacity: 0.85; margin-bottom: 1.2rem; }
            .card {
                border: 1px solid rgba(255,255,255,0.12);
                border-radius: 14px;
                padding: 14px 16px;
                background: rgba(255,255,255,0.04);
            }
            .badge {
                display: inline-block;
                padding: 4px 10px;
                border-radius: 999px;
                font-weight: 700;
                border: 1px solid rgba(255,255,255,0.16);
                background: rgba(255,255,255,0.06);
                margin-right: 8px;
            }
            .muted { opacity: 0.75; }
            .small { font-size: 0.92rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device


@st.cache_data
def load_label_encoder(processed_dir: str) -> LabelEncoder:
    labeled_path = os.path.join(processed_dir, "labeled_1k.csv")
    if not os.path.exists(labeled_path):
        raise FileNotFoundError(f"Arquivo não encontrado: {labeled_path} (rode o Step 3)")
    df = pd.read_csv(labeled_path).dropna(subset=["label_text"])
    le = LabelEncoder()
    le.fit(df["label_text"].astype(str).values)
    return le


# ---------------------------
# Inference (chunking + avg prob)
# ---------------------------
def predict_with_chunking(
    text: str,
    tokenizer,
    model,
    id2label: dict,
    device: str,
    max_len: int = 256,
    stride: int = 128,
):
    text = (text or "").strip()
    if len(text) < 5:
        return None

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) == 0:
        return None

    chunk_size = max_len - 2  # [CLS] + [SEP]
    chunks = []
    start = 0
    while start < len(token_ids):
        chunk = token_ids[start : start + chunk_size]
        if not chunk:
            break
        input_ids = [tokenizer.cls_token_id] + chunk + [tokenizer.sep_token_id]
        attn = [1] * len(input_ids)
        chunks.append((input_ids, attn))
        if start + chunk_size >= len(token_ids):
            break
        start += stride

    probs_list = []
    with torch.no_grad():
        for input_ids, attn in chunks:
            inputs = {
                "input_ids": torch.tensor([input_ids], device=device),
                "attention_mask": torch.tensor([attn], device=device),
            }
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu()
            probs_list.append(probs)

    probs_avg = torch.stack(probs_list).mean(dim=0)
    pred_id = int(torch.argmax(probs_avg).item())
    pred_label = id2label[pred_id]
    confidence = float(probs_avg[pred_id].item())

    ranking = [{"classe": id2label[i], "probabilidade": float(p)} for i, p in enumerate(probs_avg.tolist())]
    ranking.sort(key=lambda x: x["probabilidade"], reverse=True)

    return {
        "pred_label": pred_label,
        "confidence": confidence,
        "ranking": ranking,
        "tokens_total": len(token_ids),
        "chunks": len(chunks),
    }


def split_paragraphs(text: str):
    parts = re.split(r"\n\s*\n", (text or "").strip())
    parts = [p.strip() for p in parts if len(p.strip()) > 0]
    return parts


# ---------------------------
# Streamlit UI
# ---------------------------
def main():
    st.set_page_config(page_title="Classificador de Petições (Fato/Tese/Ruído)", layout="wide")
    inject_css()

    st.markdown("<div class='title'>⚖️ Classificador de Petições Jurídicas</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>Cole um <b>trecho</b> (ou o documento inteiro) e o modelo classifica em <b>Fato</b>, <b>Tese</b> ou <b>Ruído</b>.</div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Configurações")
        model_dir = st.text_input("Caminho do modelo", value=DEFAULT_MODEL_DIR)
        mode = st.radio(
            "Modo de classificação",
            ["Documento inteiro (resultado geral)", "Por parágrafos/trechos (mais explicável)"],
            index=1,
        )
        max_len = st.slider("max_len", 64, 512, 256, step=32)
        stride = st.slider("stride", 32, 256, 128, step=32)
        show_chart = st.checkbox("Mostrar gráfico de probabilidades", value=True)

        st.markdown("---")
        st.markdown("### O que significa cada classe?")
        st.write("**Fato** → narrativa do caso")
        st.write("**Tese** → argumentação/pedidos/fundamentos")
        st.write("**Ruído** → cabeçalho/assinatura/OCR/metadados")

    # Label encoder (classes)
    le = load_label_encoder(PROCESSED_DIR)

    # Model
    if not os.path.exists(model_dir):
        st.error(f"Modelo não encontrado em: {model_dir}")
        st.stop()

    tokenizer, model, device = load_model(model_dir)

    # Map id -> label
    id2label = {i: cls for i, cls in enumerate(le.classes_)}

    # Main input
    col1, col2 = st.columns([2, 1])

    with col1:
        text = st.text_area(
            "Cole aqui a petição (texto):",
            height=260,
            placeholder="Dica: para uma demo mais clara, cole um parágrafo de 'Fato' ou um trecho de 'Tese' (fundamentos/pedidos).",
        )
        run = st.button("Classificar", type="primary")

    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Modelo / Ambiente")
        st.write(f"**Device:** `{device}`")
        st.write(f"**Classes:** {list(le.classes_)}")
        st.write(f"**Model dir:** `{model_dir}`")
        st.markdown("</div>", unsafe_allow_html=True)

    if not run:
        return

    if mode.startswith("Documento inteiro"):
        result = predict_with_chunking(text, tokenizer, model, id2label, device, max_len=max_len, stride=stride)
        if result is None:
            st.warning("Texto muito curto/vazio. Cole mais conteúdo.")
            return

        # Summary card
        pred = result["pred_label"]
        conf = result["confidence"]
        desc = CLASS_HELP.get(pred, "Classe prevista pelo modelo.")
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(
            f"<span class='badge'>Classe: <b>{pred.upper()}</b></span>"
            f"<span class='badge'>Confiança: <b>{conf:.3f}</b></span>"
            f"<span class='muted small'>Tokens≈ {result['tokens_total']} | Chunks: {result['chunks']}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(f"<div class='small'><b>Interpretação:</b> {desc}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("📄 Ver o texto que foi classificado", expanded=False):
            st.write(text)

        df_rank = pd.DataFrame(result["ranking"])
        st.subheader("Probabilidades por classe")
        st.dataframe(df_rank, use_container_width=True, hide_index=True)
        if show_chart:
            st.bar_chart(df_rank.set_index("classe")["probabilidade"])

    else:
        # Paragraph mode
        paragraphs = split_paragraphs(text)
        if len(paragraphs) == 0:
            st.warning("Cole um texto com conteúdo.")
            return

        st.markdown(
            "<div class='card'><b>Modo explicável:</b> cada parágrafo/trecho recebe uma classe e confiança. "
            "Isso facilita responder <i>“o que você está classificando?”</i>.</div>",
            unsafe_allow_html=True,
        )

        rows = []
        for i, p in enumerate(paragraphs, start=1):
            res = predict_with_chunking(p, tokenizer, model, id2label, device, max_len=max_len, stride=stride)
            if res is None:
                continue
            rows.append(
                {
                    "trecho": i,
                    "classe": res["pred_label"],
                    "confiança": round(res["confidence"], 3),
                    "chars": len(p),
                    "texto_resumo": (p[:160] + "…") if len(p) > 160 else p,
                }
            )

        if not rows:
            st.warning("Não consegui classificar (texto muito curto em todos os trechos).")
            return

        df = pd.DataFrame(rows).sort_values(["confiança"], ascending=False)

        # Most confident result as headline
        top = df.iloc[0].to_dict()
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(
            f"<span class='badge'>Trecho mais forte: <b>#{top['trecho']}</b></span>"
            f"<span class='badge'>Classe: <b>{str(top['classe']).upper()}</b></span>"
            f"<span class='badge'>Confiança: <b>{float(top['confiança']):.3f}</b></span>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.subheader("Classificação por trecho")
        st.dataframe(df[["trecho", "classe", "confiança", "chars", "texto_resumo"]], use_container_width=True, hide_index=True)

        if show_chart:
            st.subheader("Distribuição (confiança por trecho)")
            chart_df = df.set_index("trecho")[["confiança"]]
            st.line_chart(chart_df)

        # Detail viewer
        trecho_sel = st.number_input("Ver trecho completo #", min_value=1, max_value=len(paragraphs), value=1, step=1)
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"<b>Trecho #{trecho_sel}</b>", unsafe_allow_html=True)
        st.write(paragraphs[trecho_sel - 1])
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    with st.expander("📌 O que exatamente esta interface classifica?", expanded=True):
        st.write(
            """
            **Ela classifica o texto colado pelo usuário (trecho ou documento) em uma das três categorias:**
            - **FATO**: parte narrativa do caso (acontecimentos)
            - **TESE**: fundamentação jurídica / pedidos / argumentação
            - **RUÍDO**: trechos pouco informativos (assinaturas, cabeçalho, OCR, metadados)

            **Se o texto for longo**, o sistema divide em janelas (*chunks*) e agrega as probabilidades para dar um resultado final.
            Para uma apresentação mais clara, prefira colar **um trecho específico** (ou use o modo “Por parágrafos”).
            """
        )


if __name__ == "__main__":
    main()

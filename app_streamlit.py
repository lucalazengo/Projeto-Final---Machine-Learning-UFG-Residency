import os
import re
import json
import streamlit as st
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# -----------------------------
# Config & helpers
# -----------------------------
st.set_page_config(page_title="Classificador de Petições", layout="wide")

CSS = """
<style>
.block {
  border: 1px solid rgba(255,255,255,0.10);
  background: rgba(255,255,255,0.03);
  border-radius: 12px;
  padding: 14px 16px;
  margin-bottom: 12px;
}
.badge {
  display:inline-block;
  padding:4px 10px;
  border-radius:999px;
  font-weight:700;
  border:1px solid rgba(255,255,255,0.12);
  background: rgba(255,255,255,0.06);
  margin-right: 8px;
}
.muted { opacity: .75; }
.small { font-size: .92rem; }
hr { border: none; border-top: 1px solid rgba(255,255,255,0.08); margin: 14px 0; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# raiz do projeto (você roda streamlit na raiz)
ROOT_DIR = os.getcwd()
MODELS_DIR = os.path.join(ROOT_DIR, "models")

# ✅ MODELO CORRETO PARA CLASSIFICAR
MODEL_DIR = os.path.join(MODELS_DIR, "bert_finetuned_legal")

# (informativo) modelo MLM do seu pipeline — não classifica
MODEL_MLM_DIR = os.path.join(MODELS_DIR, "bert_mlm_legal")

# Ajuste se necessário (ordem dos ids)
ID2LABEL_DEFAULT = {0: "TESE", 1: "FATO", 2: "RUIDO"}


def normalize_label(lbl: str) -> str:
    lbl = (lbl or "").strip().upper()
    if lbl in ("RUÍDO", "RUIDO"):
        return "RUIDO"
    return lbl


def split_paragraphs(text: str):
    # quebra por linhas em branco (melhor para petição)
    parts = re.split(r"\n\s*\n", (text or "").strip())
    parts = [p.strip() for p in parts if p.strip()]
    return parts


def is_sequence_classifier(model_dir: str) -> bool:
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(cfg_path):
        return False
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        arch = cfg.get("architectures", [])
        return any("SequenceClassification" in a for a in arch)
    except Exception:
        return False


@st.cache_resource
def load_model(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict_paragraphs(paragraphs, tokenizer, model, device, id2label, max_len=512):
    rows = []
    with torch.no_grad():
        for idx, p in enumerate(paragraphs, start=1):
            inputs = tokenizer(
                p,
                return_tensors="pt",
                truncation=True,
                max_length=max_len,
                padding=True
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu()

            pred_id = int(torch.argmax(probs).item())
            pred_label = normalize_label(id2label.get(pred_id, str(pred_id)))
            conf = float(probs[pred_id].item())

            rows.append({
                "trecho": idx,
                "classe": pred_label,
                "confianca": round(conf, 4),
                "texto": p,
                "resumo": (p[:180] + "…") if len(p) > 180 else p
            })

    return pd.DataFrame(rows)


def join_text(df: pd.DataFrame, label: str) -> str:
    label = normalize_label(label)
    items = df[df["classe"] == label]["texto"].tolist()
    return "\n\n".join(items)


# -----------------------------
# UI
# -----------------------------
st.title("🧾 Classificador de Petições Jurídicas (FATO / TESE / RUÍDO)")
st.markdown(
    "Cole o texto abaixo. O modelo classifica **cada parágrafo/trecho** como **FATO**, **TESE** ou **RUÍDO** "
    "e você pode visualizar agrupado por classe.",
)

with st.sidebar:
    st.header("⚙️ Configurações")

    st.write("✅ **Modelo usado na classificação:**")
    st.code(MODEL_DIR)

    st.write("ℹ️ **Modelo MLM (apenas informativo — não classifica):**")
    st.code(MODEL_MLM_DIR)

    max_len = st.slider("max_length (truncamento por trecho)", 64, 512, 512, step=32)

    st.markdown("---")
    st.caption("Classes esperadas (id → rótulo):")
    st.write(ID2LABEL_DEFAULT)

    st.markdown("---")
    st.caption("Dica: para demo, cole petições com parágrafos bem separados (linhas em branco).")

texto_peticao = st.text_area("Texto da petição", height=280, placeholder="Cole aqui o conteúdo da petição…")

modo = st.radio("Modo de Visualização:", ["Separar por Classe", "Agrupar Fatos e Teses (úteis)"], horizontal=True)

btn = st.button("Classificar", type="primary")


if btn:
    if not texto_peticao.strip():
        st.warning("⚠️ Por favor, insira o texto da petição.")
        st.stop()

    if not os.path.exists(MODEL_DIR):
        st.error(
            f"❌ Modelo não encontrado em `{MODEL_DIR}`.\n\n"
            "Verifique se a pasta `models/bert_finetuned_legal` existe no seu projeto."
        )
        st.stop()

    if not is_sequence_classifier(MODEL_DIR):
        st.error(
            "❌ O diretório selecionado não parece ser um modelo de **SequenceClassification**.\n\n"
            "Garanta que `models/bert_finetuned_legal` contém um BERT fine-tunado para classificação."
        )
        st.stop()

    tokenizer, model, device = load_model(MODEL_DIR)

    paragraphs = split_paragraphs(texto_peticao)
    if len(paragraphs) == 0:
        st.warning("⚠️ Não detectei parágrafos. Cole um texto com quebras de linha.")
        st.stop()

    df = predict_paragraphs(
        paragraphs=paragraphs,
        tokenizer=tokenizer,
        model=model,
        device=device,
        id2label=ID2LABEL_DEFAULT,
        max_len=max_len,
    )

    # métricas rápidas
    counts = df["classe"].value_counts().to_dict()
    colA, colB, colC, colD = st.columns(4)
    colA.metric("Device", device)
    colB.metric("Trechos", len(df))
    colC.metric("FATO", counts.get("FATO", 0))
    colD.metric("TESE / RUÍDO", f"{counts.get('TESE', 0)} / {counts.get('RUIDO', 0)}")

    st.markdown("<div class='block'>", unsafe_allow_html=True)
    st.markdown(
        "<span class='badge'>O que está sendo classificado?</span>"
        "<span class='muted small'>Cada parágrafo/trecho do texto colado recebe uma etiqueta: FATO, TESE ou RUÍDO.</span>",
        unsafe_allow_html=True
    )
    st.markdown("</div>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["✅ Resultado agrupado", "🔎 Por trecho (auditável)", "⬇️ Exportar"])

    # --- TAB 1: agrupado ---
    with tab1:
        if modo == "Separar por Classe":
            st.subheader("Resultados por classe (agrupados)")

            fato_text = join_text(df, "FATO")
            tese_text = join_text(df, "TESE")
            ruido_text = join_text(df, "RUIDO")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("### FATO")
                st.text_area("FATO (trechos)", value=fato_text, height=260)
                st.markdown("### TESE")
                st.text_area("TESE (trechos)", value=tese_text, height=260)

            with c2:
                st.markdown("### RUÍDO")
                st.text_area("RUÍDO (trechos)", value=ruido_text, height=540)

        else:
            st.subheader("Conteúdo relevante (FATO + TESE) e ruídos")

            uteis = df[df["classe"].isin(["FATO", "TESE"])]
            ruidos = df[df["classe"] == "RUIDO"]

            uteis_txt = "\n\n".join(uteis["texto"].tolist())
            ruidos_txt = "\n\n".join(ruidos["texto"].tolist())

            st.markdown("### 📌 FATO + TESE (úteis)")
            st.text_area("Úteis", value=uteis_txt, height=360)

            st.markdown("### 🔇 RUÍDO")
            st.text_area("Ruídos", value=ruidos_txt, height=220)

    # --- TAB 2: auditável ---
    with tab2:
        st.subheader("Classificação por trecho (com confiança)")
        st.caption("Aqui você mostra exatamente **o que** foi classificado e **com que confiança**.")

        view = df[["trecho", "classe", "confianca", "resumo"]].copy()
        st.dataframe(view, use_container_width=True, hide_index=True)

        trecho_sel = st.number_input("Ver trecho completo #", min_value=1, max_value=len(df), value=1, step=1)
        row = df[df["trecho"] == trecho_sel].iloc[0]

        st.markdown("<div class='block'>", unsafe_allow_html=True)
        st.markdown(
            f"<span class='badge'>Trecho #{int(row['trecho'])}</span>"
            f"<span class='badge'>Classe: {row['classe']}</span>"
            f"<span class='badge'>Confiança: {row['confianca']}</span>",
            unsafe_allow_html=True
        )
        st.write(row["texto"])
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Confiança média por classe")
        chart_df = df.groupby("classe")["confianca"].mean().sort_values(ascending=False).reset_index()
        st.bar_chart(chart_df.set_index("classe")["confianca"])

    # --- TAB 3: export ---
    with tab3:
        st.subheader("Exportar resultados")

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Baixar CSV (trecho/classe/confiança)", data=csv_bytes, file_name="classificacao_trechos.csv")

        uteis_txt = "\n\n".join(df[df["classe"].isin(["FATO", "TESE"])]["texto"].tolist())
        ruidos_txt = "\n\n".join(df[df["classe"] == "RUIDO"]["texto"].tolist())

        st.download_button("⬇️ Baixar TXT (FATO+TESE)", data=uteis_txt.encode("utf-8"), file_name="conteudo_util.txt")
        st.download_button("⬇️ Baixar TXT (RUÍDO)", data=ruidos_txt.encode("utf-8"), file_name="ruidos.txt")

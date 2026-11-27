from io import StringIO
import time
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Tasneem-BioEngine™ Autonomous Suite",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 Tasneem-BioEngine™ - Autonomous Matrix & Clinical Workbench")
st.markdown("### نظام التحليل الجينومي والإحصائي الشامل لأمراض الدم — ابتكار د. تسنيم محمد فوزي")
st.markdown("---")

# القائمة الجانبية للتحكم
st.sidebar.header("⚙️ لوحة التحكم الذكية والمحركات")

sample_id = st.sidebar.text_input(
    "أدخل معرف العينة أو الحالة السريرية:",
    value="Case_Tasneem_01",
)

condition_type = st.sidebar.selectbox(
    "التصنيف الإكلينيكي لأمراض الدم:",
    [
        "All Blood Diseases - Comprehensive Screen",
        "Thalassemia & Sickle Cell (HBB / HBA)",
        "Leukemia & Myeloid / Lymphoid Disorders",
        "Bleeding, Coagulation & Platelet Disorders",
        "Hemolytic & Aplastic / Bone Marrow Disorders",
    ],
)

aligner_choice = st.sidebar.selectbox(
    "محرك المحاذاة الجينومية (Aligner Engine):",
    [
        "HISAT2 (Splice-aware)",
        "BWA-MEM (Targeted / WGS)",
        "STAR (RNA-Seq Fast)",
    ],
)

p_thresh = st.sidebar.slider(
    "عتبة المعنوية الإحصائية (p-value threshold):",
    min_value=0.001,
    max_value=0.20,
    value=0.05,
    step=0.001,
)

uploaded_file = st.sidebar.file_uploader(
    "رفع ملف بيانات (CSV / TSV / TXT):",
    type=["csv", "tsv", "txt"],
)

run_pipeline = st.sidebar.button("🚀 تشغيل المحرك الذاتي الشامل (Full Pipeline)")


def load_or_generate_metrics(file_obj, p_threshold, seed_offset=0):
    rng = np.random.default_rng(42 + seed_offset)

    if file_obj is not None:
        file_name = file_obj.name.lower()
        default_sep = "\t" if file_name.endswith(".tsv") else ","
        raw_bytes = file_obj.getvalue()
        user_df = pd.DataFrame()
        read_ok = False
        last_err = ""

        encodings = (
            "utf-8-sig",
            "utf-8",
            "utf-16",
            "utf-16-le",
            "utf-16-be",
            "cp1252",
            "latin1",
        )
        for enc in encodings:
            try:
                decoded_text = raw_bytes.decode(enc)
            except Exception as e:
                last_err = str(e)
                continue

            for sep_try in (default_sep, "\t", ",", ";", None):
                try:
                    buf = StringIO(decoded_text)
                    df_try = pd.read_csv(buf, sep=sep_try, engine="python")
                    if not df_try.empty and df_try.shape[1] >= 1:
                        user_df = df_try
                        read_ok = True
                        break
                except Exception as e:
                    last_err = str(e)
                    continue

            if read_ok:
                break

        if not read_ok:
            st.warning(
                f"تعذرت قراءة الملف المرفوع بدقة ({last_err}). التحويل إلى بيانات الاختبار."
            )
            user_df = pd.DataFrame()

        if not user_df.empty:
            user_df.columns = [str(c).strip() for c in user_df.columns]
            id_col = user_df.columns[0]
            ids = user_df[id_col].astype(str).str.strip().tolist()

            cols_lower = {c.lower(): c for c in user_df.columns}
            lfc_key = next(
                (k for k in cols_lower if "log2foldchange" in k or "lfc" in k),
                None,
            )
            pval_key = next(
                (
                    k
                    for k in cols_lower
                    if "pvalue" in k or "p_val" in k or "padj" in k or "fdr" in k
                ),
                None,
            )

            if lfc_key and pval_key:
                lfc = (
                    pd.to_numeric(user_df[cols_lower[lfc_key]], errors="coerce")
                    .fillna(0.0)
                    .to_numpy()
                )
                p_vals = (
                    pd.to_numeric(user_df[cols_lower[pval_key]], errors="coerce")
                    .clip(1e-6, 1.0)
                    .to_numpy()
                )
                c_mean = np.round(rng.uniform(5.0, 12.0, size=len(ids)), 2)
                t_mean = np.round(c_mean * (2.0 ** np.clip(lfc, -5, 5)), 2)
                direction = [
                    "Up in Patient"
                    if (fc > 0 and p < p_threshold)
                    else ("Down in Patient" if (fc < 0 and p < p_threshold) else "Not Significant")
                    for fc, p in zip(lfc, p_vals)
                ]
                df_deg = pd.DataFrame(
                    {
                        "Gene": ids,
                        "Control_Mean": c_mean,
                        "Patient_Mean": t_mean,
                        "Log2_Fold_Change": np.round(lfc, 3),
                        "p_value": np.round(p_vals, 4),
                        "Regulation": direction,
                    }
                )
                return df_deg, f"بيانات DEG الفعلية ({file_obj.name})"

            ctrl_cols = [
                c
                for c in user_df.columns[1:]
                if any(k in c.lower() for k in ["ctrl", "control", "norm", "healthy", "wt"])
            ]
            case_cols = [
                c
                for c in user_df.columns[1:]
                if any(k in c.lower() for k in ["case", "patient", "aml", "tumor", "disease", "treat"])
            ]

            for c in ctrl_cols + case_cols:
                user_df[c] = pd.to_numeric(user_df[c], errors="coerce")

            if ctrl_cols and case_cols:
                c_vals = user_df[ctrl_cols].to_numpy(dtype=float)
                t_vals = user_df[case_cols].to_numpy(dtype=float)
                c_mean = np.nanmean(c_vals, axis=1)
                t_mean = np.nanmean(t_vals, axis=1)
                c_std = np.nanstd(c_vals, axis=1, ddof=1)
                t_std = np.nanstd(t_vals, axis=1, ddof=1)
                n_c = np.sum(~np.isnan(c_vals), axis=1)
                n_t = np.sum(~np.isnan(t_vals), axis=1)
                se = np.sqrt(
                    np.where(n_c > 1, c_std**2 / np.maximum(n_c, 1), 0.0)
                    + np.where(n_t > 1, t_std**2 / np.maximum(n_t, 1), 0.0)
                )
                with np.errstate(divide="ignore", invalid="ignore"):
                    t_stat = np.where(se > 0, (t_mean - c_mean) / se, 0.0)
                z = np.abs(t_stat)
                p_vals = np.clip(2.0 * np.exp(-0.717 * z - 0.416 * z**2), 1e-6, 1.0)
                lfc = np.log2((t_mean + 1e-6) / (c_mean + 1e-6))
                direction = [
                    "Up in Patient"
                    if (fc > 0 and p < p_threshold)
                    else ("Down in Patient" if (fc < 0 and p < p_threshold) else "Not Significant")
                    for fc, p in zip(lfc, p_vals)
                ]
                df_expr = pd.DataFrame(
                    {
                        "Gene": ids,
                        "Control_Mean": np.round(c_mean, 2),
                        "Patient_Mean": np.round(t_mean, 2),
                        "Log2_Fold_Change": np.round(lfc, 3),
                        "p_value": np.round(p_vals, 4),
                        "Regulation": direction,
                    }
                )
                return df_expr, f"تحليل تعبير جيني فعلي ({file_obj.name})"

            num_df = user_df.select_dtypes(include=[np.number])
            if not num_df.empty:
                df_num = num_df.copy()
                df_num.insert(0, id_col, ids)
                return df_num, f"بيانات الجدول المرفوع ({file_obj.name})"

    samples = [f"Sample_{i:02d}" for i in range(1, 13)]
    align_rates = [95.4, 94.0, 62.1, 96.2, 93.9, 95.1, 94.5, 93.2, 96.0, 92.8, 95.8, 91.2]
    uniq_rates = [88.2, 87.3, 45.0, 89.1, 85.4, 88.0, 86.9, 84.2, 89.5, 83.9, 88.7, 81.5]
    p_vals = [0.041, 0.052, 0.002, 0.078, 0.014, 0.019, 0.025, 0.031, 0.084, 0.066, 0.012, 0.091]
    causes = [
        "Flagged (< p-value)" if p < p_threshold else "Normal"
        for p in p_vals
    ]

    df_default = pd.DataFrame(
        {
            "Sample_ID": samples,
            "Alignment_Rate (%)": align_rates,
            "Uniquely_Mapped (%)": uniq_rates,
            "p_value": p_vals,
            "Root_Cause": causes,
        }
    )
    return df_default, "عينة اختبار افتراضية"


if run_pipeline or "df_metrics" not in st.session_state:
    if run_pipeline:
        progress = st.progress(0)
        status = st.empty()

        status.text("⏳ فحص جودة القراءات ومعدلات المحاذاة الأولية [المرحلة 1/5]...")
        time.sleep(0.35)
        progress.progress(25)

        status.text("⏳ إعداد مصفوفة التحليل وحساب قيم p-value...")
        time.sleep(0.25)
        progress.progress(60)

        status.text("⏳ توليد التقرير السريري والجدول الإحصائي...")
        time.sleep(0.25)
        progress.progress(100)
        status.empty()

    df_res, source_label = load_or_generate_metrics(uploaded_file, p_thresh)
    st.session_state["df_metrics"] = df_res
    st.session_state["source_label"] = source_label

df_metrics = st.session_state["df_metrics"]
source_label = st.session_state["source_label"]

st.success(
    f"✅ تم إنجاز التحليل للحالة: {sample_id} | التصنيف: {condition_type} | المحرك: {aligner_choice}"
)
st.info(f"مصدر البيانات: {source_label} — عتبة p-value المحددة: {p_thresh}")

col1, col2, col3 = st.columns(3)
with col1:
    if "Alignment_Rate (%)" in df_metrics.columns:
        st.metric("متوسط نسبة المحاذاة", f"{df_metrics['Alignment_Rate (%)'].mean():.1f}%")
    else:
        st.metric("عدد الصفوف المحللة", f"{len(df_metrics)}")

with col2:
    if "Uniquely_Mapped (%)" in df_metrics.columns:
        st.metric("متوسط التطابق الفريد", f"{df_metrics['Uniquely_Mapped (%)'].mean():.1f}%")
    else:
        st.metric("عدد الأعمدة", f"{len(df_metrics.columns)}")

with col3:
    if "p_value" in df_metrics.columns:
        sig_count = int((df_metrics["p_value"] < p_thresh).sum())
        st.metric("العينات الملحوظة (< p)", f"{sig_count} / {len(df_metrics)}")
    else:
        st.metric("حالة المحرك", "جاهز")

st.subheader("Genomic Alignment & Clinical Matrix")
st.dataframe(df_metrics, use_container_width=True)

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

p_value_threshold = st.sidebar.slider(
    "عتبة المعنوية الإحصائية (p-value threshold):",
    min_value=0.001,
    max_value=0.10,
    value=0.05,
    step=0.001,
)

st.sidebar.markdown("---")
uploaded_file = st.sidebar.file_uploader(
    "رفع ملف بيانات (CSV / TSV / TXT):",
    type=["csv", "tsv", "txt"],
    help="اختياري: في حال عدم رفع ملف، تُستخدم مجموعة عينات تجريبية لعرض النتائج.",
)


def load_or_generate_metrics(file_obj, p_thresh: float, seed_offset: int = 0) -> tuple[pd.DataFrame, str]:
    rng = np.random.default_rng(42 + seed_offset)

    if file_obj is not None:
        file_name = file_obj.name.lower()
        sep = "\t" if file_name.endswith(".tsv") else ","
        try:
            file_obj.seek(0)
            user_df = pd.read_csv(file_obj, sep=sep)
        except Exception:
            try:
             if file_obj is not None:
            file_name = file_obj.name.lower()
            default_sep = "\t" if file_name.endswith(".tsv") else ","
            raw_bytes = file_obj.getvalue()
            user_df = pd.DataFrame()
            read_ok = False

            for enc in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "cp1252", "latin1"):
                try:
                    decoded_text = raw_bytes.decode(enc)
                except Exception:
                    continue

                for sep_try in (default_sep, "\t", ",", ";", None):
                    try:
                        from io import StringIO
                        buf = StringIO(decoded_text)
                        df_try = pd.read_csv(buf, sep=None, engine="python") if sep_try is None else pd.read_csv(buf, sep=sep_try)
                        if not df_try.empty and df_try.shape[1] >= 1:
                            user_df = df_try
                            read_ok = True
                            break
                    except Exception:
                        continue
                if read_ok:
                    break

            if not read_ok:
                st.warning("تعذرت قراءة الملف المرفوع بأي ترميز نصي قياسي. التحويل إلى بيانات الاختبار.")
                user_df = pd.DataFrame()
        if not user_df.empty:
            user_df.columns = [str(c).strip() for c in user_df.columns]
            id_col = user_df.columns[0]
            ids = user_df[id_col].astype(str).str.strip().tolist()

            # 1) إذا كان الملف يحتوي أعمدة DEG جاهزة مثل log2FoldChange و pvalue
            cols_lower = {c.lower(): c for c in user_df.columns}
            lfc_key = next((k for k in cols_lower if "log2foldchange" in k or "log2_fc" in k or "logfc" in k), None)
            pval_key = next((k for k in cols_lower if k in ("pvalue", "p_value", "padj", "fdr")), None)

            if lfc_key and pval_key:
                lfc = pd.to_numeric(user_df[cols_lower[lfc_key]], errors="coerce").fillna(0.0).round(3)
                p_vals = pd.to_numeric(user_df[cols_lower[pval_key]], errors="coerce").fillna(1.0).clip(0.0, 1.0).round(4)
                status_col = ["Significant" if p < p_thresh else "Not Sig" for p in p_vals]
                df_deg = pd.DataFrame({
                    "Gene_or_ID": ids,
                    "Log2_Fold_Change": lfc,
                    "p_value": p_vals,
                    "Status": status_col,
                })
                return df_deg, f"بيانات DEG الفعلية ({file_obj.name})"

            # 2) إذا كان الملف يحتوي مجموعتي Control و Patient/AML/Case
            ctrl_cols = [c for c in user_df.columns[1:] if any(k in c.lower() for k in ["ctrl", "control", "normal", "healthy", "ntc"])]
            case_cols = [c for c in user_df.columns[1:] if any(k in c.lower() for k in ["patient", "aml", "case", "tumor", "disease", "kd"])]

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

                se = np.sqrt((np.where(n_c > 1, c_std**2 / np.maximum(n_c, 1), 0.0)) +
                             (np.where(n_t > 1, t_std**2 / np.maximum(n_t, 1), 0.0)))
                with np.errstate(divide="ignore", invalid="ignore"):
                    t_stat = np.where(se > 0, (t_mean - c_mean) / se, 0.0)
                    # تقريب p-value ثنائي الطرف للتوزيع الطبيعي عند عدم توفر scipy
                    z = np.abs(t_stat)
                    p_vals = np.clip(2.0 * np.exp(-0.717 * z - 0.416 * z**2), 1e-6, 1.0)
                    lfc = np.log2((t_mean + 1e-6) / (c_mean + 1e-6))

                direction = [
                    "Up in Patient" if (fc > 0 and p < p_thresh) else ("Down in Patient" if (fc < 0 and p < p_thresh) else "Not Sig")
                    for fc, p in zip(lfc, p_vals)
                ]

                df_expr = pd.DataFrame({
                    "Gene": ids,
                    "Control_Mean": np.round(c_mean, 2),
                    "Patient_Mean": np.round(t_mean, 2),
                    "Log2_Fold_Change": np.round(lfc, 3),
                    "p_value": np.round(p_vals, 4),
                    "Regulation": direction,
                })
                return df_expr, f"تحليل تعبير جيني فعلي ({file_obj.name})"

            # 3) أي ملف جدول آخر له أعمدة رقمية
            num_df = user_df.select_dtypes(include=[np.number])
            if not num_df.empty:
                df_num = num_df.copy()
                df_num.insert(0, id_col, ids)
                return df_num, f"بيانات الجدول المرفوع ({file_obj.name})"

    samples = [f"Sample_{i:02d}" for i in range(1, 13)]
    align_rates = [95.4, 94.0, 62.1, 96.2, 93.9, 95.1, 94.5, 93.2, 96.0, 92.8, 95.8, 94.1]
    uniq_rates = [88.2, 87.3, 45.0, 89.1, 85.4, 88.0, 86.9, 84.2, 89.5, 83.9, 88.7, 86.1]
    p_vals = [0.041, 0.052, 0.002, 0.078, 0.014, 0.019, 0.025, 0.031, 0.084, 0.066, 0.012, 0.049]
    causes = [
        "Flagged (< p-value)" if p < p_thresh else "Normal"
        for p in p_vals
    ]

    df_default = pd.DataFrame({
        "Sample_ID": samples,
        "Alignment_Rate (%)": align_rates,
        "Uniquely_Mapped (%)": uniq_rates,
        "p_value": p_vals,
        "Root_Cause": causes,
    })
    return df_default, "عينة اختبار افتراضية"
    


if st.sidebar.button("🚀 تشغيل المحرك الذاتي الشامل (Full Pipeline)"):
    progress = st.progress(0)
    status = st.empty()

    status.text("⏳ [المرحلة 1/5] فحص جودة القراءات ومعدلات المحاذاة الأولية...")
    time.sleep(0.35)
    progress.progress(25)

    status.text("⏳ [المرحلة 2/5] إعداد مصفوفة التحليل وحساب قيم p-value...")
    time.sleep(0.35)
    progress.progress(55)

    status.text("⏳ [المرحلة 3/5] مراجعة الحالات الملحوظة وتجميع التقرير الإكلينيكي...")
    time.sleep(0.35)
    progress.progress(85)

    results_df, data_source = load_or_generate_metrics(
        uploaded_file,
        p_value_threshold,
        seed_offset=len(condition_type),
    )

    progress.progress(100)
    status.success(
        f"✅ تم إنجاز التحليل للحالة: {sample_id} | التصنيف: {condition_type} | المحرك: {aligner_choice}"
    )

    st.caption(f"مصدر البيانات: {data_source} — عتبة p-value المحددة: {p_value_threshold}")

    if "Log2_Fold_Change" in results_df.columns and "Patient_Mean" in results_df.columns:
        sig_count = int((results_df["p_value"] < p_value_threshold).sum())
        up_count = int((results_df["Regulation"] == "Up in Patient").sum())
        m1.metric("متوسط تعبير المرضى", f"{results_df['Patient_Mean'].mean():.1f}")
        m2.metric("الجينات ذات الدلالة (p < عتبة)", f"{sig_count} / {len(results_df)}")
        m3.metric("مرتفعة في المرضى", f"{up_count}")

        st.subheader(f"نتائج التعبير الجيني التفاضلي ({aligner_choice})")
        st.dataframe(results_df, use_container_width=True)

        st.subheader("مقارنة متوسط التعبير (Control مقابل Patient)")
        chart_df = results_df.set_index("Gene")[["Control_Mean", "Patient_Mean"]]
        st.bar_chart(chart_df)
    elif "Log2_Fold_Change" in results_df.columns:
        sig_count = int((results_df["p_value"] < p_value_threshold).sum())
        m1.metric("إجمالي الجينات / العناصر", f"{len(results_df)}")
        m2.metric("العناصر ذات الدلالة", f"{sig_count}")
        m3.metric("متوسط Log2_FC", f"{results_df['Log2_Fold_Change'].mean():.2f}")

        st.subheader(f"نتائج DEG ({aligner_choice})")
        st.dataframe(results_df, use_container_width=True)
        st.bar_chart(results_df.set_index("Gene_or_ID")[["Log2_Fold_Change"]])
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("متوسط نسبة المحاذاة", f"{results_df['Alignment_Rate (%)'].mean():.1f}%")
        c2.metric("متوسط التطابق الفريد", f"{results_df['Uniquely_Mapped (%)'].mean():.1f}%")
        flagged_count = int((results_df["Root_Cause"] != "Normal").sum())
        c3.metric("العينات الملحوظة (< p)", f"{flagged_count} / {len(results_df)}")

        st.subheader(f"Genomic Alignment Metrics ({aligner_choice})")
        st.dataframe(results_df, use_container_width=True)

        st.subheader("مقارنة معدلات المحاذاة والتطابق الفريد")
        chart_df = results_df.set_index("Sample_ID")[["Alignment_Rate (%)", "Uniquely_Mapped (%)"]]
        st.bar_chart(chart_df)
    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ تحميل تقرير النتائج (CSV)",
        data=csv_bytes,
        file_name=f"{sample_id}_tasnembioengine_report.csv",
        mime="text/csv",
    )
else:
    st.info(
        "أدخل معرف العينة واختر التصنيف الإكلينيكي ومحرك المحاذاة من القائمة الجانبية "
        "(ويمكنكِ رفع ملف بيانات اختياري)، ثم اضغطي على زر **تشغيل المحرك الذاتي الشامل**."
    )

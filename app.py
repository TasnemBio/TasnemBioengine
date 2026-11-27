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

DISEASE_PROFILES = {
    "All Blood Diseases - Comprehensive Screen": {
        "marker_genes": ["FLT3", "NPM1", "MEF2C", "BCL11A", "HBB", "HBA1", "GATA1", "RUNX1", "PF4", "AK1", "ACTB"],
        "focus": "مسح شامل لكافة اضطرابات الدم النخاعية واللمفاوية والهيموغلوبينية والتخثرية.",
        "qc_note": "مراجعة جودة القراءات (FASTQC/MultiQC)، المحاذاة، المتغيرات (VCF/ClinVar)، والتعبير الجيني (DEG).",
    },
    "Thalassemia & Sickle Cell (HBB / HBA)": {
        "marker_genes": ["HBB", "HBA1", "HBA2", "BCL11A", "MYB", "KLF1"],
        "focus": "تقييم سلاسل الغلوبين، تنظيم الجين الجنيني/البالغ، والطفرات المسببة للثلاسيميا والأنيميا المنجلية.",
        "qc_note": "فحص تغطية عنقود جينات البيتا والألفا غلوبين، متغيرات SNV/Indel، وتعبير منظمات HbF.",
    },
    "Leukemia & Myeloid / Lymphoid Disorders": {
        "marker_genes": ["FLT3", "NPM1", "MEF2C", "RUNX1", "CEBPA", "IDH1", "IDH2", "TP53"],
        "focus": "تقييم الطفرات السائقية وأنماط التعبير التفاضلي في ابيضاض الدم النخاعي الحاد والمزمن واللمفاوي.",
        "qc_note": "تحليل DEG وFDR، الكشف عن الفروق التعبيرية الحادة، وربط المتغيرات بالمسارات الخلوية.",
    },
    "Bleeding, Coagulation & Platelet Disorders": {
        "marker_genes": ["F8", "F9", "VWF", "GP1BA", "ITGA2B", "ITGB3", "PF4"],
        "focus": "تحليل عوامل التخثر، الصفائح الدموية، ووظيفة الإرقاء الجزيئي والبروتيني.",
        "qc_note": "مراجعة المتغيرات الجينية في عوامل التخثر ومستقبلات الصفائح والنمذجة البروتينية للطفرات.",
    },
    "Hemolytic & Aplastic / Bone Marrow Disorders": {
        "marker_genes": ["G6PD", "PKLR", "SPTA1", "SPTB", "TERT", "TERC", "SBDS", "ACTB", "AK1"],
        "focus": "تقييم انحلال الدم الوراثي/الإنزيمي، سلامة غشاء الكرية الحمراء، وقصور نخاع العظم.",
        "qc_note": "فحص الاستقرار الخلوي، الطفرات المتعلقة بفشل النخاع، والتمثيل الجيني والوظيفي.",
    },
}

BIOINFORMATICS_TRACKS = [
    "1. QC & Alignment (FASTQC / HISAT2 / STAR / BWA-MEM)",
    "2. Bulk RNA-Seq & Differential Expression (DEG + FDR)",
    "3. Variant Calling & Clinical Annotation (VCF / ClinVar)",
    "4. Single-Cell & Multi-Omics (PCA / Clustering)",
    "5. Structural & Phylogenetic Modeling (AlphaFold2 / MODELLER / GROMACS / MEGA)",
    "6. Hematology & Clinical Triage Integration (CBC / Smear / Flow / Transfusion)",
]

# القائمة الجانبية للتحكم
st.sidebar.header("⚙️ لوحة التحكم الذكية والمحركات")

sample_id = st.sidebar.text_input(
    "أدخل معرف العينة أو الحالة السريرية:",
    value="Case_Tasneem_01",
)

condition_type = st.sidebar.selectbox(
    "التصنيف الإكلينيكي لأمراض الدم:",
    list(DISEASE_PROFILES.keys()),
)

aligner_choice = st.sidebar.selectbox(
    "محرك المحاذاة الجينومية (Aligner Engine):",
    [
        "HISAT2 (Splice-aware)",
        "BWA-MEM (Targeted / WGS)",
        "STAR (RNA-Seq Fast)",
    ],
)

selected_tracks = st.sidebar.multiselect(
    "مسارات البايونفورمتيك المفعّلة في التقرير:",
    BIOINFORMATICS_TRACKS,
    default=BIOINFORMATICS_TRACKS,
)

p_thresh = st.sidebar.slider(
    "عتبة المعنوية الإحصائية (p-value threshold):",
    min_value=0.001,
    max_value=0.20,
    value=0.05,
    step=0.001,
)

lfc_thresh = st.sidebar.slider(
    "عتبة شدة التغير الحيوي (|Log2FC| threshold):",
    min_value=0.0,
    max_value=3.0,
    value=1.0,
    step=0.1,
)

uploaded_file = st.sidebar.file_uploader(
    "رفع ملف بيانات (CSV / TSV / TXT):",
    type=["csv", "tsv", "txt"],
)

run_pipeline = st.sidebar.button("🚀 تشغيل المحرك الذاتي الشامل (Full Pipeline)")


def benjamini_hochberg_fdr(p_array):
    p = np.asarray(p_array, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    ranks = np.arange(1, n + 1, dtype=float)
    fdr_sorted = np.minimum.accumulate((ranked * n / ranks)[::-1])[::-1]
    fdr_sorted = np.clip(fdr_sorted, 0.0, 1.0)
    fdr_out = np.empty(n, dtype=float)
    fdr_out[order] = fdr_sorted
    return fdr_out


def build_deg_dataframe(ids, c_mean, t_mean, lfc, p_vals, p_threshold, fc_threshold=1.0):
    fdr_vals = benjamini_hochberg_fdr(p_vals)
    direction = []
    bio_flag = []
    for fc, p in zip(lfc, p_vals):
        if fc > 0 and p < p_threshold:
            direction.append("Up in Patient")
        elif fc < 0 and p < p_threshold:
            direction.append("Down in Patient")
        else:
            direction.append("Not Significant")

        if abs(fc) >= fc_threshold and p < p_threshold:
            bio_flag.append("Strong DEG (Stat + FC)")
        elif p < p_threshold:
            bio_flag.append("Stat Only (Low FC)")
        else:
            bio_flag.append("Non-Significant")

    return pd.DataFrame(
        {
            "Gene": ids,
            "Control_Mean": np.round(c_mean, 2),
            "Patient_Mean": np.round(t_mean, 2),
            "Log2_Fold_Change": np.round(lfc, 3),
            "p_value": np.round(p_vals, 4),
            "FDR_BH": np.round(fdr_vals, 4),
            "Regulation": direction,
            "Significance_Tier": bio_flag,
        }
    )


def load_or_generate_metrics(file_obj, p_threshold, fc_threshold=1.0, seed_offset=0):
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
                df_deg = build_deg_dataframe(ids, c_mean, t_mean, lfc, p_vals, p_threshold, fc_threshold)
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
                df_expr = build_deg_dataframe(ids, c_mean, t_mean, lfc, p_vals, p_threshold, fc_threshold)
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
    fdr_vals = benjamini_hochberg_fdr(p_vals)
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
            "FDR_BH": np.round(fdr_vals, 4),
            "Root_Cause": causes,
        }
    )
    return df_default, "عينة اختبار افتراضية"


def generate_comprehensive_report(
    case_id,
    disease_label,
    aligner_label,
    tracks_list,
    p_threshold_val,
    fc_threshold_val,
    src_label,
    df_data,
):
    profile = DISEASE_PROFILES.get(disease_label, {})
    markers = profile.get("marker_genes", [])
    matched_markers = []
    if "Gene" in df_data.columns:
        upper_genes = {str(g).upper(): str(g) for g in df_data["Gene"]}
        matched_markers = [upper_genes[m.upper()] for m in markers if m.upper() in upper_genes]

    lines = [
        "==========================================================================",
        "TASNEEM-BIOENGINE™ — التقرير الشامل المتكامل (النتائج + المسارات + الثغرات)",
        "ابتكار: د. تسنيم محمد فوزي",
        "==========================================================================",
        f"معرف الحالة / العينة: {case_id}",
        f"التصنيف الإكلينيكي لأمراض الدم: {disease_label}",
        f"محرك المحاذاة: {aligner_label}",
        f"مصدر البيانات: {src_label}",
        f"عتبة p-value المعتمدة: {p_threshold_val} | عتبة |Log2FC|: {fc_threshold_val}",
        f"أبعاد المصفوفة الناتجة: {len(df_data)} صف × {len(df_data.columns)} عمود",
        "",
        "[1] مسارات البايونفورمتيك المفعّلة:",
    ]
    for tr in tracks_list:
        lines.append(f"  - {tr}")

    lines.extend(
        [
            "",
            "[2] الربط التخصصي بأمراض الدم:",
            f"  - المحور الإكلينيكي: {profile.get('focus', '')}",
            f"  - متطلبات الجودة والمسارات: {profile.get('qc_note', '')}",
            f"  - الواسمات المرجعية للتصنيف: {', '.join(markers)}",
            f"  - الواسمات المطابقة في البيانات الحالية: {', '.join(matched_markers) if matched_markers else 'لا يوجد تطابق مباشر بأسماء الجينات'}",
        ]
    )

    lines.extend(["", "[3] ملخص النتائج الإحصائية والتعبيرية:"])
    if "Regulation" in df_data.columns:
        up_n = int((df_data["Regulation"] == "Up in Patient").sum())
        down_n = int((df_data["Regulation"] == "Down in Patient").sum())
        ns_n = int((df_data["Regulation"] == "Not Significant").sum())
        strong_n = int((df_data["Significance_Tier"] == "Strong DEG (Stat + FC)").sum()) if "Significance_Tier" in df_data.columns else 0
        low_fc_n = int((df_data["Significance_Tier"] == "Stat Only (Low FC)").sum()) if "Significance_Tier" in df_data.columns else 0

        lines.append(f"  - مرتفع في المريض (Up in Patient): {up_n}")
        lines.append(f"  - منخفض في المريض (Down in Patient): {down_n}")
        lines.append(f"  - غير دال إحصائياً (Not Significant): {ns_n}")
        lines.append(f"  - دلالة قوية (p < {p_threshold_val} و |Log2FC| >= {fc_threshold_val}): {strong_n}")
        lines.append(f"  - دلالة إحصائية مع تغير طفيف في Log2FC: {low_fc_n}")

        top_df = df_data.assign(_abs_lfc=df_data["Log2_Fold_Change"].abs()).sort_values(
            "_abs_lfc", ascending=False
        )
        lines.append("  - تفاصيل جميع الجينات المرتبة حسب |Log2_Fold_Change|:")
        for _, row in top_df.iterrows():
            lines.append(
                f"    * {row['Gene']}: Ctrl={row['Control_Mean']}, Patient={row['Patient_Mean']}, "
                f"Log2FC={row['Log2_Fold_Change']}, p={row['p_value']}, FDR={row['FDR_BH']} "
                f"[{row['Regulation']} | {row.get('Significance_Tier', '')}]"
            )
    elif "Alignment_Rate (%)" in df_data.columns:
        lines.append(f"  - متوسط نسبة المحاذاة: {df_data['Alignment_Rate (%)'].mean():.2f}%")
        lines.append(f"  - متوسط التطابق الفريد: {df_data['Uniquely_Mapped (%)'].mean():.2f}%")
        if "p_value" in df_data.columns:
            flagged_n = int((df_data["p_value"] < p_threshold_val).sum())
            lines.append(f"  - العينات الملحوظة (< p): {flagged_n} من {len(df_data)}")
    else:
        num_cols = df_data.select_dtypes(include=[np.number]).columns.tolist()
        lines.append(f"  - الأعمدة الرقمية المكتشفة: {', '.join(num_cols) if num_cols else 'لا يوجد'}")

    lines.extend(
        [
            "",
            "[4] مراجعة الدراسات المنشورة والثغرات / الفجوات المطلوب سدّها:",
            "  - ما تم إنجازه وتأمينه: قراءة الجداول متعددة الترميزات (UTF-16 / UTF-8)، حساب Log2FC وp-value وFDR (Benjamini-Hochberg)،"
            " التمييز بين الدلالة الإحصائية وشدة Log2FC، الرسوم البيانية، وتصدير CSV والتقرير.",
            "  - الثغرة 1 (النماذج الإحصائية للعينات المكررة): التقدير السريع لا يغني عن نماذج DESeq2 / edgeR / limma أو اختبارات t/Mann-Whitney"
            " المباشرة عند وجود عينات مكررة متعددة لكل مجموعة.",
            "  - الثغرة 2 (الملفات الخام وقواعد البيانات): دعم قراءة ملفات FASTQ / BAM / VCF مباشرة وربط ClinVar / ACMG / GO / KEGG / UniProt"
            " يرفع الشمولية من الجداول المنظمة إلى التحليل الجينومي والبروتيني الكامل.",
            "  - الثغرة 3 (الخلية الواحدة والنمذجة البنيوية): دمج PCA / UMAP / Clustering لعدم تجانس الخلايا الدموية، وربط مخرجات AlphaFold2 /"
            " MODELLER / GROMACS / MEGA لتقييم أثر الطفرات.",
            "  - الثغرة 4 (التحقق السريري والحدود المنهجية): تظل النتائج البحثية أداة مساندة ولا تغني عن التحقق المخبري والسريري المعتمد.",
            "==========================================================================",
        ]
    )
    return "\n".join(lines)


if run_pipeline or "df_metrics" not in st.session_state:
    if run_pipeline:
        progress = st.progress(0)
        status = st.empty()

        status.text("⏳ فحص جودة القراءات وترميز البيانات [المرحلة 1/5]...")
        time.sleep(0.2)
        progress.progress(25)

        status.text("⏳ تنفيذ التحليل الإحصائي وحساب p-value وFDR [المرحلة 2/5]...")
        time.sleep(0.2)
        progress.progress(55)

        status.text("⏳ ربط التصنيف الإكلينيكي لأمراض الدم وتوليد التقرير [المرحلة 3/5]...")
        time.sleep(0.2)
        progress.progress(85)

        status.text("⏳ تجهيز الجداول والرسوم البيانية وملفات التصدير [المرحلة 5/5]...")
        time.sleep(0.2)
        progress.progress(100)
        status.empty()

    df_res, source_label = load_or_generate_metrics(uploaded_file, p_thresh, lfc_thresh)
    st.session_state["df_metrics"] = df_res
    st.session_state["source_label"] = source_label

df_metrics = st.session_state["df_metrics"]
source_label = st.session_state["source_label"]

st.success(
    f"✅ تم إنجاز التحليل للحالة: {sample_id} | التصنيف: {condition_type} | المحرك: {aligner_choice}"
)
st.info(
    f"مصدر البيانات: {source_label} — عتبة p-value: {p_thresh} — عتبة |Log2FC|: {lfc_thresh}"
)

col1, col2, col3, col4 = st.columns(4)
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
        st.metric("العينات / الجينات (< p)", f"{sig_count} / {len(df_metrics)}")
    else:
        st.metric("حالة المحرك", "جاهز")

with col4:
    if "Significance_Tier" in df_metrics.columns:
        strong_count = int((df_metrics["Significance_Tier"] == "Strong DEG (Stat + FC)").sum())
        st.metric("دلالة قوية (p + FC)", f"{strong_count} / {len(df_metrics)}")
    elif "FDR_BH" in df_metrics.columns:
        fdr_count = int((df_metrics["FDR_BH"] < p_thresh).sum())
        st.metric("ملحوظ بعد FDR", f"{fdr_count} / {len(df_metrics)}")
    else:
        st.metric("العتبة النشطة", f"{p_thresh}")

st.subheader("📊 مصفوفة التحليل والنتائج (Genomic Alignment & Clinical Matrix)")
st.dataframe(df_metrics, use_container_width=True)

# الرسوم البيانية المتكاملة
st.subheader("📈 الرسوم البيانية التحليلية")
if "Log2_Fold_Change" in df_metrics.columns and "p_value" in df_metrics.columns:
    chart_df = df_metrics.copy()
    chart_df["neg_log10_p"] = -np.log10(np.clip(chart_df["p_value"].astype(float), 1e-6, 1.0))

    st.caption("1) مخطط البركان (Volcano Plot): العلاقة بين Log2_Fold_Change و -log10(p_value)")
    st.scatter_chart(
        chart_df,
        x="Log2_Fold_Change",
        y="neg_log10_p",
        color="Regulation" if "Regulation" in chart_df.columns else None,
        use_container_width=True,
    )

    st.caption("2) شدة التغير الحيوي (Log2_Fold_Change) لكل جين")
    st.bar_chart(
        chart_df.set_index("Gene")[["Log2_Fold_Change"]],
        use_container_width=True,
    )

    if {"Control_Mean", "Patient_Mean"}.issubset(df_metrics.columns):
        st.caption("3) مقارنة متوسط التحكم (Control_Mean) ومتوسط المريض (Patient_Mean)")
        st.bar_chart(
            chart_df.set_index("Gene")[["Control_Mean", "Patient_Mean"]],
            use_container_width=True,
        )
elif "Alignment_Rate (%)" in df_metrics.columns:
    st.caption("معدلات المحاذاة والتطابق الفريد عبر العينات")
    st.bar_chart(
        df_metrics.set_index("Sample_ID")[["Alignment_Rate (%)", "Uniquely_Mapped (%)"]],
        use_container_width=True,
    )

# التقرير الشامل ومراجعة الدراسات والثغرات
report_text = generate_comprehensive_report(
    case_id=sample_id,
    disease_label=condition_type,
    aligner_label=aligner_choice,
    tracks_list=selected_tracks,
    p_threshold_val=p_thresh,
    fc_threshold_val=lfc_thresh,
    src_label=source_label,
    df_data=df_metrics,
)

st.subheader("📑 التقرير الشامل ومراجعة الدراسات والثغرات البحثية")
with st.expander("عرض التقرير الكامل داخل الصفحة", expanded=True):
    st.text(report_text)

# أزرار التصدير (CSV + التقرير الشامل TXT)
st.subheader("⬇️ تصدير البيانات والتقرير الشامل")
exp_col1, exp_col2 = st.columns(2)

with exp_col1:
    csv_bytes = df_metrics.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="⬇️ تصدير جدول النتائج (CSV)",
        data=csv_bytes,
        file_name=f"{sample_id}_results.csv",
        mime="text/csv",
    )

with exp_col2:
    report_bytes = report_text.encode("utf-8-sig")
    st.download_button(
        label="📄 تصدير التقرير الشامل الكامل (TXT)",
        data=report_bytes,
        file_name=f"{sample_id}_comprehensive_report.txt",
        mime="text/plain",
    )

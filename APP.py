# -*- coding: utf-8 -*-
"""
6种重金属含量预测系统 - Streamlit 部署版
基于 37 个环境特征变量，使用 ML 模型预测 Pb、Cr、Cu、Ni、Zn、Cd 含量
"""
import joblib
import pandas as pd
import streamlit as st
import numpy as np
from pathlib import Path
from io import BytesIO

# ============ 配置 ============
APP_DIR = Path(__file__).parent

MODEL_FILES = {
    "Pb": APP_DIR / "pb_xgb_model.pkl",
    "Cr": APP_DIR / "cr_rf_model.pkl",
    "Cu": APP_DIR / "cu_rf_model.pkl",
    "Ni": APP_DIR / "ni_rf_model.pkl",
    "Zn": APP_DIR / "zn_rf_model.pkl",
    "Cd": APP_DIR / "cd_xgb_model.pkl",
}

FEATURES = [
    "PP","PD","UP","GDP","GPC","TOVOTPI","TOVOTSI","TOVOTTI",
    "OVPI","FOV","OVAH","FIOV","AT","TP","NOCO","SHEEP",
    "PO","FA","NFA","PA","AP","ACFA","PU","IOVADS","IWD",
    "ISDE","INOE","ISPE","RC","PVO","RAT","HPT","WAT",
    "VOFT","RAI","HIG","WTR"
]

METALS = ["Pb","Cr","Cu","Ni","Zn","Cd"]
METAL_NAMES = {"Pb":"铅","Cr":"铬","Cu":"铜","Ni":"镍","Zn":"锌","Cd":"镉"}
METAL_COLORS = {"Pb":"#374151","Cr":"#059669","Cu":"#d97706","Ni":"#2563eb","Zn":"#7c3aed","Cd":"#dc2626"}
STANDARDS = {"Pb":90,"Cr":150,"Cu":50,"Ni":60,"Zn":200,"Cd":0.3}

# 特征输入范围（基于 sample_data.csv 统计）
FEATURE_RANGES = {f: {"min":0.0,"max":120.0,"step":0.1,"default":0.0} for f in FEATURES}

st.set_page_config(
    page_title="6种重金属含量预测系统",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============ 自定义 CSS ============
st.markdown("""
<style>
    .main .block-container { max-width: 1400px; padding-top: 1.5rem; }
    .metal-card {
        border-radius: 8px; padding: 1rem 0.8rem; text-align: center; color: #fff;
        box-shadow: 0 1px 4px rgba(0,0,0,0.1);
    }
    .metal-card .sym { font-size: 0.75rem; opacity: 0.85; margin-bottom: 2px; }
    .metal-card .val { font-size: 1.6rem; font-weight: 700; }
    .metal-card .unit { font-size: 0.7rem; opacity: 0.75; }
    .metal-card .std { font-size: 0.7rem; opacity: 0.8; margin-top: 4px; padding-top: 4px; border-top: 1px solid rgba(255,255,255,0.25); }
    .metal-card .exceed { display: inline-block; font-size: 0.7rem; font-weight: 700; padding: 2px 8px; border-radius: 4px; margin-top: 4px; }
    .exceed-yes { background: #fef2f2; color: #dc2626; }
    .exceed-no  { background: #ecfdf5; color: #059669; }
    .stDataFrame { font-size: 0.8rem; }
    div[data-testid="stMetric"] { border: 1px solid #e2e4e9; border-radius: 6px; padding: 0.8rem 1rem; }
</style>
""", unsafe_allow_html=True)

# ============ 模型加载 ============
@st.cache_resource(show_spinner=True)
def load_models():
    models = {}
    status_ok = 0
    for m, path in MODEL_FILES.items():
        if path.exists():
            try:
                models[m] = joblib.load(path)
                status_ok += 1
            except Exception:
                models[m] = None
        else:
            models[m] = None
    return models, status_ok

models, loaded_count = load_models()

# ============ 侧边栏 ============
with st.sidebar:
    st.markdown("### 🧪 模型状态")
    for m in METALS:
        ok = models.get(m) is not None
        icon = "✅" if ok else "❌"
        st.caption(f"{icon} {m} ({METAL_NAMES[m]})  {'已加载' if ok else '未加载'}")

    st.markdown("---")
    st.markdown("### 📋 37个特征变量")
    for i, f in enumerate(FEATURES, 1):
        st.caption(f"{i:02d}. {f}")

    st.markdown("---")
    st.markdown("### ℹ️ 使用说明")
    st.markdown("""
    1. **单样本预测**：手动输入37个特征值
    2. **批量预测**：上传CSV/Excel文件
    """)

    st.markdown("---")
    st.caption(f"模型加载: {loaded_count}/6 | 特征数: 37 | 目标: 6种重金属")

if loaded_count == 0:
    st.error("❌ 未找到任何模型文件，请确认 .pkl 文件已存在")
    st.stop()

# ============ 标题 ============
st.title("🧪 6种重金属含量预测系统")
st.caption("基于 37 个环境特征变量，同时预测 Pb、Cr、Cu、Ni、Zn、Cd 六种重金属的含量")

col1, col2, col3 = st.columns(3)
col1.metric("已加载模型", f"{loaded_count}/6")
col2.metric("输入特征数", 37)
col3.metric("目标重金属数", 6)

with st.expander("📊 模型详情"):
    info = pd.DataFrame({
        "重金属": [f"{m} ({METAL_NAMES[m]})" for m in METALS],
        "模型类型": ["XGBoost" if m in ("Pb","Cd") else "Random Forest" for m in METALS],
        "模型文件": [f"{m.lower()}_{'xgb' if m in ('Pb','Cd') else 'rf'}_model.pkl" for m in METALS],
        "状态": ["✅ 已加载" if models.get(m) else "❌ 未加载" for m in METALS]
    })
    st.dataframe(info, use_container_width=True, hide_index=True)

# ============ 预测函数 ============
def predict_metals(feature_df):
    df = feature_df[FEATURES].copy()
    preds = {}
    for m in METALS:
        model = models.get(m)
        if model is not None:
            preds[m] = model.predict(df)
        else:
            preds[m] = [np.nan] * len(df)
    return pd.DataFrame(preds)

# ============ 渲染结果卡片 ============
def render_metal_cards(pred_dict):
    html = '<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:0.6rem;">'
    colors = {"Pb":"#374151","Cr":"#059669","Cu":"#d97706","Ni":"#2563eb","Zn":"#7c3aed","Cd":"#dc2626"}
    for m in METALS:
        val = pred_dict[m]
        std = STANDARDS[m]
        exceeded = val > std
        html += f"""
        <div class="metal-card" style="background:{colors[m]};">
            <div class="sym">{METAL_NAMES[m]} ({m})</div>
            <div class="val">{val:.3f}</div>
            <div class="unit">mg/kg</div>
            <div class="std">标准: <strong>{std}</strong> mg/kg</div>
            <div class="exceed {'exceed-yes' if exceeded else 'exceed-no'}">{'⚠ 超标' if exceeded else '✓ 达标'}</div>
        </div>"""
    html += "</div>"
    return html

# ============ Tab 1: 单样本预测 ============
tab_single, tab_batch = st.tabs(["📝 单样本预测", "📊 批量预测"])

with tab_single:
    st.markdown("##### 输入 37 个环境特征变量")

    # 所有输入框放在一个 form 里
    with st.form("single_form"):
        inputs = {}
        cols = st.columns(4)
        for i, f in enumerate(FEATURES):
            r = FEATURE_RANGES[f]
            with cols[i % 4]:
                inputs[f] = st.number_input(
                    f, min_value=r["min"], max_value=r["max"],
                    value=r["default"], step=r["step"], format="%.1f",
                    key=f"inp_{f}"
                )

        run_btn = st.form_submit_button("🚀 运行预测", use_container_width=True, type="primary")

    if run_btn:
        feat_df = pd.DataFrame([inputs])
        with st.spinner("🔄 正在预测..."):
            preds = predict_metals(feat_df)

        st.markdown("#### 📊 预测结果")
        pred_row = preds.iloc[0].to_dict()
        st.markdown(render_metal_cards(pred_row), unsafe_allow_html=True)

        # 详细表格
        detail = pd.DataFrame([inputs])
        for m in METALS:
            detail[m] = preds[m].round(3)
        detail.insert(0, "#", 1)
        st.markdown("##### 详细数据")
        st.dataframe(detail, use_container_width=True, hide_index=True)

# ============ Tab 2: 批量预测 ============
with tab_batch:
    st.markdown("##### 上传 CSV 或 Excel 文件进行批量预测")

    # 示例文件下载
    sample_csv_path = APP_DIR / "sample_data.csv"
    if sample_csv_path.exists():
        with open(sample_csv_path, "rb") as f:
            st.download_button(
                "📥 下载示例文件 (sample_data.csv)",
                data=f,
                file_name="sample_data.csv",
                mime="text/csv",
                use_container_width=True
            )

    uploaded = st.file_uploader("选择文件", type=["csv","xlsx","xls"],
                                label_visibility="collapsed")

    if uploaded is not None:
        try:
            ext = Path(uploaded.name).suffix.lower()
            batch_df = pd.read_csv(uploaded) if ext == ".csv" else pd.read_excel(uploaded)

            missing = [c for c in FEATURES if c not in batch_df.columns]
            if missing:
                st.error(f"❌ 缺少 {len(missing)} 个特征变量: {', '.join(missing[:10])}")
            else:
                with st.spinner("🔄 正在批量预测..."):
                    preds_df = predict_metals(batch_df)

                st.success(f"✅ 预测完成！共 {len(preds_df):,} 条记录")
                st.markdown("#### 📊 预测结果统计")

                stats_cols = st.columns(6)
                for i, m in enumerate(METALS):
                    vals = preds_df[m].dropna()
                    if len(vals) > 0:
                        exceed_rate = (vals > STANDARDS[m]).mean() * 100
                        stats_cols[i].metric(
                            m, f"{vals.mean():.3f}",
                            delta=f"±{vals.std():.3f} | 超标率 {exceed_rate:.0f}%"
                        )
                    else:
                        stats_cols[i].metric(m, "N/A")

                # 合并结果
                result = batch_df.copy()
                for m in METALS:
                    result[m] = preds_df[m].round(3)

                st.markdown("#### 📋 详细结果")
                st.dataframe(result, use_container_width=True, height=400)

                # 图表
                st.markdown("#### 📈 预测值分布")
                chart_data = preds_df[METALS].head(100).round(3)
                st.bar_chart(chart_data)

                # 下载
                csv_data = result.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "📥 下载预测结果",
                    data=csv_data,
                    file_name="batch_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                    type="primary"
                )

        except Exception as e:
            st.error(f"❌ 处理失败: {e}")

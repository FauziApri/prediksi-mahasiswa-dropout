import os
import gc
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from imblearn.over_sampling import SMOTE

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Simulasi Prediksi Risiko Mahasiswa Dropout",
    page_icon="🎓",
    layout="wide"
)

st.title("Simulasi Prediksi Risiko Mahasiswa Dropout Berbasis Klasifikasi Machine Learning")
st.caption("Pipeline End-to-End: Eksplorasi Data (EDA) → Preprocessing & SMOTE → Komparasi Model → Simulasi Prediksi")

# ==========================================
# FUNGSI PIPELINE RINGAN & TER-CACHE
# ==========================================
@st.cache_data(show_spinner=False)
def load_raw_data(file_source):
    df = pd.read_csv(file_source, sep=';')
    df.columns = [c.strip().replace('\t', '') for c in df.columns]
    return df

@st.cache_resource(show_spinner=False)
def run_ml_pipeline(df):
    # 1. Penyaringan Klasifikasi Biner
    df_bin = df[df['Target'].isin(['Graduate', 'Dropout'])].copy()
    df_bin['Target_bin'] = (df_bin['Target'] == 'Dropout').astype(np.int8)

    # 2. Pemilihan 9 Fitur Utama
    base_features = [
        'Curricular units 2nd sem (approved)',
        'Curricular units 2nd sem (grade)',
        'Curricular units 1st sem (approved)',
        'Curricular units 1st sem (grade)',
        'Tuition fees up to date',
        'Age at enrollment',
        'Curricular units 2nd sem (evaluations)',
        'Admission grade',
        'Scholarship holder'
    ]
    data = df_bin[base_features + ['Target_bin']].copy()

    # 3. Penanganan Outlier (IQR Capping pada Age at enrollment)
    Q1 = data['Age at enrollment'].quantile(0.25)
    Q3 = data['Age at enrollment'].quantile(0.75)
    IQR = Q3 - Q1
    lower_age = Q1 - 1.5 * IQR
    upper_age = Q3 + 1.5 * IQR

    outlier_count = int(((data['Age at enrollment'] < lower_age) | (data['Age at enrollment'] > upper_age)).sum())
    data['Age at enrollment'] = np.clip(data['Age at enrollment'], lower_age, upper_age)

    # 4. Feature Engineering (3 Fitur Turunan)
    data['Total_approved'] = data['Curricular units 1st sem (approved)'] + data['Curricular units 2nd sem (approved)']
    data['Mean_grade'] = (data['Curricular units 1st sem (grade)'] + data['Curricular units 2nd sem (grade)']) / 2.0
    data['Grade_trend'] = data['Curricular units 2nd sem (grade)'] - data['Curricular units 1st sem (grade)']

    feature_cols = [c for c in data.columns if c != 'Target_bin']
    X = data[feature_cols]
    y = data['Target_bin']

    # 5. Train-Test Split (80:20 Stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 6. StandardScaler (gunakan float32 agar hemat RAM)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    # 7. SMOTE pada Data Latih
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

    # 8. Pelatihan & GridSearchCV Hemat Memori (n_jobs=1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models_and_params = {
        'Logistic Regression': (
            LogisticRegression(random_state=42, max_iter=1000),
            {'C': [0.01, 0.1, 1, 10]}
        ),
        'Random Forest': (
            RandomForestClassifier(random_state=42, n_jobs=1),
            {'n_estimators': [100, 200], 'max_depth': [5, 10, None], 'min_samples_split': [2, 5]}
        ),
        'Support Vector Machine (SVM)': (
            SVC(random_state=42),
            {'C': [0.1, 1, 10], 'kernel': ['rbf', 'linear']}
        )
    }

    results = []
    best_models = {}

    for name, (model, params) in models_and_params.items():
        grid = GridSearchCV(model, params, cv=cv, scoring='f1', n_jobs=1)
        grid.fit(X_train_res, y_train_res)

        if name == 'Support Vector Machine (SVM)':
            best_m = SVC(**grid.best_params_, probability=True, random_state=42)
            best_m.fit(X_train_res, y_train_res)
        else:
            best_m = grid.best_estimator_

        best_models[name] = best_m

        y_pred = best_m.predict(X_test_scaled)
        y_prob = best_m.predict_proba(X_test_scaled)[:, 1]

        results.append({
            'Algoritma': name,
            'Best Params': str(grid.best_params_),
            'Accuracy': round(accuracy_score(y_test, y_pred), 4),
            'Precision': round(precision_score(y_test, y_pred), 4),
            'Recall (Dropout)': round(recall_score(y_test, y_pred), 4),
            'F1-Score': round(f1_score(y_test, y_pred), 4),
            'ROC-AUC': round(roc_auc_score(y_test, y_prob), 4)
        })

    results_df = pd.DataFrame(results).sort_values(by='F1-Score', ascending=False).reset_index(drop=True)
    best_model_name = results_df.iloc[0]['Algoritma']
    best_overall_model = best_models[best_model_name]

    # Bersihkan memori sementara
    gc.collect()

    return {
        'n_bin': len(df_bin),
        'data_preview': data.head(10),
        'outlier_count': outlier_count,
        'lower_age': lower_age,
        'upper_age': upper_age,
        'y_train_before': dict(y_train.value_counts()),
        'y_train_after': dict(pd.Series(y_train_res).value_counts()),
        'X_test_scaled': X_test_scaled,
        'y_test': y_test,
        'results_df': results_df,
        'best_models': best_models,
        'best_model_name': best_model_name,
        'best_model': best_overall_model,
        'scaler': scaler,
        'feature_cols': feature_cols
    }

# ==========================================
# SIDEBAR: SUMBER DATASET
# ==========================================
with st.sidebar:
    st.header("Sumber Dataset")
    uploaded_file = st.file_uploader("Upload file data.csv (opsional)", type=["csv"])
    if uploaded_file is not None:
        df_raw = load_raw_data(uploaded_file)
        st.success("Menggunakan dataset dari file upload.")
    elif os.path.exists("data.csv"):
        df_raw = load_raw_data("data.csv")
        st.info("Menggunakan file lokal `data.csv`.")
    else:
        st.error("File `data.csv` tidak ditemukan di folder proyek. Silakan upload melalui tombol di atas.")
        st.stop()

with st.spinner("Memproses dataset dan menyiapkan model (hanya berjalan sekali)..."):
    pipeline = run_ml_pipeline(df_raw)

# ==========================================
# NAVIGASI 4 TAHAP PROSES (TABS)
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Dataset & EDA",
    "2. Preprocessing & SMOTE",
    "3. Training & Evaluasi Model",
    "4. Simulasi Prediksi"
])

# ------------------------------------------
# TAB 1: DATASET & EDA
# ------------------------------------------
with tab1:
    st.subheader("Ringkasan Dataset Asli")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Baris", f"{df_raw.shape[0]:,}")
    c2.metric("Total Kolom", f"{df_raw.shape[1]}")
    c3.metric("Missing Value", f"{df_raw.isnull().sum().sum()}")
    c4.metric("Data Duplikat", f"{df_raw.duplicated().sum()}")

    st.dataframe(df_raw.head(10), use_container_width=True)

    st.subheader("Exploratory Data Analysis (EDA)")
    col_eda1, col_eda2 = st.columns(2)

    with col_eda1:
        fig1, ax1 = plt.subplots(figsize=(5.5, 3.8), dpi=100)
        target_order = ['Graduate', 'Dropout', 'Enrolled']
        color_map = {'Graduate': '#2ecc71', 'Dropout': '#e74c3c', 'Enrolled': '#95a5a6'}
        target_counts = df_raw['Target'].value_counts().reindex(target_order)
        bars = ax1.bar(target_counts.index, target_counts.values,
                       color=[color_map[k] for k in target_order], edgecolor='black')
        ax1.set_title('Distribusi Kelas Target Mahasiswa', fontweight='bold')
        ax1.set_ylabel('Jumlah Mahasiswa')
        ax1.set_ylim(0, target_counts.max() * 1.15)
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 40, f"{h:,}", ha='center', fontweight='bold')
        st.pyplot(fig1)
        plt.close(fig1)

    with col_eda2:
        fig2, ax2 = plt.subplots(figsize=(5.5, 3.8), dpi=100)
        sns.boxplot(
            x='Target', y='Age at enrollment', hue='Target',
            data=df_raw, order=target_order, palette=color_map, legend=False, ax=ax2
        )
        ax2.set_title('Sebaran Usia & Outlier per Kategori Target', fontweight='bold')
        ax2.set_ylabel('Usia Saat Mendaftar')
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("**Heatmap Korelasi 9 Fitur Utama terhadap Risiko Dropout**")
    df_temp = df_raw[df_raw['Target'].isin(['Graduate', 'Dropout'])].copy()
    df_temp['Target_Dropout'] = (df_temp['Target'] == 'Dropout').astype(int)
    fitur_eda = [
        'Curricular units 2nd sem (approved)',
        'Curricular units 2nd sem (grade)',
        'Curricular units 1st sem (approved)',
        'Curricular units 1st sem (grade)',
        'Tuition fees up to date',
        'Age at enrollment',
        'Curricular units 2nd sem (evaluations)',
        'Admission grade',
        'Scholarship holder',
        'Target_Dropout'
    ]
    fig3, ax3 = plt.subplots(figsize=(9, 5.2), dpi=100)
    sns.heatmap(df_temp[fitur_eda].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, vmin=-1, vmax=1, ax=ax3)
    plt.xticks(rotation=45, ha='right')
    st.pyplot(fig3)
    plt.close(fig3)
    gc.collect()

# ------------------------------------------
# TAB 2: PREPROCESSING & SMOTE
# ------------------------------------------
with tab2:
    st.subheader("Tahapan Pembersihan & Transformasi Data")
    p1, p2, p3 = st.columns(3)
    p1.metric("Data Biner (Graduate & Dropout)", f"{pipeline['n_bin']:,} baris", help="Kategori 'Enrolled' dikeluarkan")
    p2.metric("Outlier Usia Ditangani (IQR)", f"{pipeline['outlier_count']} baris", help=f"Batas atas usia: {pipeline['upper_age']}")
    p3.metric("Total Fitur Akhir", f"{len(pipeline['feature_cols'])} fitur", help="9 fitur utama + 3 fitur rekayasa")

    st.markdown("**1. Pratinjau Data Setelah Feature Engineering (12 Fitur + Target Biner)**")
    st.dataframe(pipeline['data_preview'], use_container_width=True)

    st.markdown("**2. Penyeimbangan Kelas Data Latih dengan SMOTE**")
    s1, s2 = st.columns(2)
    with s1:
        st.write("Sebelum SMOTE (80% Data Latih):")
        st.json({
            "0 (Graduate)": int(pipeline['y_train_before'].get(0, 0)),
            "1 (Dropout)": int(pipeline['y_train_before'].get(1, 0))
        })
    with s2:
        st.write("Sesudah SMOTE (Seimbang):")
        st.json({
            "0 (Graduate)": int(pipeline['y_train_after'].get(0, 0)),
            "1 (Dropout)": int(pipeline['y_train_after'].get(1, 0))
        })

# ------------------------------------------
# TAB 3: TRAINING & EVALUASI MODEL
# ------------------------------------------
with tab3:
    st.subheader("Perbandingan Performa Model (Test Set 20%)")
    st.success(f"Model Terbaik Berdasarkan F1-Score: **{pipeline['best_model_name']}**")
    st.dataframe(pipeline['results_df'], use_container_width=True)

    col_ev1, col_ev2 = st.columns(2)
    with col_ev1:
        fig_fi, ax_fi = plt.subplots(figsize=(6, 4.4), dpi=100)
        rf_model = pipeline['best_models']['Random Forest']
        importances = pd.Series(rf_model.feature_importances_, index=pipeline['feature_cols']).sort_values(ascending=True)
        ax_fi.barh(importances.index, importances.values, color='#3498db', edgecolor='black')
        ax_fi.set_title('Feature Importance (Random Forest)', fontweight='bold')
        ax_fi.set_xlabel('Tingkat Kepentingan Fitur')
        st.pyplot(fig_fi)
        plt.close(fig_fi)

    with col_ev2:
        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.4), dpi=100)
        cm = confusion_matrix(pipeline['y_test'], pipeline['best_model'].predict(pipeline['X_test_scaled']))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
            xticklabels=['Prediksi: Graduate', 'Prediksi: Dropout'],
            yticklabels=['Aktual: Graduate', 'Aktual: Dropout']
        )
        ax_cm.set_title(f"Confusion Matrix - {pipeline['best_model_name']}", fontweight='bold')
        st.pyplot(fig_cm)
        plt.close(fig_cm)
    gc.collect()

# ------------------------------------------
# TAB 4: SIMULASI PREDIKSI
# ------------------------------------------
with tab4:
    st.subheader("Simulasi Prediksi Risiko DO pada Mahasiswa Baru")
    st.caption(f"Menggunakan model terbaik hasil pelatihan: **{pipeline['best_model_name']}**")

    with st.form("form_simulasi_end_to_end"):
        col1, col2 = st.columns(2)
        with col1:
            usia_masuk = st.number_input("Usia Masuk Kuliah", min_value=16, max_value=70, value=20, step=1)
            status_ukt = st.selectbox("Status Bayar UKT", options=["1: Lunas", "0: Menunggak"])
            status_beasiswa = st.selectbox("Status Penerima Beasiswa", options=["0: Bukan", "1: Iya"])
            nilai_seleksi = st.number_input(
                "Nilai Seleksi Masuk Universitas", min_value=0.0, max_value=200.0, value=120.5, step=0.5
            )
            evaluasi_sms2 = st.number_input(
                "Jumlah Total Evaluasi Diikuti (Semester 2)", min_value=0, max_value=40, value=8, step=1
            )

        with col2:
            matkul_lulus_sms1 = st.number_input("Jumlah Matkul Lulus (Semester 1)", min_value=0, max_value=20, value=6, step=1)
            nilai_sms1 = st.number_input(
                "Nilai Rata-Rata Matkul (Semester 1)", min_value=0.0, max_value=20.0, value=13.0, step=0.1,
                help="Skala 0 - 20 (Contoh: 13.0 setara IPS 2.60; batas lulus 10.0)"
            )
            matkul_lulus_sms2 = st.number_input("Jumlah Matkul Lulus (Semester 2)", min_value=0, max_value=20, value=5, step=1)
            nilai_sms2 = st.number_input(
                "Nilai Rata-Rata Matkul (Semester 2)", min_value=0.0, max_value=20.0, value=12.5, step=0.1,
                help="Skala 0 - 20 (Contoh: 12.5 setara IPS 2.50; batas lulus 10.0)"
            )

        submit = st.form_submit_button("Jalankan Prediksi Risiko", use_container_width=True)

    if submit:
        df_simulasi = pd.DataFrame([{
            'Curricular units 2nd sem (approved)': matkul_lulus_sms2,
            'Curricular units 2nd sem (grade)': nilai_sms2,
            'Curricular units 1st sem (approved)': matkul_lulus_sms1,
            'Curricular units 1st sem (grade)': nilai_sms1,
            'Tuition fees up to date': int(status_ukt.split(":")[0]),
            'Age at enrollment': usia_masuk,
            'Curricular units 2nd sem (evaluations)': evaluasi_sms2,
            'Admission grade': nilai_seleksi,
            'Scholarship holder': int(status_beasiswa.split(":")[0])
        }])

        # IQR Capping & Feature Engineering
        df_simulasi['Age at enrollment'] = np.clip(
            df_simulasi['Age at enrollment'], pipeline['lower_age'], pipeline['upper_age']
        )
        df_simulasi['Total_approved'] = df_simulasi['Curricular units 1st sem (approved)'] + df_simulasi['Curricular units 2nd sem (approved)']
        df_simulasi['Mean_grade'] = (df_simulasi['Curricular units 1st sem (grade)'] + df_simulasi['Curricular units 2nd sem (grade)']) / 2.0
        df_simulasi['Grade_trend'] = df_simulasi['Curricular units 2nd sem (grade)'] - df_simulasi['Curricular units 1st sem (grade)']

        X_simulasi = df_simulasi[pipeline['feature_cols']]
        X_scaled = pipeline['scaler'].transform(X_simulasi).astype(np.float32)

        prediksi = pipeline['best_model'].predict(X_scaled)[0]
        probabilitas = pipeline['best_model'].predict_proba(X_scaled)[0]
        prob_lulus = probabilitas[0] * 100
        prob_dropout = probabilitas[1] * 100

        m1, m2, m3 = st.columns(3)
        m1.metric("Keyakinan Lulus", f"{prob_lulus:.1f}%")
        m2.metric("Risiko Dropout", f"{prob_dropout:.1f}%")
        m3.metric("Tren Nilai (Sms 2 - Sms 1)", f"{df_simulasi['Grade_trend'].iloc[0]:+.1f}")

        st.markdown("---")
        st.subheader("Hasil Analisis & Keterangan Status")

        catatan_faktor = []
        if status_ukt.startswith("0"):
            catatan_faktor.append("status pembayaran UKT menunggak")
        if matkul_lulus_sms2 <= 3:
            catatan_faktor.append(f"jumlah mata kuliah lulus semester 2 rendah ({matkul_lulus_sms2} matkul)")
        if nilai_sms2 < 10.0:
            catatan_faktor.append(f"rata-rata nilai semester 2 di bawah standar kelulusan ({nilai_sms2:.1f}/20)")
        if df_simulasi['Grade_trend'].iloc[0] < -1.0:
            catatan_faktor.append(f"terjadi penurunan nilai dari semester 1 ke semester 2 ({df_simulasi['Grade_trend'].iloc[0]:+.1f})")

        if prediksi == 1:
            st.error(f"**Status Prediksi: BERPOTENSI DROPOUT** (Tingkat Risiko: **{prob_dropout:.1f}%**)")
            with st.container(border=True):
                st.markdown("**Arti Status:**")
                st.write(
                    "Kombinasi capaian akademik dan/atau kondisi administratif mahasiswa memiliki kemiripan pola "
                    "dengan kelompok mahasiswa yang tidak melanjutkan studi (*dropout*). Status ini berfungsi sebagai "
                    "peringatan dini (*early warning*), bukan vonis akhir."
                )
                if catatan_faktor:
                    st.markdown("**Indikator Perhatian Terdeteksi:**")
                    st.write("Faktor yang memengaruhi tingginya risiko antara lain: **" + ", ".join(catatan_faktor) + "**.")
                st.markdown("**Rekomendasi Tindak Lanjut:**")
                st.markdown(
                    "- Segera jadwalkan sesi konseling/bimbingan akademik dengan dosen wali.\n"
                    "- Evaluasi kendala perkuliahan, strategi belajar, dan pengambilan SKS pada semester berikutnya.\n"
                    "- Tinjau opsi keringanan, cicilan, atau bantuan biaya pendidikan apabila terdapat kendala UKT."
                )
        else:
            st.success(f"**Status Prediksi: BERTAHAN / BERPOTENSI LULUS** (Tingkat Keyakinan: **{prob_lulus:.1f}%**)")
            with st.container(border=True):
                st.markdown("**Arti Status:**")
                st.write(
                    "Performa kelulusan mata kuliah, capaian nilai rata-rata, serta kelancaran administrasi mahasiswa "
                    "berada pada jalur yang stabil dan mendukung penyelesaian studi hingga lulus tepat waktu."
                )
                if catatan_faktor:
                    st.markdown("**Catatan Pemantauan:**")
                    st.write(
                        "Meskipun diprediksi bertahan, tetap perlu memperhatikan: **" + ", ".join(catatan_faktor) + "** "
                        "agar tidak menurunkan performa pada semester selanjutnya."
                    )
                st.markdown("**Rekomendasi Tindak Lanjut:**")
                st.markdown(
                    "- Pertahankan konsistensi kelulusan mata kuliah dan capaian nilai di setiap semester.\n"
                    "- Lakukan pemantauan akademik secara berkala bersama dosen wali.\n"
                    "- Dorong mahasiswa untuk mengikuti kegiatan pengembangan akademik, magang, atau riset."
                )
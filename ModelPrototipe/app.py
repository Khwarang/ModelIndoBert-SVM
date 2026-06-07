import re
import pickle
from collections import Counter
from itertools import islice

import torch
import pandas as pd
import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from transformers import AutoTokenizer, AutoModel
from youtube_comment_downloader import YoutubeCommentDownloader

# --- KONFIGURASI HALAMAN UTAMA ---
st.set_page_config(page_title="YouTube Vibes Analyzer", page_icon="✨", layout="wide")

# --- CUSTOM CSS ---
CUSTOM_CSS = """
<style>
    html, body, [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at 22% 12%, rgba(59, 130, 246, 0.22), transparent 18%),
                    radial-gradient(circle at 95% 10%, rgba(236, 72, 153, 0.16), transparent 18%),
                    radial-gradient(circle at 10% 98%, rgba(16, 185, 129, 0.18), transparent 14%),
                    linear-gradient(180deg, #040617 0%, #0f172a 100%) !important;
        color: #e2e8f0;
    }
    [data-testid="stSidebar"] > div[role="complementary"] {
        background: rgba(15, 23, 42, 0.95);
        border-right: 1px solid rgba(148, 163, 184, 0.12);
        box-shadow: inset -4px 0 30px rgba(148, 163, 184, 0.05);
        backdrop-filter: blur(12px);
    }
    div[data-testid="metric-container"] {
        background: rgba(15, 23, 42, 0.88);
        border: 1px solid rgba(56, 189, 248, 0.18);
        box-shadow: 0 18px 40px rgba(59, 130, 246, 0.12);
        padding: 18px 18px 18px 22px;
        border-radius: 24px;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-4px);
        box-shadow: 0 25px 55px rgba(59, 130, 246, 0.22);
    }
    .stButton>button, button[kind="primary"] {
        background: linear-gradient(135deg, #6366f1 0%, #ec4899 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        box-shadow: 0 14px 30px rgba(99, 102, 241, 0.25);
        padding: 0.85rem 1.4rem !important;
        font-weight: 700 !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .stButton>button:hover, button[kind="primary"]:hover {
        transform: translateY(-2px) scale(1.02);
        box-shadow: 0 18px 40px rgba(236, 72, 153, 0.3);
    }
    .stTextInput>div>div>input, input[type="text"], textarea {
        background: rgba(15, 23, 42, 0.90) !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 10px !important; 
        padding: 14px !important;
    }
    button[role="tab"] {
        border-radius: 10px !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        background: rgba(15, 23, 42, 0.88) !important;
        color: #e2e8f0 !important;
        box-shadow: 0 10px 20px rgba(15, 23, 42, 0.2);
    }
    button[role="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #22c55e 0%, #38bdf8 100%) !important;
        color: #020617 !important;
    }
    .stExpander, .stExpander>div>div {
        background: rgba(15, 23, 42, 0.92) !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 10px !important;
    }
    .stSelectbox>div>div>div>div {
        background: rgba(15, 23, 42, 0.92) !important;
        color: #e2e8f0 !important;
        border-radius: 10px !important;
    }
    .stDownloadButton>button {
        border-radius: 10px !important;
    }
    .stProgress .stProgress > div > div > div {
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 100%) !important;
    }
    .subtitle-text {
        color: #cbd5e1;
        line-height: 1.75;
        font-size: 1.05rem;
        margin-top: -0.5rem;
    }
    .title-text {
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #38bdf8, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        padding-bottom: 10px;
        letter-spacing: 0.08em;
    }
    .glow-box {
        border: 1px solid rgba(56, 189, 248, 0.15);
        background: rgba(15, 23, 42, 0.75);
        border-radius: 20px;
        padding: 18px;
        box-shadow: 0 18px 50px rgba(56, 189, 248, 0.10);
        backdrop-filter: blur(12px);
    }
</style>
"""

# --- FUNGSI PEMBANTU ---
def get_video_id(url):
    """Mendapatkan ID Video dari URL YouTube."""
    pattern = r'(?:https?:\/\/)?(?:www\.)?(?:youtube\.com\/(?:[^\/\n\s]+\/\S+\/|(?:v|e(?:mbed)?)\/|\S*?[?&]v=)|youtu\.be\/)([a-zA-Z0-9_-]{11})'
    match = re.search(pattern, url)
    return match.group(1) if match else None

@st.cache_resource
def load_all_models():
    """Meload IndoBERT, SVM, dan Label Encoder ke dalam cache."""
    # Load BERT
    model_name = 'mdhugol/indonesia-bert-sentiment-classification'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    bert_model = AutoModel.from_pretrained(model_name)
    
    # Load SVM dan Label Encoder
    try:
        with open('svm_model.pkl', 'rb') as f:
            svm_model = pickle.load(f)
        with open('label_encoder.pkl', 'rb') as f:
            le = pickle.load(f)
    except FileNotFoundError:
        return None, None, None, None
        
    return tokenizer, bert_model, svm_model, le


def setup_session_state():
    if 'analysis_data' not in st.session_state:
        st.session_state.analysis_data = None
    if 'analysis_summary' not in st.session_state:
        st.session_state.analysis_summary = {}
    if 'analysis_mode' not in st.session_state:
        st.session_state.analysis_mode = 'Standard'
    if 'comment_sort' not in st.session_state:
        st.session_state.comment_sort = 'Populer'


def extract_top_topics(df_hasil, top_n=6):
    teks_semua = " ".join(df_hasil['Komentar'].astype(str).tolist()).lower()
    teks_semua = re.sub(r'http\S+|www\.\S+', ' ', teks_semua)
    teks_semua = re.sub(r'[^a-z0-9\s]', ' ', teks_semua)
    tokens = [w for w in teks_semua.split() if len(w) > 2]

    stopwords = {
        'yang', 'dan', 'untuk', 'ini', 'dari', 'kepada', 'ada', 'kamu', 'sudah', 'tidak',
        'di', 'ke', 'dengan', 'saat', 'juga', 'apa', 'itu', 'aku', 'nya', 'lagi', 'masih',
        'boleh', 'kerja', 'sangat', 'mereka', 'akan', 'atau', 'jadi', ' sangat', 'https',
        'https', 'com', 'video', 'youtube', 'yg', 'gak', 'nih', 'aja', 'banyak', 'kalo', 'sih'
    }
    tokens = [token for token in tokens if token not in stopwords]
    if not tokens:
        return []

    top_words = Counter(tokens).most_common(top_n)
    return top_words


def display_analysis(df_hasil):
    total_positif = len(df_hasil[df_hasil['Sentimen'] == 'POSITIF'])
    total_negatif = len(df_hasil[df_hasil['Sentimen'] == 'NEGATIF'])
    total_netral = len(df_hasil[df_hasil['Sentimen'] == 'NETRAL'])

    sentimen_dict = {'POSITIF': total_positif, 'NEGATIF': total_negatif, 'NETRAL': total_netral}
    mayoritas = max(sentimen_dict, key=sentimen_dict.get)

    st.markdown("<br>", unsafe_allow_html=True)
    if mayoritas == 'POSITIF':
        st.success("### 🍀 GREEN FLAG VIBES!\nWah, mayoritas netizen **SENANG** dan ngasih pujian buat video ini! 😍🫶")
        st.toast('Komentarnya positif semua! 🥳', icon='✨')
        st.balloons()
    elif mayoritas == 'NEGATIF':
        st.error("### 🚩 RED FLAG ALERT!\nHati-hati! Kolom komentar lagi **PANAS**! Banyak netizen yang ngamuk atau nyinyir di video ini! 😡🔥")
        st.toast('Waduh, banyak yang marah! 🚨', icon='🔥')
    else:
        st.info("### 🧊 CHILL VIBES!\nRata-rata komentar di sini **SANGAT SANTUY** dan netral. Nggak ada drama yang aneh-aneh. 😌🍵")
        st.toast('Vibes-nya adem ayem 🍵', icon='🧊')
        st.snow()

    st.markdown("<br>", unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(
        ["📊 Vibe", "🗂️ Database", "💡 Insight"]
    )

    with tab1:
        st.markdown("### Ringkasan Sentimen Netizen")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("💬 Total Komentar", len(df_hasil))
        m2.metric("✨ Positif", total_positif)
        m3.metric("🔥 Negatif", total_negatif)
        m4.metric("🧊 Netral", total_netral)

        st.markdown("<br><br>", unsafe_allow_html=True)
        col_chart, col_cloud = st.columns(2)

        with col_chart:
            st.markdown("#### 🍩 Rasio Sentimen")
            sentimen_counts = df_hasil['Sentimen'].value_counts().reset_index()
            sentimen_counts.columns = ['Sentimen', 'Jumlah']
            fig = px.pie(sentimen_counts, values='Jumlah', names='Sentimen', 
                         hole=0.5, 
                         color='Sentimen',
                         color_discrete_map={'POSITIF':'#10b981', 'NEGATIF':'#ef4444', 'NETRAL':'#f59e0b'})
            fig.update_layout(margin=dict(t=0, b=0, l=0, r=0), showlegend=True)
            st.plotly_chart(fig, use_container_width=True)

        with col_cloud:
            st.markdown("#### ☁️ Kata Paling Sering Muncul")
            semua_teks = " ".join(df_hasil['Komentar'].tolist())
            if semua_teks.strip():
                wordcloud = WordCloud(width=800, height=400, 
                                      background_color='rgba(255, 255, 255, 0)', mode="RGBA",
                                      colormap='plasma').generate(semua_teks)
                fig_wc, ax_wc = plt.subplots(figsize=(10, 5))
                ax_wc.imshow(wordcloud, interpolation='bilinear')
                ax_wc.axis('off')
                fig_wc.patch.set_alpha(0)
                st.pyplot(fig_wc)
            else:
                st.info("Komentar kurang panjang untuk membuat Awan Kata.")

    with st.expander("🔎 Topik Paling Dibahas", expanded=False):
        top_topics = extract_top_topics(df_hasil, top_n=7)
        if top_topics:
            topic_df = pd.DataFrame(top_topics, columns=['Topik', 'Jumlah'])
            fig_topics = px.bar(topic_df, x='Jumlah', y='Topik', orientation='h', color='Jumlah', color_continuous_scale='teal')
            fig_topics.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=350, yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig_topics, use_container_width=True)
        else:
            st.info("Belum dapat mengekstrak topik dari komentar.")

    with tab2:
        st.markdown("### 📂 Jelajahi Komentar")
        filter_sentimen = st.selectbox("Pilih filter sentimen:", ["Semua Vibe", "POSITIF", "NEGATIF", "NETRAL"])

        if filter_sentimen == "Semua Vibe":
            df_tampil = df_hasil
        else:
            df_tampil = df_hasil[df_hasil['Sentimen'] == filter_sentimen]

        st.dataframe(df_tampil, use_container_width=True, height=400)

        csv = df_hasil.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Data (.csv)",
            data=csv,
            file_name='youtube_vibes.csv',
            mime='text/csv',
            type="primary"
        )

    with tab3:
        st.markdown("### 🤖 Di Balik Layar (How it works?)")
        st.info("**Arsitektur Model:** IndoBERT (HuggingFace) + Support Vector Machine (Scikit-Learn)")
        st.write("""
        Prototipe ini dibuat untuk keperluan penelitian. Saat kamu memasukkan link video:
        1. Sistem melakukan *Scraping* komentar terpopuler secara langsung (tanpa API Key).
        2. Teks dibersihkan dan diubah menjadi *Word Embeddings* menggunakan **IndoBERT**.
        3. *Embeddings* tersebut dimasukkan ke dalam model klasifikasi **SVM** yang telah dilatih sebelumnya untuk memprediksi kategori kelas sentimen.
        """)
        with st.expander("✨ Contoh Komentar Unggulan", expanded=True):
            if not df_hasil.empty:
                st.markdown("**Top 3 Komentar dengan Likes tertinggi**")
                top_comments = df_hasil.sort_values(by='Likes', ascending=False).head(3)
                for _, row in top_comments.iterrows():
                    st.write(f"- **{row['Sentimen']}** • {row['Username']} ({row['Likes']} likes): {row['Komentar']}")
            else:
                st.write("Tidak ada komentar untuk ditampilkan.")


def main():
    # Inject CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    
    # Load Models
    with st.spinner("Memanaskan mesin AI... 🤖"):
        tokenizer, bert_model, svm_model, le = load_all_models()
        
    if not svm_model:
        st.error("Waduh, file model (.pkl) kamu belum ada di folder ini nih!")
        st.stop()

    # --- SIDEBAR (PENGATURAN MODERN) ---
    setup_session_state()
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/1384/1384060.png", width=80)
        st.title("⚙️ Kontrol Panel")
        st.markdown("Masukin link YouTube yang mau dikepoin *vibes*-nya!")
        st.caption("Realtime vibes scanner dengan nuansa futuristik dan Gen-Z energy.")
        
        youtube_url = st.text_input("🔗 Link YouTube:", placeholder="Paste link di sini...")
        jumlah_komentar = st.slider("Target Data:", min_value=10, max_value=2000, value=50, step=10)
        
        st.selectbox(
            "Cara Sort Komentar:",
            ["Populer", "Terbaru"],
            index=0,
            key='comment_sort'
        )
        st.selectbox(
            "Mode Analisis:",
            ["Standard", "Ringkas"],
            index=0,
            key='analysis_mode'
        )
        
        mulai_analisis = st.button("✨ Mulai Analisis", use_container_width=True, type="primary")
        st.button("🔄 Reset Analisis", use_container_width=True, type="secondary", on_click=lambda: st.session_state.update({
            'analysis_data': None,
            'analysis_summary': {},
            'analysis_mode': 'Standard'
        }))
        
        st.divider()
        with st.expander("🎧 Quick Vibes Tips", expanded=True):
            st.markdown("""
            - Pilih jumlah komentar sesuai mood: cepat dengan 50, deep dive dengan 500+.
            - Gunakan video dengan aktivitas komentar tinggi untuk deteksi vibes paling akurat.
            - Kalau lagi butuh energinya, coba link konser, challenge, atau reaction.
            """)
        
        st.subheader("🎯 Performa AI (SVM)")
        st.caption("Hasil pengujian model penelitian:")
        
        col_met1, col_met2 = st.columns(2)
        col_met1.metric("Akurasi", "99.29%")
        col_met2.metric("Presisi", "99.33%") 
        
        col_met3, col_met4 = st.columns(2)
        col_met3.metric("Recall", "99.00%")  
        col_met4.metric("F1-Score", "99.33%")

        st.markdown("""
        <div style="background-color: rgba(16, 185, 129, 0.1); padding: 10px; border-radius: 5px; margin-top: 10px;">
            <small>✨ <b>Catatan Model:</b> <i>Low False Positives & Negatives</i>. Sangat handal dalam mengklasifikasikan kelas negatif, netral, maupun positif.</small>
        </div>
        """, unsafe_allow_html=True)

    # --- HALAMAN UTAMA (DASHBOARD) ---
    st.markdown(
        '<div class="glow-box" style="margin-bottom: 24px;">'
        '<h1 class="title-text">✨ YouTube Vibes Analyzer</h1>'
        '<p class="subtitle-text">Cari tahu apakah netizen lagi nyinyir, seneng, atau biasa aja di suatu video YouTube pakai kecerdasan buatan (IndoBERT + SVM).</p>'
        '</div>',
        unsafe_allow_html=True
    )
    st.markdown("---")

    if mulai_analisis:
        if not youtube_url:
            st.toast('Psst! Link YouTube-nya diisi dulu ya 😅', icon='⚠️')
            st.warning("👈 Masukkan link video YouTube di menu sebelah kiri.")
        else:
            video_id = get_video_id(youtube_url)
            
            if video_id:
                st.markdown("### 📺 Video Target")
                vid_col, empty_col = st.columns([2.5, 1])
                with vid_col:
                    st.video(youtube_url)
                st.markdown("<br>", unsafe_allow_html=True)

            sort_by = 0 if st.session_state.comment_sort == 'Populer' else 1
            status_text = st.empty()
            progress_bar = st.progress(0)
            status_text.info("🚀 Memulai Misi Analisis...")

            try:
                status_text.text("🕵️‍♂️ Mengumpulkan komentar dari YouTube...")
                downloader = YoutubeCommentDownloader()
                generator = downloader.get_comments_from_url(youtube_url, sort_by=sort_by)
                
                data_komentar = []
                for idx, comment in enumerate(islice(generator, jumlah_komentar), start=1):
                    data_komentar.append({
                        "Username": comment.get('author', 'Anonim'),
                        "Waktu": comment.get('time', ''),
                        "Likes": comment.get('votes', 0),
                        "Komentar": comment.get('text', '')
                    })
                    progress_bar.progress(min(int((idx / jumlah_komentar) * 100), 100))
                progress_bar.progress(100)

                if not data_komentar:
                    status_text.error("Yah, nggak ada komentar di video ini 🥲")
                    st.stop()

                status_text.text("🧠 Membaca makna kalimat (IndoBERT)...")
                status_text.text("⚖️ Mengklasifikasikan sentimen (SVM)...")
                
                progress_bar.progress(0)
                for idx, item in enumerate(data_komentar, start=1):
                    teks = item["Komentar"]
                    
                    inputs = tokenizer(teks, return_tensors='pt', padding=True, truncation=True)
                    with torch.no_grad():
                        outputs = bert_model(**inputs)
                        embedding = outputs.last_hidden_state[:, 0, :].numpy()
                    
                    prediction = svm_model.predict(embedding)
                    label = le.inverse_transform(prediction)[0]
                    
                    item["Sentimen"] = label.upper()
                    progress_bar.progress(min(int((idx / len(data_komentar)) * 100), 100))
                progress_bar.progress(100)

                df_hasil = pd.DataFrame(data_komentar)
                st.session_state.analysis_data = df_hasil
                status_text.success("Selesai! Berhasil menganalisis data 🎉")

            except Exception as e:
                status_text.error("Terjadi Kesalahan!")
                st.error(f"Error detail: {e}")
                st.stop()

            display_analysis(df_hasil)

    elif st.session_state.analysis_data is not None:
        st.info("📌 Menampilkan hasil analisis terakhir. Klik Reset Analisis untuk mulai dari awal.")
        display_analysis(st.session_state.analysis_data)
    else:
        st.info("👈 Masukkan Link Video YouTube di sebelah kiri dan klik **Mulai Analisis**!")
        st.markdown("""
        <div class="glow-box" style="text-align:center; opacity: 0.95; margin-top: 50px;">
            <img src="https://cdn-icons-png.flaticon.com/512/3128/3128303.png" width="200">
            <h3 style="margin-top: 20px; color: #e2e8f0;">Sistem siap digunakan...</h3>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
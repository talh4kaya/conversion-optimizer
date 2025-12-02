import streamlit as st
import pandas as pd
import numpy as np
import time
from bandit_engine import WebSiteEnv, ThompsonAgent # Kendi yazdığımız motoru çağırıyoruz

# --- SAYFA AYARLARI ---
st.set_page_config(page_title="RL Conversion Optimizer", layout="wide")

# --- BAŞLIK VE AÇIKLAMA ---
st.title("🧠 AI Tabanlı Dönüşüm Optimizasyonu")
st.markdown("""
Bu dashboard, **Reinforcement Learning (Thompson Sampling)** kullanarak hangi reklamın veya ürünün
daha fazla dönüşüm getirdiğini **canlı yayında** öğrenen bir sistemi simüle eder.
""")

# --- SIDEBAR (AYARLAR) ---
st.sidebar.header("⚙️ Simülasyon Ayarları")
st.sidebar.info("Model buradaki oranları bilmez! Deneme-yanılma ile bulmaya çalışacak.")

# Kullanıcıdan gerçek oranları alalım
rate_a = st.sidebar.slider("Reklam A - Gerçek Başarı (%)", 1, 40, 5) / 100
rate_b = st.sidebar.slider("Reklam B - Gerçek Başarı (%)", 1, 40, 20) / 100
rate_c = st.sidebar.slider("Reklam C - Gerçek Başarı (%)", 1, 40, 10) / 100

sim_speed = st.sidebar.select_slider("Simülasyon Hızı", options=["Yavaş", "Orta", "Hızlı"], value="Orta")
total_visitors = st.sidebar.number_input("Toplam Ziyaretçi Sayısı", min_value=100, max_value=5000, value=1000)

start_btn = st.sidebar.button("🚀 Simülasyonu Başlat")

# --- HIZ AYARI ---
speed_map = {"Yavaş": 0.1, "Orta": 0.01, "Hızlı": 0.001}
sleep_time = speed_map[sim_speed]

# --- ANA EKRAN ---
if start_btn:
    # 1. Ortamı ve Ajanı Başlat
    true_rates = [rate_a, rate_b, rate_c]
    env = WebSiteEnv(true_rates)
    agent = ThompsonAgent(num_arms=3)
    
    # Görselleştirme için yer tutucular (Placeholders)
    col1, col2, col3 = st.columns(3)
    metric_total = col1.empty()
    metric_ctr = col2.empty()
    metric_best = col3.empty()
    
    st.markdown("### 📈 Canlı Performans Grafikleri")
    chart_col1, chart_col2 = st.columns([2, 1])
    line_chart_place = chart_col1.empty()
    bar_chart_place = chart_col2.empty()
    
    # Veri Saklama
    history_ctr = []
    arm_counts = [0, 0, 0] # A, B, C seçilme sayıları
    total_clicks = 0
    
    # --- SİMÜLASYON DÖNGÜSÜ ---
    for i in range(1, total_visitors + 1):
        # Ajan seçim yapar
        selected_arm = agent.select_arm()
        
        # Çevre cevap verir (Tıklandı mı?)
        reward = env.get_reward(selected_arm)
        
        # Ajan öğrenir
        agent.update(selected_arm, reward)
        
        # İstatistikleri Güncelle
        arm_counts[selected_arm] += 1
        total_clicks += reward
        current_ctr = total_clicks / i
        history_ctr.append(current_ctr)
        
        # Her 10 adımda bir ekranı güncelle (Performans için)
        if i % 10 == 0 or i == 1:
            # Metrikler
            metric_total.metric("Toplam Ziyaretçi", i)
            metric_ctr.metric("Ortalama CTR (Başarı)", f"%{current_ctr*100:.2f}")
            
            # En iyi kolu tahmin et (Alpha değeri en yüksek olan)
            predicted_best = np.argmax(agent.alphas)
            ad_names = ["Reklam A", "Reklam B", "Reklam C"]
            metric_best.metric("Modelin Favorisi", ad_names[predicted_best])
            
            # Çizgi Grafik (Zamanla CTR)
            line_data = pd.DataFrame(history_ctr, columns=["CTR"])
            line_chart_place.line_chart(line_data)
            
            # Bar Grafik (Hangi reklam ne kadar seçildi?)
            bar_data = pd.DataFrame({
                "Reklamlar": ad_names,
                "Gösterim Sayısı": arm_counts
            }).set_index("Reklamlar")
            bar_chart_place.bar_chart(bar_data)
            
            time.sleep(sleep_time)

    st.success("✅ Simülasyon Tamamlandı! Model en kârlı reklamı buldu ve trafiği oraya yönlendirdi.")
    
    # Sonuç Yorumu
    best_arm_index = np.argmax(arm_counts)
    st.info(f"""
    **Sonuç Analizi:**
    Model {total_visitors} ziyaretçinin çoğunu **{ad_names[best_arm_index]}** seçeneğine yönlendirdi. 
    Eğer klasik A/B testi yapsaydık, kötü reklamları da eşit sayıda gösterip potansiyel müşteri kaybedecektik.
    """)

else:
    st.warning("Lütfen sol menüden ayarları yapın ve 'Başlat' butonuna basın.")
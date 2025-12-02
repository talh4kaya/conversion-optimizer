import numpy as np
import random

class WebSiteEnv:
    """
    Gerçek dünyayı simüle eder.
    Model bu sınıftaki oranları BİLMEZ, deneyerek bulur.
    """
    def __init__(self, true_rates):
        self.true_rates = true_rates
        
    def get_reward(self, arm_index):
        # Simülasyon: Rastgele bir sayı üret, eğer gerçek orandan küçükse tıkla (1)
        # Örn: Oran 0.15 ise, %15 ihtimalle 1 döner.
        return 1 if random.random() < self.true_rates[arm_index] else 0

class ThompsonAgent:
    """
    Reinforcement Learning Ajanı.
    Thompson Sampling algoritması kullanarak hangi kolu seçeceğine karar verir.
    """
    def __init__(self, num_arms):
        self.num_arms = num_arms
        # Beta dağılımı parametreleri (Başlangıçta hepsi 1)
        # Alpha = Tıklama (Başarı), Beta = Tıklamama (Başarısızlık)
        self.alphas = np.ones(num_arms)
        self.betas = np.ones(num_arms)
        
    def select_arm(self):
        # Her kol için Beta dağılımından bir örnek çek
        # Olasılığı en yüksek çıkanı seç (Exploration & Exploitation)
        samples = [np.random.beta(self.alphas[i], self.betas[i]) for i in range(self.num_arms)]
        return np.argmax(samples)
        
    def update(self, arm, reward):
        # Sonuca göre parametreleri güncelle (Öğrenme Adımı)
        if reward == 1:
            self.alphas[arm] += 1
        else:
            self.betas[arm] += 1
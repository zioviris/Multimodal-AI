import numpy as np
import pandas as pd

def generate_data(n_samples=1000, length=50, noise=0.1, seed=42):
    np.random.seed(seed)
    data = []
    labels = []

    for i in range(n_samples):
        freq = np.random.choice([1, 3, 5])
        phase = np.random.rand() * 2 * np.pi
        t = np.linspace(0, 1, length)
        signal = np.sin(2 * np.pi * freq * t + phase)
        noisy_signal = signal + noise * np.random.randn(length)
        data.append(noisy_signal)
        labels.append(freq)
    
    df = pd.DataFrame(data)
    df["label"] = labels
    return df

if __name__ == "__main__":
    df = generate_data()
    df.to_csv("data/synthetic_data.csv", index=False)
    print("✅ Synthetic dataset saved as synthetic_data.csv")
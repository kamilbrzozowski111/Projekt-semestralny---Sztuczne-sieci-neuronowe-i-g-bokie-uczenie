import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt
import requests
import io
import zipfile
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

#Przygotowanie danych
def get_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    r = requests.get(url)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    df = pd.read_csv(z.open('SMSSpamCollection'), sep='\t', names=['label', 'text'])
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

df = get_data()
vocab = {word: i+1 for i, word in enumerate(set(" ".join(df['text']).lower().split()))}
vocab_size = len(vocab) + 1

def encode(text):
    return [vocab[w] for w in text.lower().split() if w in vocab][:50] + [0] * (50 - len([vocab[w] for w in text.lower().split() if w in vocab]))

X = torch.tensor([encode(t) for t in df['text']], dtype=torch.long)
y = torch.tensor(df['label'].values, dtype=torch.float32)
texts_orig = df['text'].values


X_train, X_test, y_train, y_test, texts_train, texts_test = train_test_split(X, y, texts_orig, test_size=0.2, random_state=42)

train_loader = DataLoader(list(zip(X_train, y_train)), batch_size=32, shuffle=True)


class SpamModel(nn.Module):
    def __init__(self, v_size, h_dim=64, n_layers=1, act_fn=nn.ReLU()):
        super().__init__()
        self.emb = nn.Embedding(v_size, 32)
        self.lstm = nn.LSTM(32, h_dim, n_layers, batch_first=True)
        self.act = act_fn 
        self.fc = nn.Linear(h_dim, 1)
        
    def forward(self, x):
        _, (h, _) = self.lstm(self.emb(x))
        return torch.sigmoid(self.fc(self.act(h[-1]))).squeeze()

#Trening
model = SpamModel(vocab_size)
optimizer = optim.Adam(model.parameters(), lr=0.01)
criterion = nn.BCELoss()
history = {'train_loss': [], 'train_acc': []}

print("Rozpoczynam trening...")
for epoch in range(10):
    model.train()
    epoch_loss = 0
    correct = 0
    total = 0
    
    for texts_batch, labels_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(texts_batch)
        loss = criterion(outputs, labels_batch)
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        preds = (outputs > 0.5).float()
        correct += (preds == labels_batch).sum().item()
        total += labels_batch.size(0)
    
    history['train_loss'].append(epoch_loss / len(train_loader))
    history['train_acc'].append(correct / total)
    print(f"Epoka {epoch+1}: Loss: {history['train_loss'][-1]:.4f}, Acc: {history['train_acc'][-1]:.4f}")

#Ewaluacja
model.eval()
with torch.no_grad():
    y_pred_probs = model(X_test)
    y_pred = (y_pred_probs > 0.5).float()
    y_true = y_test


print("\n" + "="*50)
print("PRZYKŁADOWE BŁĘDNE PREDYKCJE")
print("="*50)
errors = (y_pred != y_true)
error_indices = torch.where(errors)[0]

# Wyświetlanie max 10 błędnych predykcji
for i in error_indices[:10]:
    idx = i.item()
    label_str = "SPAM" if y_true[idx] == 1 else "HAM"
    pred_str = "SPAM" if y_pred[idx] == 1 else "HAM"
    prob = y_pred_probs[idx].item()
    
    print(f"Tekst: {texts_test[idx]}")
    print(f"Prawdziwa etykieta: {label_str} | Przewidziana: {pred_str} (Prawdopodobieństwo: {prob:.4f})")
    print("-" * 30)

#Wizualizacja wyników
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Loss', color='red')
plt.title('Krzywa Straty (Training Loss)')
plt.xlabel('Epoka')
plt.ylabel('Błąd')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history['train_acc'], label='Accuracy', color='blue')
plt.title('Krzywa Dokładności (Training Accuracy)')
plt.xlabel('Epoka')
plt.ylabel('Dokładność')
plt.legend()

plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 6))
cm = confusion_matrix(y_true.numpy(), y_pred.numpy())
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Ham', 'Spam'])
disp.plot(cmap=plt.cm.Blues)
plt.title('Macierz Pomyłek')
plt.show()
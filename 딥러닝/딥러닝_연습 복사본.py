#***딥러닝 연습***
#파이토치 라이브러리 임포트
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt


# 1. 데이타 만들기
torch.manual_seed(42)

x = torch.randn(500,2)
y = (x[:,0] + x[:,1] > 0).long()

print('x shape:', x.shape)
print('y shape:', y.shape)

x_train, x_val, y_train, y_val = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

train_ds = TensorDataset(x_train, y_train)
val_ds = TensorDataset(x_val, y_val)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

print('train batches:', len(train_loader))
print('val batches:', len(val_loader))


# 2. 모델 정의 (class)
class SimpleNet(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=16, output_dim=1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        '''
        x : (배치크기, 입력차원) 텐서
        '''
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x
    
model = SimpleNet(input_dim=2, hidden_dim=16, output_dim=1)
print(model)

# 3. 손실함수 + 옵티마이저 + 학습루프
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

train_history = {
    "loss": [],
    "val_loss": [],
    "val_acc": []
}

def train_model(num_epochs=20):
    # 🔥 매번 학습 시작할 때 기록 초기화
    train_history["loss"].clear()
    train_history["val_loss"].clear()
    train_history["val_acc"].clear()

    for epoch in range(1, num_epochs+1):
        # ---------- Train ----------
        model.train()
        total_loss = 0.0
        
        train_loop = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [Train]")

        for batch_x, batch_y in train_loop:
            optimizer.zero_grad()

            logits = model(batch_x).squeeze(1)
            loss = criterion(logits, batch_y.float())

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            train_loop.set_postfix({"loss": loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        train_history["loss"].append(avg_loss)

        # ---------- Val ----------
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                logits = model(batch_x).squeeze(1)
                loss = criterion(logits, batch_y.float())
                val_loss += loss.item()

                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).long()

                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)

        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct / total

        train_history["val_loss"].append(avg_val_loss)
        train_history["val_acc"].append(val_acc)

        print(f"Epoch {epoch}: Train Loss={avg_loss:.4f} | "
              f"Val Loss={avg_val_loss:.4f}, Val Acc={val_acc:.3f}")

    print("\n▶ 학습 완료!\n")


def show_graph():
    if len(train_history["loss"]) == 0:
        print("⚠ 아직 학습 기록이 없습니다. 먼저 학습(1번)을 실행하세요.")
        return

    epochs = range(1, len(train_history["loss"]) + 1)

    plt.figure(figsize=(10,5))
    # 🔥 Train / Val loss 겹쳐서 출력
    plt.plot(epochs, train_history["loss"],     label="Train Loss")
    plt.plot(epochs, train_history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10,5))
    # 🔥 Val Accuracy 그래프
    plt.plot(epochs, train_history["val_acc"], label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.show()


# ================================
#        메 인  메 뉴
# ================================
while True:
    print("\n=============== 메뉴 ===============")
    print("1. 학습 (Train)")
    print("2. 그래프 출력 (Show Loss Graph)")
    print("3. 종료 (Exit)")
    print("====================================")
    
    choice = input("원하는 번호를 입력하세요: ")

    if choice == "1":
        train_model()

    elif choice == "2":
        show_graph()

    elif choice == "3":
        print("프로그램을 종료합니다.")
        break

    else:
        print("⚠ 올바른 번호(1, 2, 3)를 입력하세요.")

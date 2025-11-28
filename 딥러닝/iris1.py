import torch               #파이토치 불러오기
import torch.nn as nn      #신경망 불러오기
import torch.optim as optim     #옵티마이징-최적화 불러오기
from torch.utils.data import TensorDataset, DataLoader     #파이토치에서 데이터라이브러리 데이터 로드 불러오기
from sklearn.model_selection import train_test_split       #train 셋 test셋 나누는 라이브러리 불러오기
from sklearn.preprocessing import StandardScaler           #스케일러 불러오기
from sklearn.datasets import load_iris                     # 데이터 로드

# 1. 데이터 로드
iris = load_iris()                              #아이리스 데이터로드
X = iris.data        # (150, 4)                 # X - 컬럼
y = iris.target      # (150,)                   # y - 타겟

# train/val 나누기
X_train, X_test, y_train, y_test = train_test_split(                    #검증용 데이터 나누기
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 스케일링 (표준화)
scaler = StandardScaler()                                       #0~1 사잇값으로 데이터 표준화
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)                               #테스트 fit 금지 transform만

# numpy → torch tensor
X_train_t = torch.tensor(X_train, dtype=torch.float32)          #  넘파이 배열에서 텐서배열로 바꿔주기
y_train_t = torch.tensor(y_train, dtype=torch.long)             #(실수 게산이 필요하여 float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# Dataset & DataLoader
train_ds = TensorDataset(X_train_t, y_train_t)        #텐서 배열형태로 학습데이터와 검증데이터를 묶음(X,y인덱스값 맞춰서 묶어줌)
test_ds = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)        #한 에포크에 학습할 데이터 샘플 묶음 섞음 ok
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

# 2. 모델 정의
class IrisNet(nn.Module):                           #딥러닝 모델 선언
    def __init__(self):                             #초기함수
        super().__init__()                          #부모함수 초기화함수?
        self.net = nn.Sequential(                   #레이어들을 순서대로 묶어서 하나의 네트워크로 만든 것
            nn.Linear(4, 16),                       #입력: 4 차원 → 출력: 16 차원 (첫 번째 은닉층).
            nn.ReLU(),                              # 활성화 함수(activation function), 비선형성 부여
            nn.Linear(16, 16),                      # 두번째 은닉층 입력 16 -> 출략 16
            nn.ReLU(),                              # 다시 비선형성
            nn.Linear(16, 3),  # 3 클래스             # 출력층, 3개 클래스에 대한 점수(logit) 출력.
        )

    def forward(self, x):                           # 입력 x가 네트워크를 통과하면서 어떻게 변환될지 정의하는 함수.
        return self.net(x)

model = IrisNet().to('cpu')                        # 정의한 모델 클래스의 인스턴스(실제 모델 객체) 생성

# 3. 손실함수 & 옵티마이저
criterion = nn.CrossEntropyLoss()                   # 예측 확률 분포 vs 정답 라벨의 차이를 측정, 정답 클래스의 예측 확률이 낮을수록 손실이 커짐
optimizer = optim.Adam(model.parameters(), lr=0.01) # Adam optimizer(가중치 업데이트 알고리즘) 생성
                                                    # model.parameters() 모델 안의 모든 학습 가능한 파라미터들(W, b), lr=0.01 → 학습률(learning rate, 한 번에 이동하는 정도).
# 4. 학습 루프
def train(num_epochs=100):                          # 전체 학습 과정을 여러 에폭(epoch) 동안 반복하는 함수
    model.train()                                   # 모델을 “학습 모드”로 전환
    for epoch in range(1, num_epochs + 1):
        running_loss = 0.0                          # 한 에폭 동안 손실 총합(
        correct = 0                                 # 맞게 예측한 샘플 수
        total = 0                                   # 전체 샘플 수

        for X_b, y_b in train_loader:               # DataLoader가 미니배치(batch)를 하나씩 꺼내줌
            X_b = X_b.to('cpu')                    # 배치 데이터도 모델과 같은 디바이스(CPU/MPS)로 이동
            y_b = y_b.to('cpu')

            optimizer.zero_grad()                   # 이전 과정에서 진행된 기울기 초기화
            outputs = model(X_b)
            loss = criterion(outputs, y_b)          # 예측 vs 정답 비교해서 손실 계산
            loss.backward()                         # 각 파라미터에 대한 손실의 미분(gradient) 계산- 역전파
            optimizer.step()                        # 산된 gradient를 이용해 파라미터(W, b)- 가중치, 편향? 를 갱신

            running_loss += loss.item() * X_b.size(0)
            _, preds = torch.max(outputs, 1)
            total += y_b.size(0)
            correct += (preds == y_b).sum().item()

        epoch_loss = running_loss / total           # 에폭 전체 손실 평균
        epoch_acc = correct / total                 # 에폭 전체 정확도

        if epoch == 1 or epoch % 10 == 0:
            print(f"[Epoch {epoch:3d}] Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}")

# 5. 평가 함수
def evaluate():
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b = X_b.to('cpu')
            y_b = y_b.to('cpu')
            outputs = model(X_b)
            _, preds = torch.max(outputs, 1)
            total += y_b.size(0)
            correct += (preds == y_b).sum().item()
    print(f"테스트 정확도: {correct/total:.4f}")

print("학습 시작...")
train(num_epochs=100)
print("평가...")
evaluate()


import random
import numpy as np
import torch
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv
from lifelines.statistics import logrank_test

SEED = 48
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
df = pd.read_excel("筛选后的82个特征数据（稳定性+ElasticNet）.xlsx")
df.columns = df.columns.astype(str)
df.columns = [*df.columns[:-2], 'survival_time', 'survival_status']
df = df.dropna()
X = df.iloc[:, 2:-2]
y = df[['survival_time', 'survival_status']]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_time_train_tensor = torch.tensor(y_train['survival_time'].values, dtype=torch.float32)
y_event_train_tensor = torch.tensor(y_train['survival_status'].values, dtype=torch.float32)

T = int(y_train['survival_time'].max()) + 1  # 时间 bins

class DeepHitNet(nn.Module):
    def __init__(self, input_dim, num_time_bins):
        super(DeepHitNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(256, 128)
        self.out = nn.Linear(128, num_time_bins)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = torch.relu(self.fc3(x))
        return torch.softmax(self.out(x), dim=1)

input_dim = X_train.shape[1]
model = DeepHitNet(input_dim, T)

def deephit_loss(pred_probs, y_time, y_event, alpha=1, beta=1, sigma=10):
    y_onehot = torch.nn.functional.one_hot(y_time.long(), num_classes=T)

    # likelihood
    log_lik = -torch.sum(y_event * torch.log(torch.sum(pred_probs * y_onehot, dim=1) + 1e-8))

    # ranking loss
    risk = torch.sum(pred_probs * torch.arange(1, T + 1).view(1, -1), dim=1)
    risk_diff = risk.view(-1, 1) - risk.view(1, -1)
    time_mask = (y_time.view(-1, 1) < y_time.view(1, -1)).float()
    event_mask = y_event.view(-1, 1)
    ranking_loss = -torch.mean(torch.exp(-risk_diff / sigma) * event_mask * time_mask)

    # calibration
    calibration_loss = torch.sum((pred_probs - y_onehot) ** 2)

    return alpha * log_lik + beta * ranking_loss + calibration_loss

optimizer = optim.Adam(model.parameters(), lr=7e-5)

num_epochs = 140
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()

    pred_probs = model(X_train_tensor)
    loss = deephit_loss(pred_probs, y_time_train_tensor, y_event_train_tensor)
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}/{num_epochs}, Loss={loss.item():.4f}")

    if (epoch+1) % 10 == 0:
        with torch.no_grad():
            pred_test = model(X_test_tensor)
            expected_time = torch.sum(pred_test * torch.arange(1, T + 1).view(1, -1), dim=1)

            if torch.any(torch.isnan(expected_time)):
                mask = ~torch.isnan(expected_time)
                et = expected_time[mask]
                y_test_f = y_test.iloc[mask.numpy()]
                ci = concordance_index(y_test_f['survival_time'], et.numpy(), y_test_f['survival_status'])
            else:
                ci = concordance_index(y_test['survival_time'], expected_time.numpy(), y_test['survival_status'])

            print(f"Test C-index: {ci:.4f}")


model.eval()
with torch.no_grad():
    pred_test = model(X_test_tensor)
    expected_time = torch.sum(pred_test * torch.arange(1, T + 1).view(1, -1), dim=1)

    if torch.any(torch.isnan(expected_time)):
        mask = ~torch.isnan(expected_time)
        et = expected_time[mask]
        y_test_f = y_test.iloc[mask.numpy()]
        ci = concordance_index(y_test_f['survival_time'], et.numpy(), y_test_f['survival_status'])
    else:
        ci = concordance_index(y_test['survival_time'], expected_time.numpy(), y_test['survival_status'])

print(f"\nFinal Test C-index: {ci:.4f}")

time_points = np.array([1095, 1825])   # 可根据需要修改

y_train_surv = Surv.from_arrays(
    y_train['survival_status'].astype(bool),
    y_train['survival_time']
)
y_test_surv = Surv.from_arrays(
    y_test['survival_status'].astype(bool),
    y_test['survival_time']
)

risk_scores = -expected_time.numpy()

auc_list, mean_auc = cumulative_dynamic_auc(
    y_train_surv, y_test_surv, risk_scores, times=time_points
)

print("\nTime-dependent AUC:")
for t, auc_v in zip(time_points, auc_list):
    print(f"  AUC at time {t} days = {auc_v:.4f}")
print(f"Mean AUC = {mean_auc:.4f}")

risk_df = pd.concat([X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1)
risk_df["risk_score"] = risk_scores

threshold = np.median(risk_df["risk_score"])
risk_df["risk_group"] = risk_df["risk_score"].apply(lambda s: "High" if s >= threshold else "Low")

high = risk_df[risk_df["risk_group"] == "High"]
low = risk_df[risk_df["risk_group"] == "Low"]

logrank_p = logrank_test(
    high["survival_time"], low["survival_time"],
    event_observed_A=high["survival_status"],
    event_observed_B=low["survival_status"]
).p_value

print(f"\nLog-rank Test p-value: {logrank_p:.4e}")

# HARBR
import os
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from sklearn.metrics import classification_report
from sklearn.metrics import f1_score
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.ensemble import RandomForestClassifier

import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import Adam

# функция для генерации нормального распределения с заданными параметрами
def gen_normal_distribution(mu, sigma, size, range=(0, 1), max_val=1):
    bins = np.linspace(*range, size)
    result = 1 / (sigma * np.sqrt(2*np.pi)) * np.exp(-(bins - mu)**2 / (2*sigma**2))

    cur_max_val = result.max()
    k = max_val / cur_max_val

    result *= k
 
    return result

# пример работы функции, cоздадим нормальное распределение с μ = 0.3 и σ = 0.05:
dist = gen_normal_distribution(0.3, 0.05, 256, max_val=1)
print(dist.max())
plt.plot(np.linspace(0, 1, 256), dist)

# параметры нашего датасета
in_distribution_size = 2000
out_distribution_size = 200
val_size = 100
sample_size = 256

# для воспроизводимости датасета используется seed
random_generator = np.random.RandomState(seed=42)

# функции для генерирования примеров — нормальных и аномальных.
# Нормальными будут считаться распределения с одним максимумом, аномальными — с двумя
def generate_in_samples(size, sample_size):
    global random_generator

    in_samples = np.zeros((size, sample_size))
    in_mus = random_generator.uniform(0.1, 0.9, size)
    in_sigmas = random_generator.uniform(0.05, 0.5, size)

    for i in range(size):
        in_samples[i] = gen_normal_distribution(in_mus[i], in_sigmas[i], sample_size, max_val=1)

    return in_samples

def generate_out_samples(size, sample_size):
    global random_generator

    # создаем распределение с одним пиком
    out_samples = generate_in_samples(size, sample_size)

    # и накладываем поверх него еще один небольшой максимум
    out_additional_mus = random_generator.uniform(0.1, 0.9, size)
    out_additional_sigmas = random_generator.uniform(0.01, 0.05, size)

    for i in range(size):
        anomaly = gen_normal_distribution(out_additional_mus[i], out_additional_sigmas[i], sample_size, max_val=0.12)
        out_samples[i] += anomaly

    return out_samples

# создание нормальных примеров
in_samples = generate_in_samples(in_distribution_size, sample_size)
# вид нормального примера
plt.figure()
plt.plot(np.linspace(0, 1, sample_size), in_samples[42])

# создание аномальных примеров
out_samples = generate_out_samples(out_distribution_size, sample_size)
# вид аномального примера
plt.figure()
plt.plot(np.linspace(0, 1, sample_size), out_samples[42])

x = np.concatenate((in_samples, out_samples))
# нормальные примеры имеют метку 0, аномальные - 1
y = np.concatenate((np.zeros(in_distribution_size), np.ones(out_distribution_size)))

# выборки
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=True, random_state=42)

# создаем валидационную выборку из 100 нормальных и 100 аномальных примеров
x_val_out = generate_out_samples(val_size, sample_size)
x_val_in = generate_in_samples(val_size, sample_size)

x_val = np.concatenate((x_val_out, x_val_in))
y_val = np.concatenate((np.ones(val_size), np.zeros(val_size)))

# OneClassSVM позволяет задать параметр nu — долю аномальных объектов в выборке

# OneClassSVM(cache_size=200, coef0=0.0, degree=3, gamma='scale', kernel='rbf',
#            max_iter=-1, nu=0.09090909090909091, shrinking=True, tol=0.001,
#            verbose=False)

# OneClassSVM — это алгоритм машинного обучения без учителя, используемый для 
# обнаружения аномалий. Он работает, обучаясь на границе, охватывающей 
# «нормальные» точки данных в наборе данных. Точки данных, выходящие за эту 
# границу, идентифицируются как аномалии или выбросы. Это отличается от 
# стандартного SVM, который используется для задач контролируемой классификации, 
# требующих как нормальных, так и аномальных данных во время обучения.

out_dist_part = out_distribution_size / (out_distribution_size + in_distribution_size)
svm = OneClassSVM(nu=out_dist_part)
svm.fit(x_train, y_train)

# предсказания на тестовом наборе
svm_prediction = svm.predict(x_val)
svm_prediction[svm_prediction == 1] = 0
svm_prediction[svm_prediction == -1] = 1

print(classification_report(y_val, svm_prediction))

# Isolation Forest — это алгоритм машинного обучения без учителя для обнаружения 
# аномалий, который изолирует аномалии путём случайного разбиения данных. 
# В отличие от методов, моделирующих «нормальные» данные, он работает по принципу,
# что аномалии «малочисленны и различны», что означает, что их проще изолировать 
# с меньшим количеством случайных разбиений. Он создаёт ансамбль 
# «деревьев изоляции», и оценка аномалии присваивается на основе скорости 
# изоляции точки данных: чем короче путь, тем выше оценка аномалии

# IsolationForest(behaviour='deprecated', bootstrap=False,
#                contamination=0.09090909090909091, max_features=100,
#                max_samples='auto', n_estimators=100, n_jobs=-1,
#                random_state=None, verbose=0, warm_start=False)

out_dist_part = out_distribution_size / (out_distribution_size + in_distribution_size)

iso_forest = IsolationForest(n_estimators=100, contamination=out_dist_part, max_features=100, n_jobs=-1)
iso_forest.fit(x_train)

iso_forest_prediction = iso_forest.predict(x_val)
iso_forest_prediction[iso_forest_prediction == 1] = 0
iso_forest_prediction[iso_forest_prediction == -1] = 1

print(classification_report(y_val, iso_forest_prediction))

# RandomForestClassifier

# RandomForestClassifier(bootstrap=True, ccp_alpha=0.0, class_weight=None,
#                       criterion='gini', max_depth=None, max_features=100,
#                       max_leaf_nodes=None, max_samples=None,
#                       min_impurity_decrease=0.0, min_impurity_split=None,
#                       min_samples_leaf=1, min_samples_split=2,
#                       min_weight_fraction_leaf=0.0, n_estimators=100,
#                       n_jobs=-1, oob_score=False, random_state=None, verbose=0,
#                       warm_start=False)

random_forest = RandomForestClassifier(n_estimators=100, max_features=100, n_jobs=-1)
random_forest.fit(x_train, y_train)

random_forest_prediction = random_forest.predict(x_val)
print(classification_report(y_val, random_forest_prediction))

# AE
batch_size = 32
lr = 1e-3

# берем только те примеры из x_train, которые не являются аномальными
train_in_distribution = x_train[y_train == 0]
train_in_distribution = torch.tensor(train_in_distribution.astype(np.float32))

train_in_dataset = TensorDataset(train_in_distribution)
train_in_loader = DataLoader(train_in_dataset, batch_size=batch_size, shuffle=True)

# для теста и валидации возьмем все примеры, чтобы можно было сравнивать работу модели на обычных и аномальных данных
test_dataset = TensorDataset(
    torch.tensor(x_test.astype(np.float32)),
    torch.tensor(y_test.astype(np.long))
)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

val_dataset = TensorDataset(torch.tensor(x_val.astype(np.float32)))
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

class Autoencoder(nn.Module):
    def __init__(self, input_size):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
        nn.Linear(input_size, 128),
        nn.LeakyReLU(0.2),
        nn.Linear(128, 64),
        nn.LeakyReLU(0.2),
        nn.Linear(64, 16),
        nn.LeakyReLU(0.2),
        nn.Linear(16, 4),
        nn.LeakyReLU(0.2),
        )
        self.decoder = nn.Sequential(
        nn.Linear(4, 16),
        nn.LeakyReLU(0.2),
        nn.Linear(16, 64),
        nn.LeakyReLU(0.2),
        nn.Linear(64, 128),
        nn.LeakyReLU(0.2),
        nn.Linear(128, 256),
        nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = Autoencoder(sample_size).to(device)
criterion = nn.MSELoss()
# без параметра reduction="none" pytorch усредняет loss'ы по всем объектам
per_sample_criterion = nn.MSELoss(reduction="none")
optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-5)

def save_score_distribution(model, data_loader, criterion, save_to, figsize=(8, 6)):
    losses = [] # здесь будем хранить loss для каждого объекта выборки
    labels = [] # здесь -- метки класса
    for (x_batch, y_batch) in data_loader:
        x_batch = x_batch.to(device)

        output = model(x_batch)
        loss = criterion(output, x_batch)

        loss = torch.mean(loss, dim=1) # усредняем loss по параметрам модели (то есть оставляем усредненную ошибку для каждого объекта выборки)
        loss = loss.detach().cpu().numpy().flatten()
        losses.append(loss)

        labels.append(y_batch.detach().cpu().numpy().flatten())

    losses = np.concatenate(losses)
    labels = np.concatenate(labels)

    losses_0 = losses[labels == 0] # нормальный класс
    losses_1 = losses[labels == 1] # аномальный класс

    fig, ax = plt.subplots(1, figsize=figsize)

    ax.boxplot([losses_0, losses_1])
    ax.set_xticklabels(['normal', 'anomaly'])

    plt.savefig(save_to)
    plt.close(fig)

experiment_path = "ood_detection" # папка для сохранения картинок
os.makedirs(experiment_path, exist_ok=True)

epochs = 100
for epoch in range(epochs):
    running_loss = 0
    for (x_batch, ) in train_in_loader:
        x_batch = x_batch.to(device)

        output = model(x_batch)
        loss = criterion(output, x_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print("epoch [{}/{}], train loss: {:.4f}".format(epoch+1, epochs, running_loss))

    # сохранение распределений ошибок
    plot_path = os.path.join(experiment_path, "{}.jpg".format(epoch+1))
    save_score_distribution(model, test_loader, per_sample_criterion, plot_path)

# функция, которая возвращает восстановленные объекты
def get_prediction(model, x):
    global batch_size

    dataset = TensorDataset(torch.tensor(x.astype(np.float32)))
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    predictions = []
    for batch in data_loader:
        x_batch = batch[0].to(device)
        pred = model(x_batch) # x -> encoder -> decoder -> x_pred
        predictions.append(pred.detach().cpu().numpy())

    predictions = np.concatenate(predictions)
    return predictions

# визуализация объектов из нескольких выборок (реальной и восстановленной)
def compare_data(xs, sample_num, data_range=(0, 1), labels=None):
    fig, axes = plt.subplots(len(xs))
    sample_size = len(xs[0][sample_num])

    for i in range(len(xs)):
        axes[i].plot(np.linspace(*data_range, sample_size), xs[i][sample_num])

    if labels:
        for i, label in enumerate(labels):
            axes[i].set_ylabel(label)

x_test_pred = get_prediction(model, x_test)

# пример восстановления нормальной кривой
plt.figure()
compare_data([x_test[y_test == 0], x_test_pred[y_test == 0]], 10, labels=["real", "encoded"])

# пример восстановления аномальной кривой
plt.figure()
compare_data([x_test[y_test == 1], x_test_pred[y_test == 1]], 10, labels=["real", "encoded"])

def get_difference_score(model, x):
    global batch_size

    dataset = TensorDataset(torch.tensor(x.astype(np.float32)))
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    predictions = []
    for (x_batch, ) in data_loader:
        x_batch = x_batch.to(device)
        preds = model(x_batch)
        predictions.append(preds.detach().cpu().numpy())

    predictions = np.concatenate(predictions)

    # вычитание предсказанных примеров из реальных
    return (x - predictions)

test_score = get_difference_score(model, x_test)
score_forest = RandomForestClassifier(max_features=100)
score_forest.fit(test_score, y_test)

val_score = get_difference_score(model, x_val)
prediction = score_forest.predict(val_score)
print(classification_report(y_val, prediction))

# в первую очередь нас интересуют те случаи, когда аномалии не были распознаны
indices = np.arange(len(prediction))
wrong_indices = indices[(prediction == 0) & (y_val == 1)]

x_val_pred = get_prediction(model, x_val)
plt.figure()
compare_data([x_val, x_val_pred], wrong_indices[0])


def score_to_histograms(scores, bins=10, data_range=(-0.3, 0.3)):
    result_histograms = np.zeros((len(scores), bins))

    for i in range(len(scores)):
        hist, bins = np.histogram(scores[i], bins=bins, range=data_range)
        result_histograms[i] = hist

    return result_histograms


val_histogram = score_to_histograms(val_score, bins=10, data_range=(-0.3, 0.3))
test_histogram = score_to_histograms(test_score, bins=10, data_range=(-0.3, 0.3))

plt.figure()
plt.title("normal histogram")
plt.bar(np.linspace(-0.3, 0.3, 10), test_histogram[y_test == 0][0])

plt.figure()
plt.title("anomaly histogram")
plt.bar(np.linspace(-0.3, 0.3, 10), test_histogram[y_test == 1][0])

histogram_forest = RandomForestClassifier(n_estimators=10)
histogram_forest.fit(test_histogram, y_test)

val_prediction = histogram_forest.predict(val_histogram)
print(classification_report(y_val, val_prediction))
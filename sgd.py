import numpy as np
import matplotlib.pyplot as plt

# MBSGD
def sgd(X, y, theta_start, learning_rate=0.1, epochs=1000, batch_size=1):
    m = len(X)  
    theta=np.array([[theta_start[0]], [theta_start[1]]])
    
    theta_a = np.empty((0))
    theta_b = np.empty((0))
     
    theta_a = np.append(theta_a, theta[0,0])
    theta_b = np.append(theta_b, theta[1,0])
    
    # Добавляем столбец из 1 для удобства
    X_bias = np.c_[np.ones((m, 1)), X]

    cost_history = []  

    for epoch in range(epochs):
        # Для текущей эпохи перемешиваем данные
        indices = np.random.permutation(m)
        X_shuffled = X_bias[indices]
        y_shuffled = y[indices]

        for i in range(0, m, batch_size):
            # Берем мини-пакет
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]

            # Вычисляем градиент
            gradients = 2 / batch_size * X_batch.T.dot(X_batch.dot(theta) - y_batch)

            # Находим новые параметры
            theta -= learning_rate * gradients
            
            # Только для иллюстрации процесса
            theta_a=np.append(theta_a, theta[0,0])
            theta_b=np.append(theta_b, theta[1,0])

        # Вычисляем ошибку (Mean Squared Error)
        predictions = X_bias.dot(theta)
        cost = np.mean((predictions - y) ** 2)
        cost_history.append(cost)

    return cost_history, theta_a, theta_b

def drawCostFunction(cost_history, size):
   # Функция ошибок (MSE)
   plt.plot(cost_history)
   plt.xlabel('Эпохи')
   plt.ylabel('Ошибка (MSE)')
   plt.title('Функция ошибок для пакета размера '+str(size))
   plt.show()
 

# Формируем случайные данные {(x_i, y_i)}
np.random.seed(1)
m=200
X = 2 * np.random.rand(m, 1)  
y = 4 + 3 * X + np.random.randn(m, 1)

# начальная точка
theta_start = [3.0,3.0]

# найдем коэффициенты регрессии ax+b прямым вычислением,
# при условии, что функция ошибки MSE
X_ = np.c_[np.ones((m, 1)), X]
thetaLR=(np.linalg.inv(X_.T.dot(X_)).dot(X_.T)).dot(y)
print("Коэффициенты a и b для регрессии a+bx равны "+str(thetaLR[0,0])+
      " и "+str(thetaLR[1,0]))

# График с данными и линией регрессии
plt.scatter(X, y, color='blue', label='Точки')
plt.plot(X, np.c_[np.ones((X.shape[0], 1)), X].dot(thetaLR), color='red', label='Линия регрессии')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Линейная регрессия')
plt.legend()
plt.show()

# SGD
size1=1
cost_history1, theta_a1, theta_b1 = sgd(X, y, theta_start, learning_rate=0.01, epochs=200, batch_size=size1)

# построение результатов
plt.plot(theta_a1[::1], theta_b1[::1], 'o', color='b', markersize=1)
plt.plot(theta_a1[::1], theta_b1[::1], color='b', label='MBSGD с p='+str(size1))

size3=20
cost_history3, theta_a3, theta_b3 = sgd(X, y, theta_start, learning_rate=0.001, epochs=200, batch_size=size3)
# построение результатов
plt.plot(theta_a3[::1], theta_b3[::1], 'o', color='g', markersize=1)
plt.plot(theta_a3[::1], theta_b3[::1], color='g', label='MBSGD с p='+str(size3))

size2=m
cost_history2, theta_a2, theta_b2 = sgd(X, y, theta_start, learning_rate=0.001, epochs=200, batch_size=size2)
# построение результатов
plt.plot(theta_a2[::1], theta_b2[::1], 'o', color='y', markersize=5)
plt.plot(theta_a2[::1], theta_b2[::1], color='y', label='MBSGD с p='+str(size2))

plt.plot(thetaLR[0,0], thetaLR[1,0], 'o', color='r', markersize=10)
plt.grid() # добавляем сетку на график
# подписываем оси
plt.xlabel('a', fontweight ='bold')
plt.ylabel('b', fontweight ='bold', rotation=0, labelpad=14)
plt.title('Работа алгоритма MBSGD для 200 эпох', fontstyle='italic') # добавляем заголовок
plt.legend() # добавляем легенду
plt.show()

drawCostFunction(cost_history1, size1)
drawCostFunction(cost_history2, size2)
drawCostFunction(cost_history3, size3)
import cv2
#import numpy as np

# Загрузка изображения
image = cv2.imread("C:/Current/testMnist.jpg")
# Конвертирование в серый цвет
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# Применение оператора Кэнни
# Для нахождения всех границ второй и третий параметры должны быть нулями
edges = cv2.Canny(gray, 50, 150, apertureSize=3)
# Нахождение контуров
contours, hierarchy = cv2.findContours(edges,cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# Цикл для анализа каждого контура
for cnt in contours:
	# Ограничивающий прямоугольник вокруг контура
	x, y, w, h = cv2.boundingRect(cnt)